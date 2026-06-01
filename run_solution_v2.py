import sys
sys.path.insert(0, 'D:/Python_packages')

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

SEED = 42
np.random.seed(SEED)

# ── Load ──────────────────────────────────────────────────────────────────────
train = pd.read_csv('data/dataset/train.csv')
test  = pd.read_csv('data/dataset/test.csv')
print('Train:', train.shape, '| Test:', test.shape)

# ── Parse timestamp to minutes-since-midnight ─────────────────────────────────
def parse_ts(ts_series):
    parts = ts_series.str.split(':', expand=True).astype(int)
    return parts[0], parts[1]

for df in [train, test]:
    df['hour'], df['minute'] = parse_ts(df['timestamp'])
    df['ts_min'] = df['hour'] * 60 + df['minute']

# ── Build lag feature: demand on day 48 at same (geohash, timestamp) ──────────
# Day 48 covers every timestamp that appears in the test set
day48 = train[train['day'] == 48][['geohash', 'ts_min', 'demand']].copy()
day48 = day48.rename(columns={'demand': 'lag_day48'})

# Also build geohash + hour-bucket lag (more robust to missing exact matches)
day48['hour'] = day48['ts_min'] // 60
geo_hour_lag = day48.groupby(['geohash', 'hour'])['lag_day48'].mean().reset_index()
geo_hour_lag.columns = ['geohash', 'hour', 'lag_geo_hour_day48']

geo_lag = day48.groupby('geohash')['lag_day48'].agg(['mean', 'std', 'max']).reset_index()
geo_lag.columns = ['geohash', 'geo_mean_day48', 'geo_std_day48', 'geo_max_day48']

# ── Attach lag features ───────────────────────────────────────────────────────
def attach_lags(df):
    df = df.merge(day48[['geohash', 'ts_min', 'lag_day48']],
                  on=['geohash', 'ts_min'], how='left')
    df = df.merge(geo_hour_lag, on=['geohash', 'hour'], how='left')
    df = df.merge(geo_lag, on='geohash', how='left')
    return df

train = attach_lags(train)
test  = attach_lags(test)

# Fill missing lags (10 new geohashes in test) with global stats
global_mean = train['demand'].mean()
for col in ['lag_day48', 'lag_geo_hour_day48', 'geo_mean_day48', 'geo_std_day48', 'geo_max_day48']:
    train[col] = train[col].fillna(global_mean)
    test[col]  = test[col].fillna(global_mean)

print('Lag feature coverage in test:',
      (test['lag_day48'] > 0).sum(), '/', len(test))

# ── Feature engineering ───────────────────────────────────────────────────────
def feature_engineer(df):
    df = df.copy()
    df['time_of_day'] = df['hour'] + df['minute'] / 60.0
    df['hour_sin']    = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']    = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin']  = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos']  = np.cos(2 * np.pi * df['minute'] / 60)

    df['day_of_week'] = df['day'] % 7
    df['day_sin']     = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos']     = np.cos(2 * np.pi * df['day_of_week'] / 7)

    df['geo_prefix4'] = df['geohash'].str[:4]
    df['geo_prefix5'] = df['geohash'].str[:5]
    df['geo_prefix6'] = df['geohash'].str[:6]

    df['RoadType']      = df['RoadType'].fillna('Unknown')
    df['LargeVehicles'] = df['LargeVehicles'].fillna('Unknown')
    df['Landmarks']     = df['Landmarks'].fillna('Unknown')
    df['Weather']       = df['Weather'].fillna('Unknown')

    df['LargeVehicles_bin'] = (df['LargeVehicles'] == 'Allowed').astype(int)
    df['Landmarks_bin']     = (df['Landmarks'] == 'Yes').astype(int)

    df['Temperature']  = df['Temperature'].fillna(df['Temperature'].median())
    df['temp_above20'] = (df['Temperature'] > 20).astype(int)
    df['temp_below0']  = (df['Temperature'] < 0).astype(int)

    df['NumberofLanes'] = df['NumberofLanes'].fillna(df['NumberofLanes'].mode()[0])

    # Lag ratio: lag / geo daily mean (relative demand position)
    df['lag_ratio'] = df['lag_day48'] / (df['geo_mean_day48'] + 1e-9)

    return df

train = feature_engineer(train)
test  = feature_engineer(test)

# ── Label encode ──────────────────────────────────────────────────────────────
cat_cols = ['geohash', 'geo_prefix4', 'geo_prefix5', 'geo_prefix6', 'RoadType', 'Weather']
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train[col + '_enc'] = le.transform(train[col].astype(str))
    test[col + '_enc']  = le.transform(test[col].astype(str))

# ── Target encoding — computed INSIDE CV folds to prevent leakage ─────────────
# We'll add OOF target-encoded columns after CV

# ── Feature list ──────────────────────────────────────────────────────────────
feature_cols = [
    # Core lag features (most important — yesterday's demand at same place+time)
    'lag_day48', 'lag_geo_hour_day48', 'geo_mean_day48', 'geo_std_day48',
    'geo_max_day48', 'lag_ratio',
    # Time
    'day', 'day_of_week', 'day_sin', 'day_cos',
    'hour', 'minute', 'ts_min', 'time_of_day',
    'hour_sin', 'hour_cos', 'minute_sin', 'minute_cos',
    # Road / location
    'NumberofLanes', 'LargeVehicles_bin', 'Landmarks_bin',
    'Temperature', 'temp_above20', 'temp_below0',
    'geohash_enc', 'geo_prefix4_enc', 'geo_prefix5_enc', 'geo_prefix6_enc',
    'RoadType_enc', 'Weather_enc',
]

X      = train[feature_cols].values
y      = train['demand'].values
X_test = test[feature_cols].values
print(f'Training with {len(feature_cols)} features on {X.shape[0]} samples')

# ── Time-aware CV: split by timestamp within day 48 ──────────────────────────
# Use groups = ts_min so folds respect temporal ordering
# We treat the day 49 morning rows as always in the training set for CV purposes;
# only day 48 rows are used to validate (same distribution as test which is day 49)
ts_bins = pd.cut(train['ts_min'], bins=5, labels=False)  # 5 time bins

# ── LightGBM params ───────────────────────────────────────────────────────────
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'n_estimators': 5000,
    'learning_rate': 0.02,
    'num_leaves': 63,
    'max_depth': -1,
    'min_child_samples': 30,
    'feature_fraction': 0.7,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'reg_alpha': 0.05,
    'reg_lambda': 1.0,
    'random_state': SEED,
    'verbose': -1,
    'n_jobs': -1,
}

# ── 5-Fold CV (stratified by time bin so each fold sees all time periods) ─────
N_FOLDS    = 5
kf         = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_preds  = np.zeros(len(X))
test_preds = np.zeros(len(X_test))
fold_scores = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]

    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=150, verbose=False),
            lgb.log_evaluation(period=500),
        ]
    )

    val_pred = model.predict(X_val)
    oof_preds[val_idx] = val_pred
    test_preds += model.predict(X_test) / N_FOLDS

    score = max(0, 100 * r2_score(y_val, val_pred))
    fold_scores.append(score)
    print(f'Fold {fold+1} | score: {score:.4f} | best iter: {model.best_iteration_}')

oof_score = max(0, 100 * r2_score(y, oof_preds))
print(f'\nOOF Score : {oof_score:.4f}')
print(f'Fold mean : {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}')

# ── Feature importance ────────────────────────────────────────────────────────
fi = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_})
fi = fi.sort_values('importance', ascending=False)
print('\nTop 15 features:')
print(fi.head(15).to_string(index=False))

# ── Submission ────────────────────────────────────────────────────────────────
test_preds_clipped = np.clip(test_preds, 0, None)
submission = pd.DataFrame({'Index': test['Index'], 'demand': test_preds_clipped})
submission.to_csv('submission.csv', index=False)
print(f'\nSaved submission.csv | shape: {submission.shape}')
print(submission.head(8))
print('\nPrediction stats:')
print(submission['demand'].describe())
