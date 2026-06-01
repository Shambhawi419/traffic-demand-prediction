import sys
sys.path.insert(0, 'D:/Python_packages')

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

SEED = 42
np.random.seed(SEED)

# ── Load data ────────────────────────────────────────────────────────────────
train = pd.read_csv('data/dataset/train.csv')
test  = pd.read_csv('data/dataset/test.csv')
print('Train:', train.shape, '| Test:', test.shape)

print('\nTrain missing values:')
print(train.isnull().sum())
print('\nDemand stats:')
print(train['demand'].describe())

# ── Geohash decode ───────────────────────────────────────────────────────────
try:
    import geohash2 as geohash_lib
    HAS_GEOHASH = True
    print('\nUsing geohash2 library')
except ImportError:
    try:
        import geohash as geohash_lib
        HAS_GEOHASH = True
        print('\nUsing geohash library')
    except ImportError:
        HAS_GEOHASH = False
        print('\nNo geohash library — using prefix features only')

def decode_geohash_safe(gh):
    try:
        lat, lon = geohash_lib.decode(gh)
        return float(lat), float(lon)
    except Exception:
        return np.nan, np.nan

# ── Feature engineering ───────────────────────────────────────────────────────
def feature_engineer(df):
    df = df.copy()

    ts = df['timestamp'].str.split(':', expand=True).astype(float)
    df['hour'] = ts[0]
    df['minute'] = ts[1]
    df['time_of_day'] = df['hour'] + df['minute'] / 60.0
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)

    df['day_of_week'] = df['day'] % 7
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

    df['geo_prefix4'] = df['geohash'].str[:4]
    df['geo_prefix5'] = df['geohash'].str[:5]
    df['geo_prefix6'] = df['geohash'].str[:6]

    if HAS_GEOHASH:
        coords = df['geohash'].apply(decode_geohash_safe)
        df['geo_lat'] = coords.apply(lambda x: x[0])
        df['geo_lon'] = coords.apply(lambda x: x[1])

    df['RoadType']     = df['RoadType'].fillna('Unknown')
    df['LargeVehicles']= df['LargeVehicles'].fillna('Unknown')
    df['Landmarks']    = df['Landmarks'].fillna('Unknown')
    df['Weather']      = df['Weather'].fillna('Unknown')

    df['LargeVehicles_bin'] = (df['LargeVehicles'] == 'Allowed').astype(int)
    df['Landmarks_bin']     = (df['Landmarks'] == 'Yes').astype(int)

    temp_median = df['Temperature'].median()
    df['Temperature']  = df['Temperature'].fillna(temp_median)
    df['temp_above20'] = (df['Temperature'] > 20).astype(int)
    df['temp_below0']  = (df['Temperature'] < 0).astype(int)

    df['NumberofLanes'] = df['NumberofLanes'].fillna(df['NumberofLanes'].mode()[0])

    return df

train_fe = feature_engineer(train)
test_fe  = feature_engineer(test)
print('\nFeatures engineered. train shape:', train_fe.shape)

# ── Label encode ─────────────────────────────────────────────────────────────
cat_cols = ['geohash', 'geo_prefix4', 'geo_prefix5', 'geo_prefix6', 'RoadType', 'Weather']
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train_fe[col], test_fe[col]], axis=0).astype(str)
    le.fit(combined)
    train_fe[col + '_enc'] = le.transform(train_fe[col].astype(str))
    test_fe[col + '_enc']  = le.transform(test_fe[col].astype(str))

print('Label encoding done.')

# ── Aggregated target-encoding features ──────────────────────────────────────
global_mean = train['demand'].mean()

geo_hour_mean = train_fe.groupby(['geo_prefix5_enc', 'hour'])['demand'].mean().reset_index()
geo_hour_mean.columns = ['geo_prefix5_enc', 'hour', 'geo_hour_mean_demand']
train_fe = train_fe.merge(geo_hour_mean, on=['geo_prefix5_enc', 'hour'], how='left')
test_fe  = test_fe.merge(geo_hour_mean, on=['geo_prefix5_enc', 'hour'], how='left')
train_fe['geo_hour_mean_demand'] = train_fe['geo_hour_mean_demand'].fillna(global_mean)
test_fe['geo_hour_mean_demand']  = test_fe['geo_hour_mean_demand'].fillna(global_mean)

geo_mean = train_fe.groupby('geohash_enc')['demand'].mean().reset_index()
geo_mean.columns = ['geohash_enc', 'geohash_mean_demand']
train_fe = train_fe.merge(geo_mean, on='geohash_enc', how='left')
test_fe  = test_fe.merge(geo_mean, on='geohash_enc', how='left')
test_fe['geohash_mean_demand'] = test_fe['geohash_mean_demand'].fillna(global_mean)

# Geohash + day-of-week mean
geo_dow_mean = train_fe.groupby(['geohash_enc', 'day_of_week'])['demand'].mean().reset_index()
geo_dow_mean.columns = ['geohash_enc', 'day_of_week', 'geo_dow_mean_demand']
train_fe = train_fe.merge(geo_dow_mean, on=['geohash_enc', 'day_of_week'], how='left')
test_fe  = test_fe.merge(geo_dow_mean, on=['geohash_enc', 'day_of_week'], how='left')
train_fe['geo_dow_mean_demand'] = train_fe['geo_dow_mean_demand'].fillna(global_mean)
test_fe['geo_dow_mean_demand']  = test_fe['geo_dow_mean_demand'].fillna(global_mean)

print('Aggregated features added.')

# ── Feature list ──────────────────────────────────────────────────────────────
feature_cols = [
    'day', 'day_of_week', 'day_sin', 'day_cos',
    'hour', 'minute', 'time_of_day',
    'hour_sin', 'hour_cos', 'minute_sin', 'minute_cos',
    'NumberofLanes', 'LargeVehicles_bin', 'Landmarks_bin',
    'Temperature', 'temp_above20', 'temp_below0',
    'geohash_enc', 'geo_prefix4_enc', 'geo_prefix5_enc', 'geo_prefix6_enc',
    'RoadType_enc', 'Weather_enc',
    'geo_hour_mean_demand', 'geohash_mean_demand', 'geo_dow_mean_demand',
]
if HAS_GEOHASH:
    feature_cols += ['geo_lat', 'geo_lon']

X      = train_fe[feature_cols].values
y      = train_fe['demand'].values
X_test = test_fe[feature_cols].values
print(f'\nTraining with {len(feature_cols)} features on {X.shape[0]} samples')

# ── LightGBM 5-fold CV ────────────────────────────────────────────────────────
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'n_estimators': 3000,
    'learning_rate': 0.03,
    'num_leaves': 127,
    'max_depth': -1,
    'min_child_samples': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': SEED,
    'verbose': -1,
    'n_jobs': -1,
}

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
            lgb.early_stopping(stopping_rounds=100, verbose=False),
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

submission = pd.DataFrame({
    'Index':  test['Index'],
    'demand': test_preds_clipped,
})
submission.to_csv('submission.csv', index=False)
print(f'\nSaved submission.csv | shape: {submission.shape}')
print(submission.head(10))
print('\nPrediction stats:')
print(submission['demand'].describe())
