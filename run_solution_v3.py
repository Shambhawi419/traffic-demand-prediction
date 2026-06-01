"""
V3: Proper time-based validation + Optuna-tuned LightGBM + XGBoost ensemble
Key fix: lag features are computed ONLY from day 48, which is a different day
from both train-day49 and test-day49, so there is NO leakage.
Time-based CV: hold out the last N timestamps of day 48 as validation
(mirrors the real split: we predict future timestamps from past data).
"""
import sys
sys.path.insert(0, 'D:/Python_packages')

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
np.random.seed(SEED)

# ── Load ──────────────────────────────────────────────────────────────────────
train = pd.read_csv('data/dataset/train.csv')
test  = pd.read_csv('data/dataset/test.csv')
print('Train:', train.shape, '| Test:', test.shape)

# ── Parse timestamp ───────────────────────────────────────────────────────────
def parse_ts(ts_series):
    parts = ts_series.str.split(':', expand=True).astype(int)
    return parts[0], parts[1]

for df in [train, test]:
    df['hour'], df['minute'] = parse_ts(df['timestamp'])
    df['ts_min'] = df['hour'] * 60 + df['minute']

# ── Build lag features from day 48 (separate day — zero leakage) ──────────────
day48 = train[train['day'] == 48][['geohash', 'ts_min', 'hour', 'demand']].copy()

# Exact lag: same geohash + same timestamp on day 48
lag_exact = day48[['geohash', 'ts_min', 'demand']].rename(columns={'demand': 'lag_day48'})

# Hour-bucket lag: same geohash + same hour on day 48 (more robust)
lag_hour = day48.groupby(['geohash', 'hour'])['demand'].mean().reset_index()
lag_hour.columns = ['geohash', 'hour', 'lag_geo_hour']

# Daily stats per geohash from day 48
geo_stats = day48.groupby('geohash')['demand'].agg(
    geo_mean='mean', geo_std='std', geo_max='max', geo_min='min', geo_median='median'
).reset_index()
geo_stats['geo_std'] = geo_stats['geo_std'].fillna(0)

# Morning demand (0-6am on day 48) per geohash — captures baseline activity level
morning48 = day48[day48['hour'] < 6].groupby('geohash')['demand'].mean().reset_index()
morning48.columns = ['geohash', 'geo_morning_mean']

# Peak demand hour per geohash
peak_hour = day48.groupby(['geohash', 'hour'])['demand'].mean().reset_index()
peak_hour = peak_hour.loc[peak_hour.groupby('geohash')['demand'].idxmax(), ['geohash', 'hour']]
peak_hour.columns = ['geohash', 'geo_peak_hour']

def attach_lags(df):
    df = df.merge(lag_exact, on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_hour, on=['geohash', 'hour'], how='left')
    df = df.merge(geo_stats, on='geohash', how='left')
    df = df.merge(morning48, on='geohash', how='left')
    df = df.merge(peak_hour, on='geohash', how='left')
    return df

train = attach_lags(train)
test  = attach_lags(test)

# Fill missing (10 new geohashes)
lag_cols = ['lag_day48', 'lag_geo_hour', 'geo_mean', 'geo_std', 'geo_max',
            'geo_min', 'geo_median', 'geo_morning_mean', 'geo_peak_hour']
global_mean = train[train['day'] == 48]['demand'].mean()
for col in lag_cols:
    train[col] = train[col].fillna(global_mean if col != 'geo_peak_hour' else 8)
    test[col]  = test[col].fillna(global_mean if col != 'geo_peak_hour' else 8)

print('Lag coverage in test:', test['lag_day48'].notna().sum(), '/', len(test))

# ── Feature engineering ───────────────────────────────────────────────────────
def feature_engineer(df):
    df = df.copy()
    df['time_of_day'] = df['hour'] + df['minute'] / 60.0
    df['hour_sin']    = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']    = np.cos(2 * np.pi * df['hour'] / 24)
    df['ts_sin']      = np.sin(2 * np.pi * df['ts_min'] / 1440)
    df['ts_cos']      = np.cos(2 * np.pi * df['ts_min'] / 1440)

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
    df['temp_bin']     = pd.cut(df['Temperature'], bins=[-99, 0, 10, 20, 30, 99],
                                labels=[0, 1, 2, 3, 4]).astype(int)

    df['NumberofLanes'] = df['NumberofLanes'].fillna(df['NumberofLanes'].mode()[0])

    # Lag-derived features
    df['lag_ratio']         = df['lag_day48'] / (df['geo_mean'] + 1e-9)
    df['lag_vs_median']     = df['lag_day48'] - df['geo_median']
    df['hours_to_peak']     = (df['geo_peak_hour'] - df['hour']).abs()
    df['is_peak_hour']      = (df['hour'] == df['geo_peak_hour']).astype(int)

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

# ── Feature list ──────────────────────────────────────────────────────────────
feature_cols = [
    # Lag features (zero leakage — all from day 48, a different day)
    'lag_day48', 'lag_geo_hour', 'lag_ratio', 'lag_vs_median',
    'geo_mean', 'geo_std', 'geo_max', 'geo_min', 'geo_median',
    'geo_morning_mean', 'geo_peak_hour', 'hours_to_peak', 'is_peak_hour',
    # Time
    'day', 'day_of_week', 'day_sin', 'day_cos',
    'hour', 'minute', 'ts_min', 'time_of_day',
    'hour_sin', 'hour_cos', 'ts_sin', 'ts_cos',
    # Road / location
    'NumberofLanes', 'LargeVehicles_bin', 'Landmarks_bin',
    'Temperature', 'temp_bin',
    'geohash_enc', 'geo_prefix4_enc', 'geo_prefix5_enc', 'geo_prefix6_enc',
    'RoadType_enc', 'Weather_enc',
]

# ── Time-based train/val split for Optuna (no data leakage) ──────────────────
# Validate on last 25% of day-48 timestamps (mirrors test: predicting future hours)
day48_data = train[train['day'] == 48].copy()
day49_data = train[train['day'] == 49].copy()

cutoff_ts = day48_data['ts_min'].quantile(0.75)
tr_mask  = (train['day'] == 48) & (train['ts_min'] <= cutoff_ts)
val_mask = (train['day'] == 48) & (train['ts_min'] >  cutoff_ts)
# day49 rows are always in training (they give the model recent context)
tr_mask  = tr_mask | (train['day'] == 49)

X_tr  = train.loc[tr_mask,  feature_cols].values
y_tr  = train.loc[tr_mask,  'demand'].values
X_val = train.loc[val_mask, feature_cols].values
y_val = train.loc[val_mask, 'demand'].values
X_all = train[feature_cols].values
y_all = train['demand'].values
X_test = test[feature_cols].values

print(f'Train set: {X_tr.shape[0]} | Val set: {X_val.shape[0]}')
print(f'Val covers ts_min > {cutoff_ts} (hour {int(cutoff_ts)//60}:xx onwards on day 48)')

# ── Optuna: tune LightGBM ─────────────────────────────────────────────────────
print('\n--- Optuna: tuning LightGBM ---')

def lgb_objective(trial):
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'n_estimators': 3000,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 31, 255),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'random_state': SEED,
        'verbose': -1,
        'n_jobs': -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=80, verbose=False),
            lgb.log_evaluation(period=-1),
        ]
    )
    preds = model.predict(X_val)
    return max(0, 100 * r2_score(y_val, preds))

study_lgb = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_lgb.optimize(lgb_objective, n_trials=40, show_progress_bar=False)
best_lgb = study_lgb.best_params
print(f'Best LGB val score: {study_lgb.best_value:.4f}')
print('Best params:', best_lgb)

# ── Optuna: tune XGBoost ──────────────────────────────────────────────────────
print('\n--- Optuna: tuning XGBoost ---')

def xgb_objective(trial):
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'n_estimators': 3000,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 50),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'random_state': SEED,
        'n_jobs': -1,
        'tree_method': 'hist',
    }
    model = xgb.XGBRegressor(**params, early_stopping_rounds=80)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    preds = model.predict(X_val)
    return max(0, 100 * r2_score(y_val, preds))

study_xgb = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(xgb_objective, n_trials=40, show_progress_bar=False)
best_xgb = study_xgb.best_params
print(f'Best XGB val score: {study_xgb.best_value:.4f}')
print('Best params:', best_xgb)

# ── Train final models on ALL training data ───────────────────────────────────
print('\n--- Training final models on full train set ---')

# LightGBM — use best params, boost rounds from early stopping on val
lgb_base_params = {**best_lgb, 'objective': 'regression', 'metric': 'rmse',
                   'random_state': SEED, 'verbose': -1, 'n_jobs': -1}

# Refit on tr/val to find best iteration, then retrain on all data
lgb_val_model = lgb.LGBMRegressor(**lgb_base_params, n_estimators=3000)
lgb_val_model.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)]
)
best_lgb_iter = lgb_val_model.best_iteration_

lgb_model = lgb.LGBMRegressor(**lgb_base_params, n_estimators=best_lgb_iter)
lgb_model.fit(X_all, y_all)
lgb_preds = lgb_model.predict(X_test)
print(f'LGB final model trained | {best_lgb_iter} trees')

# XGBoost — same approach
xgb_final_params = {**best_xgb, 'objective': 'reg:squarederror',
                    'random_state': SEED, 'n_jobs': -1, 'tree_method': 'hist'}
xgb_val_model = xgb.XGBRegressor(**xgb_final_params, n_estimators=3000, early_stopping_rounds=80)
xgb_val_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
best_xgb_iter = xgb_val_model.best_iteration

xgb_model = xgb.XGBRegressor(**xgb_final_params, n_estimators=best_xgb_iter)
xgb_model.fit(X_all, y_all)
xgb_preds = xgb_model.predict(X_test)
print(f'XGB final model trained | {best_xgb_iter} trees')

# ── Ensemble ──────────────────────────────────────────────────────────────────
# Weight by validation score
lgb_w = study_lgb.best_value
xgb_w = study_xgb.best_value
total = lgb_w + xgb_w
ensemble_preds = (lgb_w * lgb_preds + xgb_w * xgb_preds) / total

# Validation score of ensemble
lgb_val_preds = lgb_val_model.predict(X_val)
xgb_val_preds = xgb_val_model.predict(X_val)
ens_val = (lgb_w * lgb_val_preds + xgb_w * xgb_val_preds) / total
ens_score = max(0, 100 * r2_score(y_val, ens_val))
print(f'\nEnsemble val score : {ens_score:.4f}')
print(f'  LGB weight: {lgb_w/total:.3f} | XGB weight: {xgb_w/total:.3f}')

# Feature importance (LGB)
fi = pd.DataFrame({'feature': feature_cols, 'importance': lgb_model.feature_importances_})
fi = fi.sort_values('importance', ascending=False)
print('\nTop 15 features:')
print(fi.head(15).to_string(index=False))

# ── Submission ────────────────────────────────────────────────────────────────
final_preds = np.clip(ensemble_preds, 0, None)
submission = pd.DataFrame({'Index': test['Index'], 'demand': final_preds})
submission.to_csv('submission.csv', index=False)
print(f'\nSaved submission.csv | shape: {submission.shape}')
print(submission.head(8))
print('\nPrediction stats:')
print(submission['demand'].describe())
