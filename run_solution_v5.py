"""
V5: Multi-day lag features from full Grab dataset (61 days)
New lag features: lag_2d, lag_7d, lag_14d, rolling 3/7/14-day means, trend
Validation: day49 morning (genuinely different day from all lags)
Models: LightGBM + XGBoost, Optuna-tuned, scipy blend
"""
import sys
sys.path.append('D:/Python_packages')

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
train = pd.read_csv('data/dataset/train.csv')     # days 48-49, has road/weather features
test  = pd.read_csv('data/dataset/test.csv')      # day 49 afternoon
grab  = pd.read_csv('data/dataset/training.csv')  # days 1-61, geohash+demand only
grab  = grab.rename(columns={'geohash6': 'geohash'})

print(f'Train: {train.shape} | Test: {test.shape} | Grab full: {grab.shape}')

# ── Parse timestamps ──────────────────────────────────────────────────────────
def parse_ts(ts_series):
    parts = ts_series.str.split(':', expand=True).astype(int)
    return parts[0], parts[1]

for df in [train, test, grab]:
    df['hour'], df['minute'] = parse_ts(df['timestamp'])
    df['ts_min'] = df['hour'] * 60 + df['minute']

# ── Build multi-day lag features from grab (days 1-48 only — before test day) ─
# Day 49 is the prediction day; all lags must come from days ≤ 48
grab_hist = grab[grab['day'] <= 48].copy()

# Helper: get exact demand at (geohash, ts_min) for a specific day
def get_exact_lag(day_num, suffix):
    d = grab_hist[grab_hist['day'] == day_num][['geohash', 'ts_min', 'demand']].copy()
    return d.rename(columns={'demand': f'lag_{suffix}'})

# Helper: rolling mean/std over a range of days at (geohash, hour) level
def get_rolling_stats(days_list, suffix):
    subset = grab_hist[grab_hist['day'].isin(days_list)]
    stats = subset.groupby(['geohash', 'hour'])['demand'].agg(
        **{f'roll_{suffix}_mean': 'mean',
           f'roll_{suffix}_std':  'std',
           f'roll_{suffix}_max':  'max'}
    ).reset_index()
    stats[f'roll_{suffix}_std'] = stats[f'roll_{suffix}_std'].fillna(0)
    return stats

# Exact lags
lag_1d  = get_exact_lag(48, '1d')   # yesterday
lag_2d  = get_exact_lag(47, '2d')   # 2 days ago
lag_7d  = get_exact_lag(41, '7d')   # same weekday last week (48%7 == 41%7)
lag_14d = get_exact_lag(34, '14d')  # 2 weeks ago

# Hour-bucket lags (more rows covered than exact match)
def get_hour_lag(day_num, suffix):
    d = grab_hist[grab_hist['day'] == day_num].groupby(['geohash', 'hour'])['demand'].mean().reset_index()
    return d.rename(columns={'demand': f'lag_{suffix}_hr'})

lag_1d_hr  = get_hour_lag(48, '1d')
lag_7d_hr  = get_hour_lag(41, '7d')

# Rolling stats
roll_3d  = get_rolling_stats(list(range(46, 49)), '3d')   # days 46-48
roll_7d  = get_rolling_stats(list(range(42, 49)), '7d')   # days 42-48
roll_14d = get_rolling_stats(list(range(35, 49)), '14d')  # days 35-48

# Geohash daily stats over last 14 days
geo_stats = grab_hist[grab_hist['day'] >= 35].groupby('geohash')['demand'].agg(
    geo_mean='mean', geo_std='std', geo_max='max', geo_median='median'
).reset_index().fillna(0)

# Demand trend: slope of daily means for last 7 days per (geohash, hour)
def compute_trend(days_list):
    subset = grab_hist[grab_hist['day'].isin(days_list)]
    daily = subset.groupby(['geohash', 'hour', 'day'])['demand'].mean().reset_index()
    def slope(g):
        x = g['day'].values - g['day'].values.mean()
        y = g['demand'].values
        return np.dot(x, y) / (np.dot(x, x) + 1e-9)
    trend = daily.groupby(['geohash', 'hour']).apply(slope).reset_index()
    trend.columns = ['geohash', 'hour', 'demand_trend']
    return trend

trend_7d = compute_trend(list(range(42, 49)))

print('Lag features built.')

# ── Attach all lag features ───────────────────────────────────────────────────
global_mean = grab_hist[grab_hist['day'] == 48]['demand'].mean()

def attach_all_lags(df):
    df = df.copy()
    df['geo_prefix4'] = df['geohash'].str[:4]
    df['geo_prefix5'] = df['geohash'].str[:5]

    df = df.merge(lag_1d,     on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_2d,     on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_7d,     on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_14d,    on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_1d_hr,  on=['geohash', 'hour'],   how='left')
    df = df.merge(lag_7d_hr,  on=['geohash', 'hour'],   how='left')
    df = df.merge(roll_3d,    on=['geohash', 'hour'],   how='left')
    df = df.merge(roll_7d,    on=['geohash', 'hour'],   how='left')
    df = df.merge(roll_14d,   on=['geohash', 'hour'],   how='left')
    df = df.merge(geo_stats,  on='geohash',             how='left')
    df = df.merge(trend_7d,   on=['geohash', 'hour'],   how='left')

    # Fill missing with global mean or 0
    lag_fill_cols = [c for c in df.columns if c.startswith('lag_') or c.startswith('roll_')
                     or c in ('geo_mean','geo_std','geo_max','geo_median')]
    for col in lag_fill_cols:
        df[col] = df[col].fillna(global_mean)
    df['demand_trend'] = df['demand_trend'].fillna(0)

    return df

train = attach_all_lags(train)
test  = attach_all_lags(test)
print('Lags attached. Train shape:', train.shape)

# ── Leakage check ─────────────────────────────────────────────────────────────
val_data = train[train['day'] == 49]
leakage = (val_data['lag_1d'].round(6) == val_data['demand'].round(6)).sum()
print(f'Leakage check (val lag_1d == demand): {leakage} / {len(val_data)} (must be ~0)')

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

    df['geo_prefix6'] = df['geohash'].str[:6]

    df['RoadType']      = df['RoadType'].fillna('Unknown')
    df['LargeVehicles'] = df['LargeVehicles'].fillna('Unknown')
    df['Landmarks']     = df['Landmarks'].fillna('Unknown')
    df['Weather']       = df['Weather'].fillna('Unknown')
    df['LargeVehicles_bin'] = (df['LargeVehicles'] == 'Allowed').astype(int)
    df['Landmarks_bin']     = (df['Landmarks'] == 'Yes').astype(int)

    df['Temperature']  = df['Temperature'].fillna(df['Temperature'].median())
    df['temp_bin']     = pd.cut(df['Temperature'], bins=[-99,0,10,20,30,99],
                                labels=[0,1,2,3,4]).astype(int)

    df['NumberofLanes'] = df['NumberofLanes'].fillna(df['NumberofLanes'].mode()[0])

    # Lag-derived features
    df['lag_1d_ratio']     = df['lag_1d']  / (df['geo_mean'] + 1e-9)
    df['lag_7d_ratio']     = df['lag_7d']  / (df['geo_mean'] + 1e-9)
    df['lag_1v7_diff']     = df['lag_1d']  - df['lag_7d']   # short vs long-term diff
    df['lag_1v2_diff']     = df['lag_1d']  - df['lag_2d']   # yesterday vs 2d ago
    df['roll7_cv']         = df['roll_7d_std'] / (df['roll_7d_mean'] + 1e-9)  # variability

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
    # Multi-day exact lags
    'lag_1d', 'lag_2d', 'lag_7d', 'lag_14d',
    'lag_1d_hr', 'lag_7d_hr',
    # Rolling stats
    'roll_3d_mean', 'roll_3d_std', 'roll_3d_max',
    'roll_7d_mean', 'roll_7d_std', 'roll_7d_max',
    'roll_14d_mean', 'roll_14d_std', 'roll_14d_max',
    # Geo stats
    'geo_mean', 'geo_std', 'geo_max', 'geo_median',
    # Trend
    'demand_trend',
    # Derived lag features
    'lag_1d_ratio', 'lag_7d_ratio', 'lag_1v7_diff', 'lag_1v2_diff', 'roll7_cv',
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

# ── Train / val split ─────────────────────────────────────────────────────────
# Val = day49 morning (different day from all lags → zero leakage)
# Train = day48 full
train_tr  = train[train['day'] == 48]
train_val = train[train['day'] == 49]

X_tr   = train_tr[feature_cols].values
y_tr   = train_tr['demand'].values
X_val  = train_val[feature_cols].values
y_val  = train_val['demand'].values
X_all  = train[feature_cols].values
y_all  = train['demand'].values
X_test = test[feature_cols].values

print(f'\n{len(feature_cols)} features | Train: {len(X_tr)} | Val: {len(X_val)}')

# ── Optuna: LightGBM ──────────────────────────────────────────────────────────
print('\n--- Optuna: LightGBM (60 trials) ---')

def lgb_objective(trial):
    params = {
        'objective': 'regression', 'metric': 'rmse',
        'n_estimators': 5000,
        'learning_rate':     trial.suggest_float('lr', 0.005, 0.1, log=True),
        'num_leaves':        trial.suggest_int('num_leaves', 31, 255),
        'max_depth':         trial.suggest_int('max_depth', 4, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'feature_fraction':  trial.suggest_float('feature_fraction', 0.4, 1.0),
        'bagging_fraction':  trial.suggest_float('bagging_fraction', 0.4, 1.0),
        'bagging_freq':      trial.suggest_int('bagging_freq', 1, 10),
        'reg_alpha':         trial.suggest_float('reg_alpha', 1e-4, 20.0, log=True),
        'reg_lambda':        trial.suggest_float('reg_lambda', 1e-4, 20.0, log=True),
        'random_state': SEED, 'verbose': -1, 'n_jobs': -1,
    }
    m = lgb.LGBMRegressor(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
    return max(0, 100 * r2_score(y_val, m.predict(X_val)))

study_lgb = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_lgb.optimize(lgb_objective, n_trials=60)
print(f'Best LGB val: {study_lgb.best_value:.4f}')
print('Params:', study_lgb.best_params)

# ── Optuna: XGBoost ───────────────────────────────────────────────────────────
print('\n--- Optuna: XGBoost (60 trials) ---')

def xgb_objective(trial):
    params = {
        'objective': 'reg:squarederror', 'tree_method': 'hist',
        'n_estimators': 5000,
        'learning_rate':    trial.suggest_float('lr', 0.005, 0.1, log=True),
        'max_depth':        trial.suggest_int('max_depth', 4, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 100),
        'subsample':        trial.suggest_float('subsample', 0.4, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-4, 20.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-4, 20.0, log=True),
        'random_state': SEED, 'n_jobs': -1,
        'early_stopping_rounds': 100,
    }
    m = xgb.XGBRegressor(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return max(0, 100 * r2_score(y_val, m.predict(X_val)))

study_xgb = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(xgb_objective, n_trials=60)
print(f'Best XGB val: {study_xgb.best_value:.4f}')
print('Params:', study_xgb.best_params)

# ── Train final models on all data ────────────────────────────────────────────
print('\n--- Training final models ---')

lgb_base = {'objective': 'regression', 'metric': 'rmse',
            'random_state': SEED, 'verbose': -1, 'n_jobs': -1,
            **{k: v for k, v in study_lgb.best_params.items()}}
lgb_base['learning_rate'] = lgb_base.pop('lr')

lgb_probe = lgb.LGBMRegressor(**lgb_base, n_estimators=5000)
lgb_probe.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
best_lgb_n = lgb_probe.best_iteration_
lgb_model = lgb.LGBMRegressor(**lgb_base, n_estimators=best_lgb_n)
lgb_model.fit(X_all, y_all)
lgb_val_preds  = lgb_probe.predict(X_val)
lgb_test_preds = lgb_model.predict(X_test)
print(f'LGB: {best_lgb_n} trees | val {max(0,100*r2_score(y_val,lgb_val_preds)):.4f}')

xgb_base = {'objective': 'reg:squarederror', 'tree_method': 'hist',
            'random_state': SEED, 'n_jobs': -1,
            **{k: v for k, v in study_xgb.best_params.items()}}
xgb_base['learning_rate'] = xgb_base.pop('lr')

xgb_probe = xgb.XGBRegressor(**xgb_base, n_estimators=5000, early_stopping_rounds=100)
xgb_probe.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
best_xgb_n = xgb_probe.best_iteration
xgb_model = xgb.XGBRegressor(**xgb_base, n_estimators=best_xgb_n)
xgb_model.fit(X_all, y_all)
xgb_val_preds  = xgb_probe.predict(X_val)
xgb_test_preds = xgb_model.predict(X_test)
print(f'XGB: {best_xgb_n} trees | val {max(0,100*r2_score(y_val,xgb_val_preds)):.4f}')

# ── Scipy blend optimisation ──────────────────────────────────────────────────
from scipy.optimize import minimize

val_matrix  = np.column_stack([lgb_val_preds,  xgb_val_preds])
test_matrix = np.column_stack([lgb_test_preds, xgb_test_preds])

def neg_r2(w):
    w = np.clip(w, 0, None)
    s = w.sum()
    if s < 1e-9: return 0.0
    pred = val_matrix @ (w / s)
    return -max(0, 100 * r2_score(y_val, pred))

res = minimize(neg_r2, x0=[1.0, 1.0], method='Nelder-Mead',
               options={'maxiter': 10000, 'xatol': 1e-6})
best_w = np.clip(res.x, 0, None)
best_w /= best_w.sum()
ens_val_preds  = val_matrix  @ best_w
ens_test_preds = test_matrix @ best_w
ens_score = max(0, 100 * r2_score(y_val, ens_val_preds))

print(f'\nEnsemble val: {ens_score:.4f}')
print(f'  LGB: {best_w[0]:.3f} | XGB: {best_w[1]:.3f}')

# ── Feature importance ────────────────────────────────────────────────────────
fi = pd.DataFrame({'feature': feature_cols, 'importance': lgb_model.feature_importances_})
fi = fi.sort_values('importance', ascending=False)
print('\nTop 20 features:')
print(fi.head(20).to_string(index=False))

# ── Submission ────────────────────────────────────────────────────────────────
final_preds = np.clip(ens_test_preds, 0, None)
submission = pd.DataFrame({'Index': test['Index'], 'demand': final_preds})
submission.to_csv('submission.csv', index=False)
print(f'\nSaved submission.csv | shape: {submission.shape}')
print(submission['demand'].describe())
