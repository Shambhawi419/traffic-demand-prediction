"""
V4: Fixed validation leakage + CatBoost + scipy blend optimisation

Root cause of V3 gap (OOF 99.91 vs LB 90.7):
  Val set = day 48 afternoon rows.
  lag_day48 was built from ALL of day 48, so for every val row the lag
  = the row's own label (perfect self-leakage).
  Model over-relied on lag; real test (day 49) had only imperfect lag.

Fix:
  Split day 48 at the cutoff FIRST. Build all lag/aggregate features
  using ONLY the day-48 training half (ts_min <= cutoff).
  Val rows then get lag from a genuinely different time window.
"""
import sys
sys.path.append('D:/Python_packages')

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import minimize
import lightgbm as lgb
import xgboost as xgb
try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print('CatBoost not available; running LGB+XGB ensemble only')
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
np.random.seed(SEED)

# ── Load ──────────────────────────────────────────────────────────────────────
train_raw = pd.read_csv('data/dataset/train.csv')
test_raw  = pd.read_csv('data/dataset/test.csv')
print('Train:', train_raw.shape, '| Test:', test_raw.shape)

def parse_ts(df):
    parts = df['timestamp'].str.split(':', expand=True).astype(int)
    df = df.copy()
    df['hour']   = parts[0]
    df['minute'] = parts[1]
    df['ts_min'] = df['hour'] * 60 + df['minute']
    return df

train_raw = parse_ts(train_raw)
test_raw  = parse_ts(test_raw)

# ── Time-based split that mirrors the actual test structure ───────────────────
# Test  = day 49, ts 2:15-13:45, lag from day 48 same timestamps (different day)
# Val   = day 49, ts 0:00-2:00  (what we have), lag from day 48 same timestamps
# Train = day 48 full (used as lag source AND as training rows)
# This is the ONLY split with zero leakage: val and test are both day 49,
# their lag always comes from a genuinely different day (day 48).
train_tr  = train_raw[train_raw['day'] == 48].copy()   # full day 48
train_val = train_raw[train_raw['day'] == 49].copy()   # day 49 morning (0-2am)

print(f'Train: {len(train_tr)} rows (day 48 full) | Val: {len(train_val)} rows (day 49 morning)')

# ── Build lag/aggregate features from day 48 (the training day) ───────────────
day48_tr = train_tr[['geohash', 'ts_min', 'hour', 'demand']].copy()

# Exact lag: same geohash + ts_min (from day48 train half only)
lag_exact = day48_tr[['geohash', 'ts_min', 'demand']].rename(columns={'demand': 'lag_day48'})

# Hour-bucket lag: geohash + hour (from day48 train half)
lag_hour = day48_tr.groupby(['geohash', 'hour'])['demand'].mean().reset_index()
lag_hour.columns = ['geohash', 'hour', 'lag_geo_hour']

# Broader area hour lag: prefix4 group + hour
day48_tr['geo_prefix4'] = day48_tr['geohash'].str[:4]
lag_area_hour = day48_tr.groupby(['geo_prefix4', 'hour'])['demand'].mean().reset_index()
lag_area_hour.columns = ['geo_prefix4', 'hour', 'lag_area_hour']

# Daily stats per geohash (from day48 train half)
geo_stats = day48_tr.groupby('geohash')['demand'].agg(
    geo_mean='mean', geo_std='std', geo_max='max',
    geo_min='min', geo_median='median'
).reset_index()
geo_stats['geo_std'] = geo_stats['geo_std'].fillna(0)

# Morning demand (0-6am) per geohash
morning = day48_tr[day48_tr['hour'] < 6].groupby('geohash')['demand'].mean().reset_index()
morning.columns = ['geohash', 'geo_morning_mean']

# Peak hour per geohash
peak = day48_tr.groupby(['geohash', 'hour'])['demand'].mean().reset_index()
peak = peak.loc[peak.groupby('geohash')['demand'].idxmax(), ['geohash', 'hour']]
peak.columns = ['geohash', 'geo_peak_hour']

# Geohash prefix5 × hour interaction demand
day48_tr['geo_prefix5'] = day48_tr['geohash'].str[:5]
geo5_hour = day48_tr.groupby(['geo_prefix5', 'hour'])['demand'].mean().reset_index()
geo5_hour.columns = ['geo_prefix5', 'hour', 'geo5_hour_mean']

global_mean = day48_tr['demand'].mean()

def attach_lags(df):
    df = df.copy()
    df['geo_prefix4'] = df['geohash'].str[:4]
    df['geo_prefix5'] = df['geohash'].str[:5]

    df = df.merge(lag_exact,     on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_hour,      on=['geohash', 'hour'],   how='left')
    df = df.merge(lag_area_hour, on=['geo_prefix4', 'hour'], how='left')
    df = df.merge(geo5_hour,     on=['geo_prefix5', 'hour'], how='left')
    df = df.merge(geo_stats,     on='geohash', how='left')
    df = df.merge(morning,       on='geohash', how='left')
    df = df.merge(peak,          on='geohash', how='left')

    lag_cols = ['lag_day48', 'lag_geo_hour', 'lag_area_hour', 'geo5_hour_mean',
                'geo_mean', 'geo_std', 'geo_max', 'geo_min', 'geo_median',
                'geo_morning_mean']
    for col in lag_cols:
        df[col] = df[col].fillna(global_mean)
    df['geo_peak_hour'] = df['geo_peak_hour'].fillna(8)
    return df

train_tr  = attach_lags(train_tr)
train_val = attach_lags(train_val)
test      = attach_lags(test_raw)

# Sanity check: val lag must NOT equal val demand (no leakage)
overlap = (train_val['lag_day48'] == train_val['demand']).sum()
print(f'Leakage check — val rows where lag_day48 == demand: {overlap} (must be 0 or near 0)')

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

    df['geo_prefix6']   = df['geohash'].str[:6]
    df['RoadType']      = df['RoadType'].fillna('Unknown')
    df['LargeVehicles'] = df['LargeVehicles'].fillna('Unknown')
    df['Landmarks']     = df['Landmarks'].fillna('Unknown')
    df['Weather']       = df['Weather'].fillna('Unknown')

    df['LargeVehicles_bin'] = (df['LargeVehicles'] == 'Allowed').astype(int)
    df['Landmarks_bin']     = (df['Landmarks'] == 'Yes').astype(int)
    df['road_capacity']     = df['NumberofLanes'] * (df['LargeVehicles_bin'] + 1)

    df['Temperature'] = df['Temperature'].fillna(df['Temperature'].median())
    df['temp_bin']    = pd.cut(df['Temperature'],
                               bins=[-99, 0, 10, 20, 30, 99],
                               labels=[0, 1, 2, 3, 4]).astype(int)
    # Weather × temp interaction
    weather_map = {'Sunny': 0, 'Cloudy': 1, 'Rainy': 2, 'Foggy': 3, 'Snowy': 4, 'Unknown': 5}
    df['weather_code']   = df['Weather'].map(weather_map).fillna(5).astype(int)
    df['weather_x_temp'] = df['weather_code'] * df['Temperature']

    df['NumberofLanes'] = df['NumberofLanes'].fillna(df['NumberofLanes'].mode()[0])

    # Lag-derived
    df['lag_ratio']      = df['lag_day48'] / (df['geo_mean'] + 1e-9)
    df['lag_vs_median']  = df['lag_day48'] - df['geo_median']
    df['hours_to_peak']  = (df['geo_peak_hour'] - df['hour']).abs()
    df['is_peak_hour']   = (df['hour'] == df['geo_peak_hour']).astype(int)

    return df

train_tr  = feature_engineer(train_tr)
train_val = feature_engineer(train_val)
test      = feature_engineer(test)

# ── Label encode ──────────────────────────────────────────────────────────────
cat_cols = ['geohash', 'geo_prefix4', 'geo_prefix5', 'geo_prefix6',
            'RoadType', 'Weather']
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train_tr[col], train_val[col], test[col]],
                         axis=0).astype(str)
    le.fit(combined)
    for df in [train_tr, train_val, test]:
        df[col + '_enc'] = le.transform(df[col].astype(str))

# ── Feature list ──────────────────────────────────────────────────────────────
feature_cols = [
    'lag_day48', 'lag_geo_hour', 'lag_area_hour', 'geo5_hour_mean',
    'lag_ratio', 'lag_vs_median',
    'geo_mean', 'geo_std', 'geo_max', 'geo_min', 'geo_median',
    'geo_morning_mean', 'geo_peak_hour', 'hours_to_peak', 'is_peak_hour',
    'day', 'day_of_week', 'day_sin', 'day_cos',
    'hour', 'minute', 'ts_min', 'time_of_day',
    'hour_sin', 'hour_cos', 'ts_sin', 'ts_cos',
    'NumberofLanes', 'LargeVehicles_bin', 'Landmarks_bin', 'road_capacity',
    'Temperature', 'temp_bin', 'weather_code', 'weather_x_temp',
    'geohash_enc', 'geo_prefix4_enc', 'geo_prefix5_enc', 'geo_prefix6_enc',
    'RoadType_enc', 'Weather_enc',
]
cat_feature_names = ['RoadType', 'Weather', 'LargeVehicles', 'Landmarks',
                     'geohash', 'geo_prefix4', 'geo_prefix5', 'geo_prefix6']

X_tr  = train_tr[feature_cols].values
y_tr  = train_tr['demand'].values
X_val = train_val[feature_cols].values
y_val = train_val['demand'].values
X_all = pd.concat([train_tr, train_val])[feature_cols].values
y_all = pd.concat([train_tr, train_val])['demand'].values
X_test = test[feature_cols].values

print(f'\nFeatures: {len(feature_cols)} | Train: {len(X_tr)} | Val: {len(X_val)}')

# ── Optuna: LightGBM ──────────────────────────────────────────────────────────
print('\n--- Optuna: LightGBM (60 trials) ---')

def lgb_objective(trial):
    params = {
        'objective': 'regression', 'metric': 'rmse',
        'n_estimators': 4000,
        'learning_rate':      trial.suggest_float('lr', 0.005, 0.1, log=True),
        'num_leaves':         trial.suggest_int('num_leaves', 31, 255),
        'max_depth':          trial.suggest_int('max_depth', 4, 12),
        'min_child_samples':  trial.suggest_int('min_child_samples', 10, 100),
        'feature_fraction':   trial.suggest_float('feature_fraction', 0.4, 1.0),
        'bagging_fraction':   trial.suggest_float('bagging_fraction', 0.4, 1.0),
        'bagging_freq':       trial.suggest_int('bagging_freq', 1, 10),
        'reg_alpha':          trial.suggest_float('reg_alpha', 1e-4, 20.0, log=True),
        'reg_lambda':         trial.suggest_float('reg_lambda', 1e-4, 20.0, log=True),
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
        'n_estimators': 4000,
        'learning_rate':    trial.suggest_float('lr', 0.005, 0.1, log=True),
        'max_depth':        trial.suggest_int('max_depth', 3, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 100),
        'subsample':        trial.suggest_float('subsample', 0.4, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-4, 20.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-4, 20.0, log=True),
        'random_state': SEED, 'n_jobs': -1,
    }
    m = xgb.XGBRegressor(**params, early_stopping_rounds=100)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return max(0, 100 * r2_score(y_val, m.predict(X_val)))

study_xgb = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(xgb_objective, n_trials=60)
print(f'Best XGB val: {study_xgb.best_value:.4f}')
print('Params:', study_xgb.best_params)

# ── Optuna: CatBoost ──────────────────────────────────────────────────────────
cat_val_preds = None
study_cat = None
if HAS_CATBOOST:
    print('\n--- Optuna: CatBoost (40 trials) ---')
    # CatBoost needs string categoricals — build Pool from DataFrame
    cat_str_cols = ['geohash', 'geo_prefix4', 'geo_prefix5', 'geo_prefix6',
                    'RoadType', 'Weather', 'LargeVehicles', 'Landmarks']
    cat_feature_cols = [c for c in feature_cols if c not in
                        [x+'_enc' for x in cat_str_cols]]  # numeric-only cols
    # Add string cat cols on top
    cat_all_cols = cat_feature_cols + cat_str_cols

    from catboost import Pool as CatPool
    def make_pool(df_source, y_arr):
        df_cat = df_source[cat_feature_cols + cat_str_cols].copy()
        for c in cat_str_cols:
            df_cat[c] = df_cat[c].astype(str)
        return CatPool(df_cat, label=y_arr, cat_features=cat_str_cols)

    pool_tr  = make_pool(train_tr,  y_tr)
    pool_val = make_pool(train_val, y_val)

    def cat_objective(trial):
        params = {
            'iterations': 3000,
            'learning_rate':       trial.suggest_float('lr', 0.01, 0.3, log=True),
            'depth':               trial.suggest_int('depth', 4, 10),
            'l2_leaf_reg':         trial.suggest_float('l2_leaf_reg', 1e-2, 20.0, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temp', 0.0, 1.0),
            'random_strength':     trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
            'random_seed': SEED, 'verbose': False,
            'early_stopping_rounds': 100,
            'loss_function': 'RMSE',
        }
        m = CatBoostRegressor(**params)
        m.fit(pool_tr, eval_set=pool_val)
        return max(0, 100 * r2_score(y_val, m.predict(pool_val)))

    study_cat = optuna.create_study(direction='maximize',
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
    study_cat.optimize(cat_objective, n_trials=40)
    print(f'Best CatBoost val: {study_cat.best_value:.4f}')

# ── Train final models on FULL data ───────────────────────────────────────────
print('\n--- Training final models on full data ---')

lgb_base = {'objective': 'regression', 'metric': 'rmse',
            'random_state': SEED, 'verbose': -1, 'n_jobs': -1,
            'learning_rate':     study_lgb.best_params['lr'],
            'num_leaves':        study_lgb.best_params['num_leaves'],
            'max_depth':         study_lgb.best_params['max_depth'],
            'min_child_samples': study_lgb.best_params['min_child_samples'],
            'feature_fraction':  study_lgb.best_params['feature_fraction'],
            'bagging_fraction':  study_lgb.best_params['bagging_fraction'],
            'bagging_freq':      study_lgb.best_params['bagging_freq'],
            'reg_alpha':         study_lgb.best_params['reg_alpha'],
            'reg_lambda':        study_lgb.best_params['reg_lambda'],
            }

lgb_probe = lgb.LGBMRegressor(**lgb_base, n_estimators=4000)
lgb_probe.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
best_lgb_n = lgb_probe.best_iteration_
lgb_model = lgb.LGBMRegressor(**lgb_base, n_estimators=best_lgb_n)
lgb_model.fit(X_all, y_all)
lgb_test_preds = lgb_model.predict(X_test)
lgb_val_preds  = lgb_probe.predict(X_val)
print(f'LGB: {best_lgb_n} trees | val {max(0,100*r2_score(y_val,lgb_val_preds)):.4f}')

xgb_base = {'objective': 'reg:squarederror', 'tree_method': 'hist',
            'random_state': SEED, 'n_jobs': -1,
            'learning_rate':    study_xgb.best_params['lr'],
            'max_depth':        study_xgb.best_params['max_depth'],
            'min_child_weight': study_xgb.best_params['min_child_weight'],
            'subsample':        study_xgb.best_params['subsample'],
            'colsample_bytree': study_xgb.best_params['colsample_bytree'],
            'reg_alpha':        study_xgb.best_params['reg_alpha'],
            'reg_lambda':       study_xgb.best_params['reg_lambda'],
            }

xgb_probe = xgb.XGBRegressor(**xgb_base, n_estimators=4000, early_stopping_rounds=100)
xgb_probe.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
best_xgb_n = xgb_probe.best_iteration
xgb_model = xgb.XGBRegressor(**xgb_base, n_estimators=best_xgb_n)
xgb_model.fit(X_all, y_all)
xgb_test_preds = xgb_model.predict(X_test)
xgb_val_preds  = xgb_probe.predict(X_val)
print(f'XGB: {best_xgb_n} trees | val {max(0,100*r2_score(y_val,xgb_val_preds)):.4f}')

all_val_preds  = [lgb_val_preds,  xgb_val_preds]
all_test_preds = [lgb_test_preds, xgb_test_preds]
model_names    = ['LGB', 'XGB']

if HAS_CATBOOST and study_cat is not None:
    cat_base = {'loss_function': 'RMSE', 'random_seed': SEED, 'verbose': False,
                'early_stopping_rounds': 100,
                'learning_rate':       study_cat.best_params['lr'],
                'depth':               study_cat.best_params['depth'],
                'l2_leaf_reg':         study_cat.best_params['l2_leaf_reg'],
                'bagging_temperature': study_cat.best_params['bagging_temp'],
                'random_strength':     study_cat.best_params['random_strength'],
                'iterations': 3000,
                }
    cat_probe = CatBoostRegressor(**cat_base)
    cat_probe.fit(pool_tr, eval_set=pool_val)
    best_cat_n = cat_probe.best_iteration_

    pool_all  = make_pool(pd.concat([train_tr, train_val]), y_all)
    pool_test = make_pool(test, np.zeros(len(test)))
    cat_base_final = {k: v for k, v in cat_base.items()
                      if k != 'early_stopping_rounds'}
    cat_base_final['iterations'] = best_cat_n
    cat_model = CatBoostRegressor(**cat_base_final)
    cat_model.fit(pool_all)
    cat_test_preds = cat_model.predict(pool_test)
    cat_val_preds  = cat_probe.predict(pool_val)
    all_val_preds.append(cat_val_preds)
    all_test_preds.append(cat_test_preds)
    model_names.append('CatBoost')
    print(f'CatBoost: {best_cat_n} trees | val {max(0,100*r2_score(y_val,cat_val_preds)):.4f}')

# ── Optimise blend weights with scipy ─────────────────────────────────────────
n_models = len(all_val_preds)
val_matrix  = np.column_stack(all_val_preds)
test_matrix = np.column_stack(all_test_preds)

def neg_r2(weights):
    weights = np.array(weights)
    weights = np.clip(weights, 0, None)
    if weights.sum() < 1e-9:
        return 0.0
    w = weights / weights.sum()
    blended = val_matrix @ w
    return -r2_score(y_val, blended)

result = minimize(neg_r2, x0=np.ones(n_models) / n_models,
                  method='Nelder-Mead',
                  options={'maxiter': 10000, 'xatol': 1e-6, 'fatol': 1e-6})
opt_weights = np.clip(result.x, 0, None)
opt_weights /= opt_weights.sum()

print('\n--- Ensemble ---')
for name, w in zip(model_names, opt_weights):
    print(f'  {name}: {w:.3f}')

ensemble_val_preds  = val_matrix  @ opt_weights
ensemble_test_preds = test_matrix @ opt_weights
ens_val_score = max(0, 100 * r2_score(y_val, ensemble_val_preds))
print(f'Ensemble val score: {ens_val_score:.4f}')

# ── Feature importance ────────────────────────────────────────────────────────
fi = pd.DataFrame({'feature': feature_cols,
                   'importance': lgb_model.feature_importances_})
fi = fi.sort_values('importance', ascending=False)
print('\nTop 15 features:')
print(fi.head(15).to_string(index=False))

# ── Submission ────────────────────────────────────────────────────────────────
final_preds = np.clip(ensemble_test_preds, 0, None)
submission  = pd.DataFrame({'Index': test_raw['Index'], 'demand': final_preds})
submission.to_csv('submission.csv', index=False)
print(f'\nSaved submission.csv | shape: {submission.shape}')
print(submission['demand'].describe())
