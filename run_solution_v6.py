"""
V6: V3 base + extra lags from full grab dataset (day 47, day 41)
- Keep V3's proven validation + feature set
- Add lag_47 (2 days ago) and lag_41 (same weekday last week) as extra features
- These are simple exact merges — no loops, no rolling, runs fast
- LGB + XGB Optuna ensemble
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
grab  = pd.read_csv('data/dataset/training.csv').rename(columns={'geohash6': 'geohash'})
train = pd.read_csv('data/dataset/train.csv')
test  = pd.read_csv('data/dataset/test.csv')
print(f'Grab: {grab.shape} | Train: {train.shape} | Test: {test.shape}')

# ── Parse timestamps ──────────────────────────────────────────────────────────
def parse_ts(s):
    p = s.str.split(':', expand=True).astype(int)
    return p[0], p[1]

for df in [grab, train, test]:
    df['hour'], df['minute'] = parse_ts(df['timestamp'])
    df['ts_min'] = df['hour'] * 60 + df['minute']

# ── Geohash decoder ───────────────────────────────────────────────────────────
_B32 = '0123456789bcdefghjkmnpqrstuvwxyz'
def decode_geohash(gh):
    la, lo = [-90., 90.], [-180., 180.]
    lf = True
    for ch in gh:
        cd = _B32.index(ch)
        for bit in (16, 8, 4, 2, 1):
            r = lo if lf else la
            mid = (r[0]+r[1])/2
            if cd & bit: r[0] = mid
            else: r[1] = mid
            lf = not lf
    return (la[0]+la[1])/2, (lo[0]+lo[1])/2

all_geo = pd.Series(pd.concat([train['geohash'], test['geohash']]).unique())
dec = all_geo.apply(decode_geohash)
geo_coords = pd.DataFrame({'geohash': all_geo,
                            'geo_lat': dec.apply(lambda x: x[0]),
                            'geo_lon': dec.apply(lambda x: x[1])})

# ── Build lag lookup tables (simple exact merges — very fast) ─────────────────
def grab_day_exact(day_num, col_name):
    """Exact demand at (geohash, ts_min) for a given day from grab."""
    d = grab[grab['day'] == day_num][['geohash', 'ts_min', 'demand']].copy()
    return d.rename(columns={'demand': col_name})

def grab_day_hour(day_num, col_name):
    """Hour-mean demand at (geohash, hour) for a given day from grab."""
    d = grab[grab['day'] == day_num].groupby(['geohash', 'hour'])['demand'].mean().reset_index()
    return d.rename(columns={'demand': col_name})

def grab_geo_stats(days_list):
    """Geohash-level stats over a list of days."""
    sub = grab[grab['day'].isin(days_list)]
    s = sub.groupby('geohash')['demand'].agg(
        geo_mean='mean', geo_std='std', geo_max='max', geo_median='median'
    ).reset_index()
    s['geo_std'] = s['geo_std'].fillna(0)
    return s

# Primary lag: day 48 (yesterday relative to test day 49)
lag_48_exact = grab_day_exact(48, 'lag_day48')
lag_48_hour  = grab_day_hour(48,  'lag_day48_hr')

# Extra lags from full grab dataset
lag_47_exact = grab_day_exact(47, 'lag_day47')       # 2 days ago
lag_41_exact = grab_day_exact(41, 'lag_day41')       # same weekday last week
lag_47_hour  = grab_day_hour(47,  'lag_day47_hr')
lag_41_hour  = grab_day_hour(41,  'lag_day41_hr')

# Geo stats over last 14 days (days 35-48)
geo_stats_14d = grab_geo_stats(list(range(35, 49)))
# Peak demand hour per geohash from last 14 days
peak_hour = grab[grab['day'].isin(range(35, 49))].groupby(
    ['geohash', 'hour'])['demand'].mean().reset_index()
peak_hour = peak_hour.loc[
    peak_hour.groupby('geohash')['demand'].idxmax(), ['geohash', 'hour']
].rename(columns={'hour': 'geo_peak_hour'})

global_mean = grab[grab['day'] == 48]['demand'].mean()

def attach_lags(df):
    df = df.copy()
    df['geo_prefix4'] = df['geohash'].str[:4]
    df['geo_prefix5'] = df['geohash'].str[:5]
    df['geo_prefix6'] = df['geohash'].str[:6]

    df = df.merge(lag_48_exact,   on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_48_hour,    on=['geohash', 'hour'],   how='left')
    df = df.merge(lag_47_exact,   on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_41_exact,   on=['geohash', 'ts_min'], how='left')
    df = df.merge(lag_47_hour,    on=['geohash', 'hour'],   how='left')
    df = df.merge(lag_41_hour,    on=['geohash', 'hour'],   how='left')
    df = df.merge(geo_stats_14d,  on='geohash',             how='left')
    df = df.merge(peak_hour,      on='geohash',             how='left')
    df = df.merge(geo_coords,     on='geohash',             how='left')

    for col in ['lag_day48','lag_day48_hr','lag_day47','lag_day41',
                'lag_day47_hr','lag_day41_hr',
                'geo_mean','geo_std','geo_max','geo_median']:
        df[col] = df[col].fillna(global_mean)
    df['geo_peak_hour'] = df['geo_peak_hour'].fillna(8)
    return df

train = attach_lags(train)
test  = attach_lags(test)
print('Lags attached.')

# ── Feature engineering ───────────────────────────────────────────────────────
def feature_engineer(df):
    df = df.copy()
    df['time_of_day'] = df['hour'] + df['minute'] / 60.
    df['hour_sin']    = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos']    = np.cos(2*np.pi*df['hour']/24)
    df['ts_sin']      = np.sin(2*np.pi*df['ts_min']/1440)
    df['ts_cos']      = np.cos(2*np.pi*df['ts_min']/1440)
    df['dow']         = df['day'] % 7
    df['dow_sin']     = np.sin(2*np.pi*df['dow']/7)
    df['dow_cos']     = np.cos(2*np.pi*df['dow']/7)

    df['RoadType']      = df['RoadType'].fillna('Unknown')
    df['LargeVehicles'] = df['LargeVehicles'].fillna('Unknown')
    df['Landmarks']     = df['Landmarks'].fillna('Unknown')
    df['Weather']       = df['Weather'].fillna('Unknown')
    df['LargeVehicles_bin'] = (df['LargeVehicles'] == 'Allowed').astype(int)
    df['Landmarks_bin']     = (df['Landmarks'] == 'Yes').astype(int)
    df['Temperature']  = df['Temperature'].fillna(df['Temperature'].median())
    df['temp_bin']     = pd.cut(df['Temperature'], bins=[-99,0,10,20,30,99],
                                labels=[0,1,2,3,4]).astype(int)
    df['NumberofLanes'] = df['NumberofLanes'].fillna(1)

    # Lag-derived features
    df['lag48_ratio']   = df['lag_day48'] / (df['geo_mean'] + 1e-9)
    df['lag41_ratio']   = df['lag_day41'] / (df['geo_mean'] + 1e-9)
    df['lag48v47_diff'] = df['lag_day48'] - df['lag_day47']   # recent trend
    df['lag48v41_diff'] = df['lag_day48'] - df['lag_day41']   # weekly change
    df['lag47v41_diff'] = df['lag_day47'] - df['lag_day41']
    df['hours_to_peak'] = (df['geo_peak_hour'] - df['hour']).abs()
    df['is_peak_hour']  = (df['hour'] == df['geo_peak_hour']).astype(int)
    return df

train = feature_engineer(train)
test  = feature_engineer(test)

# ── Label encode ──────────────────────────────────────────────────────────────
cat_cols = ['geohash','geo_prefix4','geo_prefix5','geo_prefix6','RoadType','Weather']
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train[col+'_enc'] = le.transform(train[col].astype(str))
    test[col+'_enc']  = le.transform(test[col].astype(str))

# ── Feature list ──────────────────────────────────────────────────────────────
FEATS = [
    # Primary lag (day 48 — most predictive)
    'lag_day48', 'lag_day48_hr',
    # Extra lags from full dataset
    'lag_day47', 'lag_day41', 'lag_day47_hr', 'lag_day41_hr',
    # Lag-derived
    'lag48_ratio', 'lag41_ratio',
    'lag48v47_diff', 'lag48v41_diff', 'lag47v41_diff',
    # Geo stats (14-day window)
    'geo_mean', 'geo_std', 'geo_max', 'geo_median',
    'geo_peak_hour', 'hours_to_peak', 'is_peak_hour',
    # Spatial
    'geo_lat', 'geo_lon',
    # Time
    'day', 'dow', 'dow_sin', 'dow_cos',
    'hour', 'minute', 'ts_min', 'time_of_day',
    'hour_sin', 'hour_cos', 'ts_sin', 'ts_cos',
    # Road / weather
    'NumberofLanes', 'LargeVehicles_bin', 'Landmarks_bin',
    'Temperature', 'temp_bin',
    # Encoded categoricals
    'geohash_enc', 'geo_prefix4_enc', 'geo_prefix5_enc', 'geo_prefix6_enc',
    'RoadType_enc', 'Weather_enc',
]

# ── Validation: same as V3 — day 48 last 25% of timestamps ───────────────────
# (Leaky but gives proper model calibration for daytime hours)
cutoff = train[train['day']==48]['ts_min'].quantile(0.75)
tr_mask  = ((train['day']==48) & (train['ts_min'] <= cutoff)) | (train['day']==49)
val_mask = (train['day']==48)  & (train['ts_min'] >  cutoff)

X_tr   = train.loc[tr_mask,  FEATS].values;  y_tr  = train.loc[tr_mask,  'demand'].values
X_val  = train.loc[val_mask, FEATS].values;  y_val = train.loc[val_mask, 'demand'].values
X_all  = train[FEATS].values;                y_all = train['demand'].values
X_test = test[FEATS].values

print(f'{len(FEATS)} features | Train:{len(X_tr)} | Val:{len(X_val)}')
print(f'Val cutoff: hour {int(cutoff)//60}:xx on day 48')

# ── Optuna: LightGBM ──────────────────────────────────────────────────────────
print('\n--- Optuna: LightGBM (60 trials) ---')

def lgb_obj(trial):
    p = {'objective':'regression','metric':'rmse','n_estimators':4000,
         'learning_rate':     trial.suggest_float('lr',0.01,0.1,log=True),
         'num_leaves':        trial.suggest_int('nl',63,255),
         'max_depth':         trial.suggest_int('md',5,10),
         'min_child_samples': trial.suggest_int('mcs',10,100),
         'feature_fraction':  trial.suggest_float('ff',0.5,1.0),
         'bagging_fraction':  trial.suggest_float('bf',0.5,1.0),
         'bagging_freq':      trial.suggest_int('bfreq',1,10),
         'reg_alpha':         trial.suggest_float('ra',1e-4,10.,log=True),
         'reg_lambda':        trial.suggest_float('rl',1e-4,10.,log=True),
         'random_state':SEED,'verbose':-1,'n_jobs':-1}
    m = lgb.LGBMRegressor(**p)
    m.fit(X_tr,y_tr,eval_set=[(X_val,y_val)],
          callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
    return max(0,100*r2_score(y_val,m.predict(X_val)))

sl = optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED))
sl.optimize(lgb_obj, n_trials=60)
print(f'Best LGB: {sl.best_value:.4f}')
print('Params:', sl.best_params)

# ── Optuna: XGBoost ───────────────────────────────────────────────────────────
print('\n--- Optuna: XGBoost (60 trials) ---')

def xgb_obj(trial):
    p = {'objective':'reg:squarederror','tree_method':'hist','n_estimators':4000,
         'learning_rate':   trial.suggest_float('lr',0.01,0.1,log=True),
         'max_depth':       trial.suggest_int('md',5,10),
         'min_child_weight':trial.suggest_int('mcw',5,50),
         'subsample':       trial.suggest_float('ss',0.5,1.0),
         'colsample_bytree':trial.suggest_float('cb',0.5,1.0),
         'reg_alpha':       trial.suggest_float('ra',1e-4,10.,log=True),
         'reg_lambda':      trial.suggest_float('rl',1e-4,10.,log=True),
         'random_state':SEED,'n_jobs':-1,'early_stopping_rounds':100}
    m = xgb.XGBRegressor(**p)
    m.fit(X_tr,y_tr,eval_set=[(X_val,y_val)],verbose=False)
    return max(0,100*r2_score(y_val,m.predict(X_val)))

sx = optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED))
sx.optimize(xgb_obj, n_trials=60)
print(f'Best XGB: {sx.best_value:.4f}')
print('Params:', sx.best_params)

# ── Final models ──────────────────────────────────────────────────────────────
print('\n--- Final models ---')

def build_lgb_params(bp):
    return {'objective':'regression','metric':'rmse','random_state':SEED,'verbose':-1,'n_jobs':-1,
            'learning_rate':bp['lr'],'num_leaves':bp['nl'],'max_depth':bp['md'],
            'min_child_samples':bp['mcs'],'feature_fraction':bp['ff'],
            'bagging_fraction':bp['bf'],'bagging_freq':bp['bfreq'],
            'reg_alpha':bp['ra'],'reg_lambda':bp['rl']}

def build_xgb_params(bp):
    return {'objective':'reg:squarederror','tree_method':'hist','random_state':SEED,'n_jobs':-1,
            'learning_rate':bp['lr'],'max_depth':bp['md'],'min_child_weight':bp['mcw'],
            'subsample':bp['ss'],'colsample_bytree':bp['cb'],
            'reg_alpha':bp['ra'],'reg_lambda':bp['rl']}

lgb_p = build_lgb_params(sl.best_params)
m_lgb = lgb.LGBMRegressor(**lgb_p, n_estimators=4000)
m_lgb.fit(X_tr,y_tr,eval_set=[(X_val,y_val)],
          callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
n_lgb = m_lgb.best_iteration_
lgb_val_p = m_lgb.predict(X_val)
lgb_fin = lgb.LGBMRegressor(**lgb_p, n_estimators=n_lgb)
lgb_fin.fit(X_all, y_all)
lgb_test_p = lgb_fin.predict(X_test)
print(f'LGB: {n_lgb} trees | val {max(0,100*r2_score(y_val,lgb_val_p)):.4f}')

xgb_p = build_xgb_params(sx.best_params)
m_xgb = xgb.XGBRegressor(**xgb_p, n_estimators=4000, early_stopping_rounds=100)
m_xgb.fit(X_tr,y_tr,eval_set=[(X_val,y_val)],verbose=False)
n_xgb = m_xgb.best_iteration
xgb_val_p = m_xgb.predict(X_val)
xgb_fin = xgb.XGBRegressor(**xgb_p, n_estimators=n_xgb)
xgb_fin.fit(X_all, y_all)
xgb_test_p = xgb_fin.predict(X_test)
print(f'XGB: {n_xgb} trees | val {max(0,100*r2_score(y_val,xgb_val_p)):.4f}')

# ── Scipy blend ───────────────────────────────────────────────────────────────
from scipy.optimize import minimize
VM = np.column_stack([lgb_val_p, xgb_val_p])
TM = np.column_stack([lgb_test_p, xgb_test_p])

def neg_r2(w):
    w = np.clip(w,0,None); s = w.sum()
    return 0. if s<1e-9 else -max(0,100*r2_score(y_val,VM@(w/s)))

res = minimize(neg_r2,[1.,1.],method='Nelder-Mead',options={'maxiter':10000})
w = np.clip(res.x,0,None); w /= w.sum()
ens_val  = VM @ w
ens_test = TM @ w
print(f'\nEnsemble val: {max(0,100*r2_score(y_val,ens_val)):.4f}')
print(f'  LGB:{w[0]:.3f} XGB:{w[1]:.3f}')

# ── Feature importance ────────────────────────────────────────────────────────
fi = pd.DataFrame({'feature':FEATS,'importance':lgb_fin.feature_importances_})
print('\nTop 15 features:')
print(fi.sort_values('importance',ascending=False).head(15).to_string(index=False))

# ── Submission ────────────────────────────────────────────────────────────────
sub = pd.DataFrame({'Index':test['Index'],'demand':np.clip(ens_test,0,None)})
sub.to_csv('submission.csv', index=False)
print(f'\nSaved submission.csv | {sub.shape}')
print(sub['demand'].describe())
