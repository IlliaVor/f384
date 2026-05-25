"""
═══════════════════════════════════════════════════════════════════════════════
NASA C-MAPSS Turbofan Engine RUL Prediction — Full ML Pipeline
═══════════════════════════════════════════════════════════════════════════════
Dataset  : NASA CMAPSS (FD001–FD004)
Task     : Remaining Useful Life (RUL) regression
Models   : Ridge Regression, Random Forest, XGBoost, LightGBM
Metrics  : RMSE, MAE, R², NASA Asymmetric Score
Features : Raw sensors + rolling stats (mean/std) + cycle ratios
Author   : Turbofan ML Project
═══════════════════════════════════════════════════════════════════════════════
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, time, os
warnings.filterwarnings('ignore')

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR     = Path('/Users/admin/Downloads/CMaps')
OUTPUT_DIR   = Path('/Users/admin/Downloads/')
DATASETS     = ['FD001', 'FD002', 'FD003', 'FD004']
COLS         = ['unit','cycle','os1','os2','os3'] + [f's{i}' for i in range(1,22)]
GOOD_SENSORS = ['s2','s3','s4','s7','s9','s11','s12','s14','s17','s20','s21']
RUL_CLIP     = 125      # Piecewise-linear RUL cap (industry best practice)
WINDOW       = 30       # Rolling statistics window (cycles)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_train(fd: str) -> pd.DataFrame:
    """Load training data and compute ground-truth RUL labels."""
    df = pd.read_csv(DATA_DIR / f'train_{fd}.txt', sep=r'\s+', header=None, names=COLS)
    max_cycle = df.groupby('unit')['cycle'].max().reset_index()
    max_cycle.columns = ['unit', 'max_cycle']
    df = df.merge(max_cycle, on='unit')
    df['RUL_true'] = df['max_cycle'] - df['cycle']
    df['RUL']      = df['RUL_true'].clip(upper=RUL_CLIP)  # clipped target
    return df.drop('max_cycle', axis=1)

def load_test(fd: str):
    """Load test data and ground-truth RUL from RUL file."""
    te  = pd.read_csv(DATA_DIR / f'test_{fd}.txt',  sep=r'\s+', header=None, names=COLS)
    rul = pd.read_csv(DATA_DIR / f'RUL_{fd}.txt',   sep=r'\s+', header=None, names=['RUL'])
    last = te.sort_values('cycle').groupby('unit').last().reset_index()
    last['RUL_true'] = rul['RUL'].values
    return te, last

# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame, scaler=None, fit_scaler=True):
    """
    Build feature matrix:
      - MinMax-normalised sensor readings
      - Rolling mean & std (window = WINDOW cycles) per engine
      - Normalised cycle position (cycle_ratio) + cycle²
    """
    df = df.sort_values(['unit', 'cycle']).copy()

    # Normalise sensor columns
    if fit_scaler:
        scaler = MinMaxScaler()
        df[GOOD_SENSORS] = scaler.fit_transform(df[GOOD_SENSORS])
    else:
        df[GOOD_SENSORS] = scaler.transform(df[GOOD_SENSORS])

    # Rolling statistics per engine
    grp = df.groupby('unit')
    for s in GOOD_SENSORS:
        df[f'{s}_rmean'] = grp[s].transform(
            lambda x: x.rolling(WINDOW, min_periods=1).mean())
        df[f'{s}_rstd']  = grp[s].transform(
            lambda x: x.rolling(WINDOW, min_periods=1).std().fillna(0))

    # Temporal features
    df['cycle_ratio'] = df['cycle'] / df.groupby('unit')['cycle'].transform('max')
    df['cycle_sq']    = df['cycle'] ** 2

    return df, scaler

def feature_cols():
    base = GOOD_SENSORS + ['os1','os2','os3','cycle_ratio','cycle_sq']
    roll = [f'{s}_rmean' for s in GOOD_SENSORS] + [f'{s}_rstd' for s in GOOD_SENSORS]
    return base + roll

FEAT_COLS = feature_cols()

# ─────────────────────────────────────────────────────────────────────────────
# 3. NASA SCORING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def nasa_score(true: np.ndarray, pred: np.ndarray) -> float:
    """
    Asymmetric penalty: late predictions (over-estimate RUL) are penalised
    more heavily than early predictions.
      d < 0  →  exp(-d/13) − 1   (early prediction, lighter penalty)
      d ≥ 0  →  exp( d/10) − 1   (late  prediction, heavier penalty)
    """
    d = pred - true
    scores = np.where(d < 0, np.exp(-d/13) - 1, np.exp(d/10) - 1)
    return float(scores.sum())

# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
def build_models():
    return {
        'Ridge Regression': Ridge(alpha=10),
        'Random Forest':    RandomForestRegressor(
                                n_estimators=200, max_depth=12,
                                random_state=42, n_jobs=-1),
        'XGBoost':          xgb.XGBRegressor(
                                n_estimators=400, learning_rate=0.05,
                                max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, random_state=42,
                                verbosity=0),
        'LightGBM':         lgb.LGBMRegressor(
                                n_estimators=400, learning_rate=0.05,
                                num_leaves=63, subsample=0.8,
                                colsample_bytree=0.8, random_state=42,
                                verbose=-1),
    }

# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def train_evaluate(fd: str = 'FD001'):
    print(f"\n{'='*60}")
    print(f"  Dataset: {fd}")
    print(f"{'='*60}")

    # Load
    train_raw = load_train(fd)
    _, test_last = load_test(fd)
    test_raw,_  = load_test(fd)

    # Feature engineering (fit scaler on train, apply to test)
    train_fe, scaler = engineer_features(train_raw, fit_scaler=True)
    test_fe,  _      = engineer_features(
        test_raw.assign(RUL=0, RUL_true=0), scaler=scaler, fit_scaler=False)

    # Keep last snapshot per test engine
    test_last_fe = test_fe.groupby('unit').last().reset_index()
    test_last_fe['RUL_true'] = test_last.set_index('unit').loc[
        test_last_fe['unit'].values, 'RUL_true'].values

    X_train = train_fe[FEAT_COLS].fillna(0)
    y_train = train_fe['RUL']
    X_test  = test_last_fe[FEAT_COLS].fillna(0)
    y_test  = test_last_fe['RUL_true']

    print(f"  Train: {X_train.shape}   Test: {X_test.shape}")

    # Train & evaluate each model
    results = {}
    for name, mdl in build_models().items():
        t0    = time.time()
        mdl.fit(X_train, y_train)
        preds = mdl.predict(X_test).clip(0, RUL_CLIP)
        rmse  = np.sqrt(mean_squared_error(y_test, preds))
        mae   = mean_absolute_error(y_test, preds)
        r2    = np.corrcoef(y_test, preds)[0,1]**2
        ns    = nasa_score(y_test.values, preds)
        elapsed = time.time() - t0

        results[name] = dict(RMSE=rmse, MAE=mae, R2=r2,
                             NASA_Score=ns, preds=preds, model=mdl,
                             train_time=elapsed)
        print(f"  {name:22s}  RMSE={rmse:6.2f}  MAE={mae:6.2f}"
              f"  R²={r2:.3f}  NASA={ns:8.1f}  ({elapsed:.1f}s)")

    # Identify best by RMSE
    best = min(results, key=lambda m: results[m]['RMSE'])
    print(f"\n  ★ Best model: {best} (RMSE={results[best]['RMSE']:.2f})")
    return results, y_test, X_test, X_train, y_train

# ─────────────────────────────────────────────────────────────────────────────
# 6. BUSINESS IMPACT METRICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_business_impact(true_ruls: np.ndarray, pred_ruls: np.ndarray,
                             cost_failure=50_000, cost_cbm=3_000,
                             cost_scheduled=5_000):
    """
    Simplified maintenance cost model.
    Returns dict with cost comparison for three strategies.
    """
    n = len(true_ruls)
    # Reactive: pay failure cost when engine not maintained before RUL=0
    react_cost = sum(cost_failure if r < 10 else 0 for r in true_ruls)
    # Scheduled: fixed interval maintenance (every 60 cycles)
    sched_cost = n * cost_scheduled
    # CBM: maintain when predicted RUL < 30 (with some prediction noise)
    cbm_cost = 0
    for true, pred in zip(true_ruls, pred_ruls):
        if pred < 30:
            cbm_cost += cost_cbm          # planned maintenance
        elif true < 5:
            cbm_cost += cost_failure      # missed failure
    return dict(Reactive=react_cost, Scheduled=sched_cost, CBM_AI=cbm_cost)

# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # Run on all four datasets and collect summary
    summary_rows = []
    for fd in DATASETS:
        try:
            results, y_test, X_test, X_train, y_train = train_evaluate(fd)
            best = min(results, key=lambda m: results[m]['RMSE'])
            r = results[best]
            biz = compute_business_impact(y_test.values, r['preds'])
            summary_rows.append({
                'Dataset': fd,
                'Best Model': best,
                'RMSE': round(r['RMSE'],2),
                'MAE':  round(r['MAE'],2),
                'R²':   round(r['R2'],3),
                'NASA Score': round(r['NASA_Score'],1),
                'CBM Cost ($)': biz['CBM_AI'],
                'Reactive Cost ($)': biz['Reactive'],
                'Cost Saving (%)': round((biz['Reactive']-biz['CBM_AI'])/max(biz['Reactive'],1)*100,1)
            })
        except Exception as e:
            print(f"  ERROR on {fd}: {e}")

    print("\n\n" + "═"*75)
    print("  FULL DATASET SUMMARY")
    print("═"*75)
    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))
    summary.to_csv(OUTPUT_DIR / 'model_summary.csv', index=False)
    print(f"\nSummary saved to {OUTPUT_DIR/'model_summary.csv'}")
