"""
================================================================================
PHASE-2 LIFE EXPECTANCY PREDICTION — GOLD STANDARD HPC PIPELINE (LEAKAGE-FREE)
================================================================================
Dataset  : data2p.csv  (74,592 rows × 416 cols, 3,108 CONUS counties 2000-2023)
Target   : MeanLifeExpectency  (available 2000-2019 only)
Models   : Random Forest · XGBoost · LightGBM   (SVM/CNN deliberately excluded)
CV       : GroupKFold(k=5) on GEOID — prevents spatial leakage
SHAP     : TreeSHAP (exact, interventional) on pruned feature set
Outputs  : Every metric, plot-ready CSV, SHAP arrays, model pickles
HPC      : sbatch --cpus-per-task=64 --mem=256G  (GPU not needed)

Design decisions documented inline.  Set TEST_MODE = True for a 5-min smoke-test.
================================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS & COMPATIBILITY CHECK
# ─────────────────────────────────────────────────────────────────────────────
import sys, os, json, pickle, time, gc, warnings, traceback, re
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

# sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)
from sklearn.inspection import permutation_importance

# gradient boosters
try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False
    warnings.warn("xgboost not installed — will be skipped")

try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False
    warnings.warn("lightgbm not installed — will be skipped")

# SHAP (required for interpretability)
try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    warnings.warn("shap not installed — SHAP section will be skipped")

from joblib import Parallel, delayed

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIGURATION  ← edit these before submitting to HPC
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path.cwd()   

DATA_FILE = BASE_DIR / "data2p.csv"
OUTPUT_DIR = BASE_DIR / f"Results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── execution mode ──────────────────────────────────────────────────────────
TEST_MODE = False          # True → quick smoke-test (50 counties, 5 iter)

env_n_jobs = int(os.getenv("N_JOBS", -1))
if env_n_jobs == -1:
    N_JOBS = max(1, (os.cpu_count() or 2) - 1)
else:
    N_JOBS = env_n_jobs

RANDOM_STATE = 42

# ── validation ──────────────────────────────────────────────────────────────
N_FOLDS   = 5              # GroupKFold splits

# ── feature pruning ─────────────────────────────────────────────────────────
PRUNING_THRESHOLD = 0.001

# ── SHAP sample size ────────────────────────────────────────────────────────
SHAP_SAMPLE_SIZE   = 5_000
SHAP_BG_SIZE       = 500

# ── hyperparameter search ───────────────────────────────────────────────────
N_ITER_SEARCH = 5 if TEST_MODE else 50

# ── temporal coverage toggle ─────────────────────────────────────────────────
USE_MODALITY_YEARS = True

# ── GPU (XGBoost only, ignored if no CUDA) ──────────────────────────────────
def _detect_xgb_device():
    if not XGB_OK:
        return "cpu"
    for dev in ("cuda", "cpu"):
        try:
            m = xgb.XGBRegressor(
                tree_method="gpu_hist" if dev == "cuda" else "hist",
                predictor="gpu_predictor" if dev == "cuda" else "cpu_predictor",
                device=dev,
                n_estimators=1,
                verbosity=0,
                random_state=RANDOM_STATE,
            )
            m.fit(np.random.rand(10, 3), np.random.rand(10))
            return dev
        except Exception:
            continue
    return "cpu"

XGB_DEVICE = _detect_xgb_device()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  LOGGING
# ─────────────────────────────────────────────────────────────────────────────
LOG_FILE = OUTPUT_DIR / "pipeline.log"

def log(msg: str, level: str = "INFO") -> None:
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = f"[{ts}] [{level}] {msg}"
    print(out, flush=True)
    with open(LOG_FILE, "a") as fh:
        fh.write(out + "\n")

def log_sep(title: str = "") -> None:
    bar = "=" * 78
    log(bar)
    if title:
        log(f"  {title.upper()}")
        log(bar)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FEATURE RENAMING  (PHARM)
# ─────────────────────────────────────────────────────────────────────────────
PROTECTED_COLS = {"GEOID", "year", "STATEFP", "COUNTYFP", "NAME"}

def _sanitize_feature_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"[:,\s]+", "_", name)
    name = re.sub(r"__+", "_", name)
    name = name.strip("_")
    return name

def build_rename_map(columns: list, target_col: str) -> dict:
    protected = PROTECTED_COLS | {target_col}
    rmap = {}

    PREFIX_RULES = [
        ("AIR_aerosol_index",       "AirQuality_aeRunoffsol_index"),
        ("AIR_co_mean",             "AirQuality_CO"),
        ("AIR_no2_mean",            "AirQuality_NO2"),
        ("ECON_",                   "Economic_"),
        ("GHM_",                    "HumanModification_"),
        ("LS57_BSI",                "Landsat_BSI"),
        ("LS57_EVI",                "Landsat_EVI"),
        ("LS57_NDMI",               "Landsat_NDMI"),
        ("LS57_NDVI",               "Landsat_NDVI"),
        ("LS57_NDWI",               "Landsat_NDWI"),
        ("LS57_SAVI",               "Landsat_SAVI"),
        ("LS57_SR_B1",              "Landsat_SR_B1"),
        ("LS57_SR_B2",              "Landsat_SR_B2"),
        ("LS57_SR_B3",              "Landsat_SR_B3"),
        ("LS57_SR_B4",              "Landsat_SR_B4"),
        ("LS57_SR_B5",              "Landsat_SR_B5"),
        ("LS57_SR_B7",              "Landsat_SR_B7"),
        ("META_canopy_cover_1m",    "Canopy_cover_1m"),
        ("META_canopy_cover_5m",    "Canopy_cover_5m"),
        ("META_canopy_height",      "Canopy_height_m"),
        ("PRISM_days_tmax_over_35C","Climate_DaysTmaxOver35C"),
        ("PRISM_days_tmin_over_20C","Climate_NightsTminOver20C"),
        ("PRISM_days_tmin_under_0C","Climate_DaysTminUnder0C"),
        ("PRISM_summer_ppt_sum",    "Climate_SummerPrecip_mm"),
        ("PRISM_winter_ppt_sum",    "Climate_WinterPrecip_mm"),
        ("PRISM_ppt_sum",           "Climate_AnnualPrecip_mm"),
        ("PRISM_summer_tmax",       "Climate_SummerTmax_C"),
        ("PRISM_summer_tmean",      "Climate_SummerTmean_C"),
        ("PRISM_tdmean",            "Climate_DewpointMean_C"),
        ("PRISM_tmax",              "Climate_AnnTmax_C"),
        ("PRISM_tmean",             "Climate_AnnTmean_C"),
        ("PRISM_tmin",              "Climate_AnnTmin_C"),
        ("PRISM_winter_tmean",      "Climate_WinterTmean_C"),
        ("PRISM_winter_tmin",       "Climate_WinterTmin_C"),
        ("PRISM_vpdmax",            "Climate_VPDmax_hPa"),
        ("PRISM_vpdmin",            "Climate_VPDmin_hPa"),
        ("SOIL_bulk_density_0cm",   "Soil_BulkDensity_Surface"),
        ("SOIL_bulk_density_30cm",  "Soil_BulkDensity_30cm"),
        ("SOIL_clay_0cm",           "Soil_Clay_Surface_pct"),
        ("SOIL_clay_30cm",          "Soil_Clay_30cm_pct"),
        ("SOIL_org_carbon_0cm",     "Soil_OrgCarbon_Surface"),
        ("SOIL_org_carbon_30cm",    "Soil_OrgCarbon_30cm"),
        ("SOIL_ph_0cm",             "Soil_pH_Surface"),
        ("SOIL_ph_30cm",            "Soil_pH_30cm"),
        ("SOIL_sand_0cm",           "Soil_Sand_Surface_pct"),
        ("SOIL_sand_30cm",          "Soil_Sand_30cm_pct"),
        ("TERRA_aet",               "TerraClimate_ActualET"),
        ("TERRA_def",               "TerraClimate_WaterDeficit"),
        ("TERRA_pdsi_best_month",   "TerraClimate_PDSI_Best"),
        ("TERRA_pdsi_worst_month",  "TerraClimate_PDSI_Worst"),
        ("TERRA_pet",               "TerraClimate_PotentialET"),
        ("TERRA_ro",                "TerraClimate_Runoff"),
        ("TERRA_soil",              "TerraClimate_SoilMoisture"),
        ("TERRA_srad",              "TerraClimate_SolarRad"),
        ("TERRA_swe",               "TerraClimate_SnowWaterEq"),
        ("TERRA_vs",                "TerraClimate_WindSpeed"),
    ]

    SUFFIX_RULES = [
        ("_max",    "_Max"),
        ("_min",    "_Min"),
        ("_mean",   "_Mean"),
        ("_p10",    "_P10"),
        ("_p20",    "_P20"),
        ("_p30",    "_P30"),
        ("_p40",    "_P40"),
        ("_p50",    "_Median"),
        ("_p60",    "_P60"),
        ("_p70",    "_P70"),
        ("_p80",    "_P80"),
        ("_p90",    "_P90"),
        ("_p99",    "_P99"),
        ("_stdDev", "_StdDev"),
    ]

    for col in columns:
        if col in protected:
            rmap[col] = col
            continue

        name = col
        for raw, clean in PREFIX_RULES:
            if name.startswith(raw):
                name = clean + name[len(raw):]
                break
        for raw, clean in SUFFIX_RULES:
            if name.endswith(raw):
                name = name[:-len(raw)] + clean
                break
        name = _sanitize_feature_name(name)
        rmap[col] = name

    return rmap


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MODALITY DEFINITIONS & YEAR RANGES
# ─────────────────────────────────────────────────────────────────────────────
MODALITY_YEAR_RANGES = {
    "AirQuality"    : (2019, 2023),
    "Economic"      : (2014, 2023),
    "HumanModification": (2000, 2023),
    "Landsat"       : (2000, 2019),
    "Canopy"        : (2000, 2023),
    "Climate"       : (2000, 2023),
    "Soil"          : (2000, 2023),
    "TerraClimate"  : (2000, 2023),
}

MODALITY_PREFIX_MAP = {
    "AirQuality"      : ["AirQuality_"],
    "Economic"        : ["Economic_"],
    "HumanModification": ["HumanModification_"],
    "Landsat"         : ["Landsat_"],
    "Canopy"          : ["Canopy_"],
    "Climate"         : ["Climate_"],
    "Soil"            : ["Soil_"],
    "TerraClimate"    : ["TerraClimate_"],
}

TARGET_YEAR_RANGE = (2000, 2019)

def get_modality_cols(feature_cols: list, modality_key: str) -> list:
    prefixes = MODALITY_PREFIX_MAP[modality_key]
    return [c for c in feature_cols if any(c.startswith(p) for p in prefixes)]

def get_overlap_years(modality_key: str) -> tuple:
    m_start, m_end = MODALITY_YEAR_RANGES[modality_key]
    t_start, t_end = TARGET_YEAR_RANGE
    return max(m_start, t_start), min(m_end, t_end)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  METRICS HELPER
# ─────────────────────────────────────────────────────────────────────────────
def compute_all_metrics(y_true, y_pred, label: str = "") -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)

    try:
        r2   = r2_score(y_true, y_pred)
        mae  = mean_absolute_error(y_true, y_pred)
        mse  = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        with np.errstate(divide="ignore", invalid="ignore"):
            mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100
        pearson_r, _ = stats.pearsonr(y_true, y_pred)
    except Exception:
        r2 = mae = mse = rmse = mape = pearson_r = np.nan

    return {
        "label"    : label,
        "n"        : n,
        "R2"       : round(r2,       6),
        "MAE"      : round(mae,      6),
        "RMSE"     : round(rmse,     6),
        "MSE"      : round(mse,      6),
        "MAPE_pct" : round(mape,     4),
        "Pearson_r": round(pearson_r,6),
    }

def summarise_folds(fold_metrics: list) -> dict:
    if not fold_metrics:
        return {}
    keys = [k for k in fold_metrics[0] if k not in ("label", "n")]
    summary = {"n_folds": len(fold_metrics)}
    for k in keys:
        vals = [fm[k] for fm in fold_metrics if not np.isnan(fm[k])]
        summary[f"{k}_mean"] = round(float(np.mean(vals)), 6)
        summary[f"{k}_std"]  = round(float(np.std(vals)),  6)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PREPROCESSING (ISOLATED INSIDE CV LOOP)
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_fit(X_train: pd.DataFrame):
    X = X_train.replace([np.inf, -np.inf], np.nan)
    medians    = X.median(numeric_only=True)
    lower_clip = X.quantile(0.001)
    upper_clip = X.quantile(0.999)
    return medians, lower_clip, upper_clip

def preprocess_transform(X: pd.DataFrame, medians, lower_clip, upper_clip) -> pd.DataFrame:
    X = X.replace([np.inf, -np.inf], np.nan).copy()
    X = X.fillna(medians)
    X = X.clip(lower=lower_clip, upper=upper_clip, axis=1)
    return X

class PreprocessorWrapper(BaseEstimator, TransformerMixin):
    """
    Scikit-learn wrapper to enforce strict preprocessing isolation 
    during grid search / hyperparameter tuning.
    """
    def __init__(self):
        self.medians_ = None
        self.lo_ = None
        self.hi_ = None

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.medians_, self.lo_, self.hi_ = preprocess_fit(X_df)
        return self

    def transform(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return preprocess_transform(X_df, self.medians_, self.lo_, self.hi_)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
def build_rf_search_space() -> dict:
    return {
        "n_estimators":      [1200, 1500, 1800],
        "max_depth":         [30, 40, 50],
        "min_samples_split": [2, 4],
        "min_samples_leaf":  [1, 2],
        "max_features":      ["sqrt", 0.3],
        "max_samples":       [0.85, 0.95],
    }

def build_xgb_search_space() -> dict:
    return {
        "n_estimators":      [1500, 2000, 2500],
        "max_depth":         [8, 10, 12],
        "learning_rate":     [0.01, 0.02],
        "subsample":         [0.8, 0.9],
        "colsample_bytree":  [0.4, 0.5, 0.6],
        "reg_alpha":         [0, 0.1, 1.0],
        "reg_lambda":        [1.0, 5.0, 10.0],
        "min_child_weight":  [3, 5],
        "gamma":             [0, 0.1],
    }

def build_lgb_search_space() -> dict:
    return {
        "n_estimators":      [1500, 2000, 2500],
        "max_depth":         [10, 12, 14],
        "learning_rate":     [0.01, 0.02, 0.05],
        "num_leaves":        [63, 95, 127],
        "subsample":         [0.6, 0.7, 0.8],
        "colsample_bytree":  [0.5, 0.6, 0.7],
        "reg_alpha":         [0, 0.1, 1.0],
        "reg_lambda":        [5.0, 10.0, 15.0],
        "min_child_samples": [10, 20],
    }

def _make_xgb_estimator(params: dict = None):
    global XGB_DEVICE
    if not XGB_OK:
        raise RuntimeError("xgboost not installed")
    base = {
        "verbosity": 0,
        "random_state": RANDOM_STATE,
        "nthread": os.cpu_count() or 8,
    }
    if XGB_DEVICE == "cuda":
        base.update({"tree_method": "gpu_hist", "predictor": "gpu_predictor", "device": "cuda"})
    else:
        base.update({"tree_method": "hist", "predictor": "cpu_predictor", "device": "cpu"})

    merged = {**base, **(params or {})}
    return xgb.XGBRegressor(**merged)

def make_base_estimator(model_name: str, params: dict = None):
    defaults = {"random_state": RANDOM_STATE, "n_jobs": N_JOBS}
    p = {**defaults, **(params or {})}

    if model_name == "RF":
        return RandomForestRegressor(**p)
    elif model_name == "XGB":
        return _make_xgb_estimator(params)
    elif model_name == "LGB":
        lgb_defaults = {"verbosity": -1, "random_state": RANDOM_STATE, "n_jobs": N_JOBS, "force_col_wise": True}
        merged = {**lgb_defaults, **(params or {})}
        return lgb.LGBMRegressor(**merged)
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CROSS-VALIDATION RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run_cv(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
           model_name: str, model_params: dict,
           n_folds: int = N_FOLDS, label: str = "", years: pd.Series = None) -> tuple:
    gkf  = GroupKFold(n_splits=n_folds)
    fold_metrics  = []
    all_preds     = []

    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups), 1):
        t0 = time.time()

        X_tr_raw, X_te_raw = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te         = y.iloc[tr_idx], y.iloc[te_idx]

        medians, lo, hi = preprocess_fit(X_tr_raw)
        X_tr = preprocess_transform(X_tr_raw, medians, lo, hi)
        X_te = preprocess_transform(X_te_raw, medians, lo, hi)

        model = make_base_estimator(model_name, model_params)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)

        if years is not None:
            year_te = years.iloc[te_idx].values
        elif "year" in X_te_raw.columns:
            year_te = X_te_raw["year"].values
        else:
            year_te = np.repeat(np.nan, len(te_idx))

        fm = compute_all_metrics(y_te, preds, label=f"{label}_fold{fold_i}")
        fold_metrics.append(fm)

        elapsed = time.time() - t0
        log(f"  [{label}] Fold {fold_i}/{n_folds}: "
            f"R²={fm['R2']:.4f}  MAE={fm['MAE']:.4f}  "
            f"RMSE={fm['RMSE']:.4f}  MAPE={fm['MAPE_pct']:.2f}%  "
            f"r={fm['Pearson_r']:.4f}  ({elapsed:.1f}s)")

        preds_df = pd.DataFrame({
            "GEOID"    : groups.iloc[te_idx].values,
            "year"     : year_te,
            "actual"   : y_te.values,
            "predicted": preds,
            "residual" : y_te.values - preds,
            "abs_error": np.abs(y_te.values - preds),
            "fold"     : fold_i,
        })
        all_preds.append(preds_df)

    summary       = summarise_folds(fold_metrics)
    all_preds_df  = pd.concat(all_preds, ignore_index=True)
    return fold_metrics, summary, all_preds_df


# ─────────────────────────────────────────────────────────────────────────────
# 9.  HYPERPARAMETER TUNING (REWRITTEN FOR LEAKAGE PREVENTION)
# ─────────────────────────────────────────────────────────────────────────────
def tune_model(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
               model_name: str, n_iter: int = N_ITER_SEARCH) -> tuple:
    gkf  = GroupKFold(n_splits=N_FOLDS)
    base = make_base_estimator(model_name)

    raw_search_space = {
        "RF" : build_rf_search_space,
        "XGB": build_xgb_search_space,
        "LGB": build_lgb_search_space,
    }[model_name]()
    
    # Prepend 'model__' to parameters so they route correctly through the Pipeline
    search_space = {f"model__{k}": v for k, v in raw_search_space.items()}

    # Assemble the airtight pipeline
    pipe = Pipeline([
        ("preprocessor", PreprocessorWrapper()),
        ("model", base)
    ])

    log(f"  Tuning {model_name}: {n_iter} iterations, {N_FOLDS}-fold grouped CV ...")
    t0 = time.time()

    # Pass RAW, unprocessed data directly to RandomizedSearchCV
    search = RandomizedSearchCV(
        estimator          = pipe,
        param_distributions= search_space,
        n_iter             = n_iter,
        cv                 = gkf.split(X, y, groups),
        scoring            = "neg_root_mean_squared_error",
        refit              = False,
        n_jobs             = 1,
        random_state       = RANDOM_STATE,
        verbose            = 0,
        error_score        = "raise",
    )
    search.fit(X, y)

    # Strip the 'model__' prefix before returning the optimal parameters
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    best_rmse   = -search.best_score_
    elapsed     = time.time() - t0
    
    log(f"  {model_name} best CV-RMSE: {best_rmse:.4f}  ({elapsed:.1f}s)")
    log(f"  Best params: {best_params}")
    return best_params, best_rmse


# ─────────────────────────────────────────────────────────────────────────────
# 10.  FEATURE IMPORTANCE & PRUNING
# ─────────────────────────────────────────────────────────────────────────────
def get_feature_importances(model, feature_names: list) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        imp = np.zeros(len(feature_names))

    df = pd.DataFrame({
        "Feature"   : feature_names,
        "Importance": imp,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1
    return df

def prune_features(X: pd.DataFrame, importance_df: pd.DataFrame,
                   threshold: float = PRUNING_THRESHOLD) -> tuple:
    keep = importance_df.loc[importance_df["Importance"] >= threshold, "Feature"].tolist()
    drop = [f for f in X.columns if f not in keep]
    return X[keep], keep, drop


# ─────────────────────────────────────────────────────────────────────────────
# 11.  SHAP COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────
def compute_shap(model, X_full: pd.DataFrame, model_name: str,
                 sample_size: int = SHAP_SAMPLE_SIZE,
                 bg_size: int     = SHAP_BG_SIZE) -> tuple:
    if not SHAP_OK:
        return None, None, None

    log(f"  Computing TreeSHAP ({model_name}): sample={sample_size}, bg={bg_size} ...")
    t0 = time.time()

    X_sample = X_full.sample(n=min(sample_size, len(X_full)), random_state=RANDOM_STATE)
    X_bg     = X_full.sample(n=min(bg_size, len(X_full)), random_state=RANDOM_STATE + 1)

    explainer_kwargs = {
        "data": X_bg,
        "feature_perturbation": "interventional",
    }
    explainer = shap.TreeExplainer(model, **explainer_kwargs)

    n_batches = 5
    batches   = np.array_split(X_sample, n_batches)

    def _batch_shap(batch):
        try:
            return explainer.shap_values(batch, check_additivity=False)
        except TypeError:
            return explainer.shap_values(batch)

    results    = Parallel(n_jobs=N_JOBS)(delayed(_batch_shap)(b) for b in batches)
    shap_vals  = np.vstack(results)

    mean_abs   = np.abs(shap_vals).mean(axis=0)
    shap_imp   = pd.DataFrame({
        "Feature"      : X_sample.columns.tolist(),
        "Mean_|SHAP|"  : mean_abs,
        "TreeImportance": (model.feature_importances_
                           if hasattr(model, "feature_importances_")
                           else np.nan),
    }).sort_values("Mean_|SHAP|", ascending=False).reset_index(drop=True)
    shap_imp["SHAP_Rank"] = shap_imp.index + 1

    elapsed = time.time() - t0
    log(f"  SHAP complete ({elapsed:.1f}s). Top-3: {shap_imp['Feature'].head(3).tolist()}")
    return shap_vals, X_sample, shap_imp


# ─────────────────────────────────────────────────────────────────────────────
# 12.  DIAGNOSTIC OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
def make_bracket_table(preds_df: pd.DataFrame) -> pd.DataFrame:
    bins   = [60, 70, 74, 76.5, 79, 95]
    labels = ["60-70", "70-74", "74-76.5", "76.5-79", "79-95"]
    preds_df = preds_df.copy()
    preds_df["LE_Bracket"] = pd.cut(preds_df["actual"], bins=bins, labels=labels)

    def _rmse(x):
        return np.sqrt((x**2).mean())

    tbl = (preds_df.groupby("LE_Bracket", observed=True)
           .agg(
               Unique_Counties=("GEOID",    "nunique"),
               Count          =("actual",   "count"),
               Mean_LE        =("actual",   "mean"),
               Std_LE         =("actual",   "std"),
               MAE            =("abs_error","mean"),
               RMSE           =("residual", _rmse),
               Mean_Residual  =("residual", "mean"),
           )
           .reset_index())
    return tbl

def make_temporal_table(preds_df: pd.DataFrame) -> pd.DataFrame:
    if "year" not in preds_df.columns:
        return pd.DataFrame(columns=["year", "n_counties", "R2", "MAE", "RMSE", "MSE", "MAPE_pct", "Pearson_r"])
    rows = []
    for yr, grp in preds_df.groupby("year", observed=True):
        if pd.isna(yr):
            continue
        m = compute_all_metrics(grp["actual"], grp["predicted"], label=str(yr))
        rows.append({"year": yr, **m, "n_counties": grp["GEOID"].nunique()})
    if not rows:
        return pd.DataFrame(columns=["year", "n_counties", "R2", "MAE", "RMSE", "MSE", "MAPE_pct", "Pearson_r"])
    return pd.DataFrame(rows).sort_values("year")

def make_county_error_table(preds_df: pd.DataFrame) -> tuple:
    tbl = (preds_df.groupby("GEOID")
           .agg(Mean_LE   =("actual",    "mean"),
                MAE        =("abs_error", "mean"),
                Mean_Resid =("residual",  "mean"),
                N_Years    =("actual",    "count"))
           .reset_index()
           .sort_values("MAE"))
    return tbl.head(10), tbl.tail(10).sort_values("MAE", ascending=False)

def make_residual_stats(preds_df: pd.DataFrame) -> pd.DataFrame:
    r = preds_df["residual"].dropna()
    sw_stat, sw_p = stats.shapiro(r.sample(min(5000, len(r)), random_state=RANDOM_STATE))
    rows = [
        ("Mean_Residual",   r.mean()),
        ("Std_Residual",    r.std()),
        ("Skewness",        stats.skew(r)),
        ("Kurtosis",        stats.kurtosis(r)),
        ("Shapiro_W",       sw_stat),
        ("Shapiro_p",       sw_p),
        ("Min_Residual",    r.min()),
        ("Max_Residual",    r.max()),
        ("CI95_lower",      np.percentile(r, 2.5)),
        ("CI95_upper",      np.percentile(r, 97.5)),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


# ─────────────────────────────────────────────────────────────────────────────
# 13.  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def main():
    log_sep("PHASE-2 LIFE EXPECTANCY PREDICTION — GOLD STANDARD PIPELINE")
    
    log_sep("Step 1: Data Loading & Strict Validation")
    t0 = time.time()
    df_raw = pd.read_csv(DATA_FILE, dtype={"GEOID": str, "STATEFP": str, "COUNTYFP": str})
    
    # -------------------------------------------------------------------------
    # [TWEAK 1] STRICT CONUS & TERRITORY EXCLUSION
    # -------------------------------------------------------------------------
    if "STATEFP" in df_raw.columns:
        df_raw["STATEFP"] = df_raw["STATEFP"].astype(str).str.zfill(2)
        exclude_fips = ['02', '15', '60', '66', '69', '72', '78']
        len_before = len(df_raw)
        df_raw = df_raw[~df_raw["STATEFP"].isin(exclude_fips)].reset_index(drop=True)
        log(f"Excluded {len_before - len(df_raw):,} non-CONUS rows (AK, HI, Territories).")
    
    log(f"Base CONUS DataFrame: {df_raw.shape[0]:,} rows × {df_raw.shape[1]:,} columns")

    # -------------------------------------------------------------------------
    # [TWEAK 2] STRICT TARGET ISOLATION
    # -------------------------------------------------------------------------
    le_cols = [c for c in df_raw.columns if "life" in c.lower() and "expect" in c.lower()]
    if not le_cols:
        log("FATAL: Cannot find life expectancy column!", "ERROR")
        sys.exit(1)
        
    target_col = le_cols[0] 
    le_leakage_cols = [c for c in le_cols if c != target_col] 
    
    log(f"Target column designated as: '{target_col}'")
    if le_leakage_cols:
        log(f"Quarantined {len(le_leakage_cols)} additional LE columns to prevent leakage: {le_leakage_cols}")

    missing = df_raw.isnull().sum()
    cols_with_missing = (missing[missing > 0]
                         .reset_index()
                         .rename(columns={"index":"col", 0:"n_missing"}))
    cols_with_missing["pct_missing"] = cols_with_missing["n_missing"] / len(df_raw) * 100
    cols_with_missing.to_csv(OUTPUT_DIR / "data_quality_missing_report.csv", index=False)
    log(f"Columns with missing values: {len(cols_with_missing)}")
    log(f"Target NaN rows: {df_raw[target_col].isna().sum():,}")

    log_sep("Step 2: Publication-Ready Feature Renaming (PHARM)")
    rename_map = build_rename_map(df_raw.columns.tolist(), target_col)
    df = df_raw.rename(columns=rename_map)
    
    le_leakage_cols = [rename_map.get(c, c) for c in le_leakage_cols]

    log_sep("Step 3: Year Filtering")
    yr_start, yr_end = TARGET_YEAR_RANGE
    # We keep 'df' intact for later COVID forecasting. 
    # df_target is strictly 2000-2019 for training.
    df_target = df[(df["year"] >= yr_start) & (df["year"] <= yr_end)].copy()
    df_target = df_target.dropna(subset=[target_col]).reset_index(drop=True)
    log(f"After year filter ({yr_start}-{yr_end}) + target dropna: {len(df_target):,} rows")

    if TEST_MODE:
        sample_geoids = df_target["GEOID"].unique()[:50]
        df_target = df_target[df_target["GEOID"].isin(sample_geoids)].reset_index(drop=True)
        log(f"TEST_MODE → {len(df_target):,} rows (50 counties)")

    log_sep("Step 4: Feature Matrix")
    meta_cols = ["GEOID", "year", "STATEFP", "COUNTYFP", "NAME", target_col]
    feature_cols = [c for c in df_target.columns if c not in meta_cols and c not in le_leakage_cols]

    y      = df_target[target_col].astype(float)
    groups = df_target["GEOID"]
    years  = df_target["year"]
    X      = df_target[feature_cols].copy()

    modality_membership = {}
    for mk in MODALITY_PREFIX_MAP:
        cols = get_modality_cols(feature_cols, mk)
        modality_membership[mk] = cols
        log(f"  {mk:15s}: {len(cols):4d} features")

    log(f"\nFull feature matrix: {X.shape[0]:,} × {X.shape[1]:,}")

    # =========================================================================
    # MODIFIED STEP 5: HARDCODED TOURNAMENT (BYPASSES 11-HOUR SEARCH)
    # =========================================================================
    log_sep("Step 5: Model Tuning Tournament (BYPASSED - HARDCODED OPTIMA)")
    
    candidates = ["RF"]
    if XGB_OK: candidates.append("XGB")
    if LGB_OK: candidates.append("LGB")

    # Hardcoded best parameters from HPC Run Results_20260426_122920
    best_params_all = {
        "LGB": {'subsample': 0.6, 'reg_lambda': 15.0, 'reg_alpha': 0, 'num_leaves': 127, 'n_estimators': 1500, 'min_child_samples': 10, 'max_depth': 14, 'learning_rate': 0.05, 'colsample_bytree': 0.6},
        "XGB": {'subsample': 0.8, 'reg_lambda': 1.0, 'reg_alpha': 0.1, 'n_estimators': 2000, 'min_child_weight': 5, 'max_depth': 8, 'learning_rate': 0.02, 'gamma': 0, 'colsample_bytree': 0.4},
        "RF":  {'n_estimators': 1800, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_samples': 0.95, 'max_features': 'sqrt', 'max_depth': 50}
    }

    # Reconstruct the tournament dataframe so Step 13 export doesn't crash
    tournament_rows = [
        {"model": "LGB", "CV_RMSE": 1.4552, "best_params": json.dumps(best_params_all["LGB"])},
        {"model": "XGB", "CV_RMSE": 1.4575, "best_params": json.dumps(best_params_all["XGB"])},
        {"model": "RF",  "CV_RMSE": 1.4946, "best_params": json.dumps(best_params_all["RF"])}
    ]
    tournament_df = pd.DataFrame(tournament_rows).sort_values("CV_RMSE")
    tournament_df.to_csv(OUTPUT_DIR / "model_tournament.csv", index=False)

    # Force the winner
    winner_name   = tournament_df.iloc[0]["model"]
    winner_params = best_params_all[winner_name]
    log(f"\n🏆 Winner (Hardcoded): {winner_name}  (CV-RMSE={tournament_df.iloc[0]['CV_RMSE']:.4f})")
    # =========================================================================

    log_sep("Step 6: Full Grouped CV — All Models")
    all_model_summaries = []
    preds_by_model      = {}

    for mname in candidates:
        if mname not in best_params_all:
            continue
        log(f"\n--- {mname} full CV ---")
        fold_metrics, summary, preds_df = run_cv(
            X, y, groups,
            model_name   = mname,
            model_params = best_params_all[mname],
            label        = mname,
            years        = years,
        )
        summary["model"] = mname
        all_model_summaries.append(summary)
        preds_by_model[mname] = preds_df
        preds_df.to_csv(OUTPUT_DIR / f"cv_predictions_{mname}.csv", index=False)

    log_sep("Step 7: Train Final Model on Full Dataset")
    # Imputation limits are fitted ONLY on the 2000-2019 X matrix
    medians_f, lo_f, hi_f = preprocess_fit(X)
    X_final = preprocess_transform(X, medians_f, lo_f, hi_f)

    final_model = make_base_estimator(winner_name, winner_params)
    final_model.fit(X_final, y)

    log_sep("Step 8: Feature Importance & Pruning")
    imp_df = get_feature_importances(final_model, feature_cols)
    
    X_pruned, kept, dropped = prune_features(X_final, imp_df, PRUNING_THRESHOLD)
    log(f"Pruning threshold={PRUNING_THRESHOLD}: kept {len(kept)} / dropped {len(dropped)} features")

    final_model_pruned = make_base_estimator(winner_name, winner_params)
    final_model_pruned.fit(X_pruned, y)

    log("Running CV on pruned model to verify performance ...")
    X_for_pruned_cv = X[kept].copy()
    fold_metrics_p, summary_p, preds_p = run_cv(
        X_for_pruned_cv, y, groups,
        model_name   = winner_name,
        model_params = winner_params,
        label        = f"{winner_name}_pruned",
        years        = years,
    )
    summary_p["model"] = f"{winner_name}_pruned"
    preds_by_model[f"{winner_name}_pruned"] = preds_p

    log_sep("Step 9: TreeSHAP (interventional, pruned feature set)")
    shap_vals, X_shap_sample, shap_imp_df = compute_shap(
        final_model_pruned, X_pruned,
        model_name  = winner_name,
        sample_size = SHAP_SAMPLE_SIZE,
        bg_size     = SHAP_BG_SIZE,
    )

    if shap_vals is not None:
        np.save(OUTPUT_DIR / "shap_values.npy", shap_vals)
        X_shap_sample.to_csv(OUTPUT_DIR / "shap_sample_X.csv", index=False)
        shap_imp_df.to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)

    log_sep("Step 10: Ablation Study (Single-modality + Leave-One-Out)")
    ablation_rows = []

    base_summary = next((s for s in all_model_summaries if s["model"] == winner_name), summary_p)
    ablation_rows.append({
        "ablation_type"  : "FULL_MODEL",
        "modality"       : "ALL",
        "n_features"     : len(feature_cols),
        "R2_mean"        : base_summary["R2_mean"],
        "MAE_mean"       : base_summary["MAE_mean"],
        "RMSE_mean"      : base_summary["RMSE_mean"],
    })

    for mk in MODALITY_PREFIX_MAP:
        mod_cols = modality_membership[mk]
        if not mod_cols:
            continue

        if USE_MODALITY_YEARS:
            ov_start, ov_end = get_overlap_years(mk)
            if ov_start > ov_end:
                continue
            mask = (df_target["year"] >= ov_start) & (df_target["year"] <= ov_end)
            X_ab    = df_target.loc[mask, mod_cols].copy()
            y_ab    = y[mask]
            grp_ab  = groups[mask]
            yrs_ab  = years[mask]
        else:
            X_ab    = X[mod_cols].copy()
            y_ab    = y
            grp_ab  = groups
            yrs_ab  = years

        if len(y_ab) < N_FOLDS * 2:
            continue

        try:
            _, sm_summary, _ = run_cv(X_ab, y_ab, grp_ab, winner_name, winner_params, label=f"SINGLE_{mk}", years=yrs_ab)
            ablation_rows.append({
                "ablation_type"  : "SINGLE_MODALITY",
                "modality"       : mk,
                "n_features"     : len(mod_cols),
                "R2_mean"        : sm_summary["R2_mean"],
                "MAE_mean"       : sm_summary["MAE_mean"],
                "RMSE_mean"      : sm_summary["RMSE_mean"],
            })
        except Exception:
            pass

        loo_cols = [c for c in feature_cols if c not in mod_cols]
        if not loo_cols:
            continue
        X_loo = X[loo_cols].copy()

        try:
            _, loo_summary, _ = run_cv(X_loo, y, groups, winner_name, winner_params, label=f"LOO_{mk}", years=years)
            ablation_rows.append({
                "ablation_type"  : "LEAVE_ONE_OUT",
                "modality"       : mk,
                "n_features"     : len(loo_cols),
                "R2_mean"        : loo_summary["R2_mean"],
                "MAE_mean"       : loo_summary["MAE_mean"],
                "RMSE_mean"      : loo_summary["RMSE_mean"],
            })
        except Exception:
            pass

    ablation_df = pd.DataFrame(ablation_rows).sort_values(["ablation_type", "R2_mean"], ascending=[True, False])
    ablation_df.to_csv(OUTPUT_DIR / "ablation_study_complete.csv", index=False)

    log_sep("Step 11: Diagnostic Tables")
    winner_preds = preds_by_model.get(winner_name, preds_p)

    bracket_tbl = make_bracket_table(winner_preds)
    bracket_tbl.to_csv(OUTPUT_DIR / "table_bracket_error.csv", index=False)

    temporal_tbl = make_temporal_table(winner_preds)
    temporal_tbl.to_csv(OUTPUT_DIR / "table_temporal_performance.csv", index=False)

    best_cnt, worst_cnt = make_county_error_table(winner_preds)
    best_cnt.to_csv(OUTPUT_DIR  / "table_best_counties.csv",  index=False)
    worst_cnt.to_csv(OUTPUT_DIR / "table_worst_counties.csv", index=False)

    resid_tbl = make_residual_stats(winner_preds)
    resid_tbl.to_csv(OUTPUT_DIR / "table_residual_stats.csv", index=False)

    log_sep("Step 12: Full Dataset Predictions & Export")
    X_export = preprocess_transform(X, medians_f, lo_f, hi_f)
    full_preds = final_model.predict(X_export)

    export_df = df_target[meta_cols].copy()
    export_df["Predicted_LE"] = full_preds
    export_df["Residual"]     = export_df[target_col] - full_preds
    export_df.to_csv(OUTPUT_DIR / "full_dataset_predictions.csv", index=False)

    # =========================================================================
    # NEW STEP 12B: COVID COUNTERFACTUAL FORECAST (2020-2023)
    # =========================================================================
    log_sep("Step 12B: COVID Counterfactual Forecast (2020-2023)")
    
    # 1. Isolate the 2020-2023 data from the original unfiltered dataframe 'df'
    df_forecast = df[(df["year"] >= 2020) & (df["year"] <= 2023)].copy()
    
    if len(df_forecast) > 0:
        log(f"Extracted {len(df_forecast):,} rows for 2020-2023 counterfactual forecasting.")
        
        # 2. Extract the exact same feature columns used in training
        X_forecast_raw = df_forecast[feature_cols].copy()
        
        # 3. Apply the STRICT 2000-2019 preprocessing rules.
        # This handles missing post-2019 data (like Landsat) by filling it 
        # with the 2000-2019 historical median, holding landscape features constant.
        X_forecast = preprocess_transform(X_forecast_raw, medians_f, lo_f, hi_f)
        
        # 4. Generate the COVID-free counterfactual predictions using the trained model
        forecast_preds = final_model.predict(X_forecast)
        
        # 5. Package and Export
        export_forecast_df = df_forecast[["GEOID", "year", "STATEFP", "COUNTYFP", "NAME"]].copy()
        export_forecast_df["Predicted_LE_Counterfactual"] = forecast_preds
        
        export_forecast_path = OUTPUT_DIR / "forecast_2020_2023_counterfactual.csv"
        export_forecast_df.to_csv(export_forecast_path, index=False)
        
        log(f"Counterfactual baseline saved to: {export_forecast_path}")
    else:
        export_forecast_df = pd.DataFrame()
        log("No 2020-2023 data found in dataset. Skipping forecast.")

    log_sep("MODELING PHASE COMPLETE")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 13: THE MASTER EXPORT (Model + All Results)
    # ─────────────────────────────────────────────────────────────────────────
    log_sep("Step 13: Exporting Master Results Dictionary")
    
    master_results = {
        # --- 1. THE MODELS ---
        "models": {
            "full"       : final_model,         
            "pruned"     : final_model_pruned   
        },
        
        # --- 2. THE DATA BLUEPRINT ---
        "preprocessing": {
            "rename_map" : rename_map,          
            "medians"    : medians_f,           
            "lower_clip" : lo_f,                
            "upper_clip" : hi_f                 
        },
        "features": {
            "all_initial": feature_cols,
            "kept"       : kept,
            "dropped"    : dropped
        },
        
        # --- 3. INTERPRETABILITY ---
        "shap": {
            "values"     : shap_vals,
            "sample_X"   : X_shap_sample,
            "importance" : shap_imp_df
        },
        
        # --- 4. PREDICTIONS & FORECASTS ---
        "predictions": {
            "cv_folds"    : preds_by_model,     
            "full_dataset": export_df,
            "forecast_2020_2023": export_forecast_df
        },
        
        # --- 5. PERFORMANCE & EXPERIMENTS ---
        "performance": {
            "tournament"  : tournament_df,
            "cv_summaries": all_model_summaries,
            "ablation"    : ablation_df
        },
        
        # --- 6. DIAGNOSTIC TABLES ---
        "tables": {
            "missing_data"  : cols_with_missing,
            "bracket"       : bracket_tbl,
            "temporal"      : temporal_tbl,
            "residual"      : resid_tbl,
            "best_counties" : best_cnt,
            "worst_counties": worst_cnt
        },
        
        # --- 7. METADATA ---
        "metadata": {
            "timestamp"   : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_counties"  : len(df_target["GEOID"].unique()),
            "n_rows"      : len(df_target)
        }
    }

    master_path = OUTPUT_DIR / "master_pipeline_results.pkl"
    with open(master_path, "wb") as f:
        pickle.dump(master_results, f)
        
    log(f"Master results (Model + SHAP + Tables + Forecast) saved to: {master_path}")

    log_sep("PIPELINE ENTIRELY COMPLETE")


if __name__ == "__main__":
    main()
