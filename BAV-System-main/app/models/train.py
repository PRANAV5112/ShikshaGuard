"""
app/models/train.py
────────────────────
Trains all three models on the real UDISE+ dataset:
  1. Random Forest   → validation_label classifier (Accept/Flag/Reject)
  2. XGBoost         → enrollment forecaster (regression)
  3. Isolation Forest→ anomaly detector

Run:
    python app/models/train.py

All artifacts saved to app/models/artifacts/
"""

import sys
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    mean_absolute_error, r2_score,
    mean_squared_error, mean_absolute_percentage_error,
    precision_score, recall_score, f1_score,
)
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    FINAL_DATASET, ARTIFACTS_DIR,
    MODEL_VALIDATOR, MODEL_FORECASTER, MODEL_ANOMALY,
    MODEL_FEATURES, MODEL_LABEL_ENC,
    ANOMALY_CONTAMINATION, MIN_TRAINING_SAMPLES,
)
from app.utils.feature_builder import build_feature_matrix, FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    if not FINAL_DATASET.exists():
        raise FileNotFoundError(
            f"Dataset not found: {FINAL_DATASET}\n"
            f"Run: python app/data/pipeline.py first"
        )
    
    # Try reading with multiple encodings and separator options
    df = None
    errors = []
    for encoding in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
        try:
            # try modern pandas arguments
            df = pd.read_csv(FINAL_DATASET, encoding=encoding, sep=None, engine="python", on_bad_lines="skip")
            log.info(f"Successfully read CSV using encoding: {encoding}")
            break
        except TypeError:
            try:
                # fallback for older pandas
                df = pd.read_csv(FINAL_DATASET, encoding=encoding, sep=None, engine="python", error_bad_lines=False)
                log.info(f"Successfully read CSV using encoding (fallback): {encoding}")
                break
            except Exception as e:
                errors.append(f"{encoding}: {str(e)}")
        except Exception as e:
            errors.append(f"{encoding}: {str(e)}")
            
    if df is None:
        raise ValueError(
            f"Could not parse dataset with any standard encoding. Errors: {'; '.join(errors)}"
        )
        
    log.info(f"Loaded raw dataset: {len(df)} rows × {df.shape[1]} columns")

    # Analyze raw dataset before preprocessing
    nan_counts = df.isna().sum().sum()
    log.info(f"Raw Dataset Analysis: Total NaN/null values found: {nan_counts}")
    
    if "pseudocode" in df.columns:
        dups = df.duplicated(subset=["pseudocode"]).sum()
        if dups > 0:
            log.info(f"Raw Dataset Analysis: Found {dups} duplicate rows based on pseudocode.")
    
    # Sanitize and enrich using centralized helper
    from app.utils.feature_builder import ensure_known_columns
    df = ensure_known_columns(df)

    log.info(f"Dataset loaded and preprocessed. Clean dataset shape: {df.shape}")

    if len(df) < MIN_TRAINING_SAMPLES:
        err_msg = f"Only {len(df)} valid rows after cleaning — need ≥{MIN_TRAINING_SAMPLES} to train."
        log.error(err_msg)
        raise ValueError(err_msg)
    return df


def get_clean_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Helper to build and sanitize feature matrix for all models."""
    log.info("Building feature matrix from dataset...")
    X = build_feature_matrix(df)
    log.info(f"Feature matrix built with shape: {X.shape}")
    
    # Clean inf/nan in feature matrix
    inf_mask = np.isinf(X)
    nan_mask = X.isna()
    inf_count = inf_mask.sum().sum()
    nan_count = nan_mask.sum().sum()
    
    if inf_count > 0 or nan_count > 0:
        log.info(f"Feature Matrix Sanitization: Found {inf_count} infinite values and {nan_count} NaNs. Filling with median / default 0.0 values.")
    
    X = X.replace([np.inf, -np.inf], np.nan)
    # Fill NaN with median (and fallback to 0)
    X = X.fillna(X.median())
    X = X.fillna(0.0)
    
    final_nans = X.isna().sum().sum()
    if final_nans > 0:
        log.warning(f"Warning: {final_nans} NaN values still present in feature matrix after fillna.")
    else:
        log.info("Feature matrix successfully sanitized. No NaN or Inf values remain.")
        
    return X


# ─────────────────────────────────────────────────────────────
# MODEL 1 — RANDOM FOREST CLASSIFIER
# ─────────────────────────────────────────────────────────────

def train_validator(df: pd.DataFrame) -> dict:
    log.info("=" * 50)
    log.info("MODEL 1 — Random Forest Validator")
    log.info("=" * 50)

    try:
        X = get_clean_feature_matrix(df)
        y_raw = df["validation_label"].values

        # Encode labels
        le = LabelEncoder()
        # Force alignment of classes to Accept, Flag, Reject
        le.fit(["Accept", "Flag", "Reject"])
        y = le.transform(y_raw)
        log.info(f"Classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        log.info(f"Class distribution: {dict(zip(*np.unique(y_raw, return_counts=True)))}")

        # Check class sizes to prevent split/CV crashes
        unique, counts = np.unique(y, return_counts=True)
        min_class_count = counts.min() if len(counts) > 0 else 0
        num_unique_classes = len(unique)

        if num_unique_classes >= 2 and min_class_count >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        else:
            log.warning("Only 1 unique class or class counts too small. Disabling stratification in train_test_split.")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            min_samples_split=10,
            class_weight="balanced" if num_unique_classes >= 2 else None,   # handles imbalanced Accept/Flag/Reject
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)

        # Evaluate
        y_pred = clf.predict(X_test)
        acc = (y_pred == y_test).mean()

        # Classification report target names may be restricted to what actually exists in y_test
        present_classes = le.inverse_transform(np.unique(np.concatenate([y_test, y_pred])))

        log.info(f"\nTest Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        log.info("\nClassification Report:")
        try:
            log.info("\n" + classification_report(
                y_test, y_pred, target_names=present_classes, labels=le.transform(present_classes)
            ))
        except Exception as e:
            log.warning(f"Could not generate classification report: {e}")

        # Cross-validation for robustness - dynamic folds to prevent crashes
        cv_mean = 0.0
        cv_std = 0.0
        n_splits = min(5, min_class_count) if num_unique_classes >= 2 else 0
        if n_splits >= 2:
            try:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                log.info(f"{n_splits}-Fold CV Accuracy: {cv_mean:.4f} ± {cv_std:.4f}")
            except Exception as e:
                log.warning(f"Cross-validation failed: {e}")
        else:
            log.warning("Class counts too small or single class. Skipping stratified cross-validation.")

        # Feature importance
        importances = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS)
        top10 = importances.nlargest(10)
        log.info(f"\nTop 10 features:\n{top10.round(4).to_string()}")

        # Save
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, MODEL_VALIDATOR)
        joblib.dump(le,  MODEL_LABEL_ENC)
        joblib.dump(list(FEATURE_COLUMNS), MODEL_FEATURES)
        log.info(f"Saved feature list: {len(FEATURE_COLUMNS)} features → {MODEL_FEATURES}")
        log.info(f"Saved: {MODEL_VALIDATOR}")

        return {
            "model": "RandomForestClassifier",
            "test_accuracy": round(float(acc), 4),
            "cv_accuracy_mean": round(float(cv_mean), 4),
            "cv_accuracy_std": round(float(cv_std), 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "classes": le.classes_.tolist(),
        }
    except Exception as e:
        import traceback
        log.error(f"TRAINING ERROR in train_validator (Random Forest Classifier): {str(e)}\n{traceback.format_exc()}")
        raise e


# ─────────────────────────────────────────────────────────────
# MODEL 2 — XGBOOST FORECASTER
# ─────────────────────────────────────────────────────────────

def train_forecaster(df: pd.DataFrame) -> dict:
    log.info("=" * 50)
    log.info("MODEL 2 — XGBoost Enrollment Forecaster")
    log.info("=" * 50)

    try:
        X = get_clean_feature_matrix(df)

        # Target: total_students (we predict enrollment given school features)
        # In production, you'd use multi-year data for true forecasting.
        # With single-year data we train a school-profile → enrollment estimator,
        # then at inference time use it to project "if X classrooms added → Y students".
        y = df["total_students"].values.astype(float)

        # Remove total_students from features to avoid target leakage
        feature_cols_no_target = [c for c in FEATURE_COLUMNS if c != "total_students"]
        X_notarget = X[feature_cols_no_target]

        X_train, X_test, y_train, y_test = train_test_split(
            X_notarget, y, test_size=0.2, random_state=42
        )

        model = XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mape = mean_absolute_percentage_error(y_test, y_pred)
        r2  = r2_score(y_test, y_pred)

        log.info(f"MAE:  {mae:.2f} students")
        log.info(f"RMSE: {rmse:.2f} students")
        log.info(f"MAPE: {mape:.4f} ({mape*100:.2f}%)")
        log.info(f"R²:   {r2:.4f}")

        joblib.dump(model, MODEL_FORECASTER)
        joblib.dump(feature_cols_no_target,
                    ARTIFACTS_DIR / "forecaster_features.joblib")
        log.info(f"Saved: {MODEL_FORECASTER}")

        return {
            "model": "XGBRegressor",
            "mae_students": round(float(mae), 2),
            "rmse_students": round(float(rmse), 2),
            "mape": round(float(mape), 4),
            "r2_score": round(float(r2), 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
        }
    except Exception as e:
        import traceback
        log.error(f"TRAINING ERROR in train_forecaster (XGBoost Forecaster): {str(e)}\n{traceback.format_exc()}")
        raise e


# ─────────────────────────────────────────────────────────────
# MODEL 3 — ISOLATION FOREST ANOMALY DETECTOR
# ─────────────────────────────────────────────────────────────

def train_anomaly_detector(df: pd.DataFrame) -> dict:
    log.info("=" * 50)
    log.info("MODEL 3 — Isolation Forest Anomaly Detector")
    log.info("=" * 50)

    try:
        X = get_clean_feature_matrix(df)

        iso = IsolationForest(
            n_estimators=200,
            contamination=ANOMALY_CONTAMINATION,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
        iso.fit(X)

        scores = iso.decision_function(X)
        preds  = iso.predict(X)
        anomaly_count = (preds == -1).sum()

        log.info(f"Anomalies detected in training data: {anomaly_count} "
                 f"({anomaly_count/len(df)*100:.1f}%)")
        log.info(f"Anomaly score range: [{scores.min():.4f}, {scores.max():.4f}]")

        # Evaluate anomaly detection precision/recall using rule-based validation labels as ground truth proxy
        y_pred_anomaly = (preds == -1).astype(int)

        # 1. Ground truth = Reject
        y_true_reject = (df["validation_label"] == "Reject").astype(int)
        precision_rej = precision_score(y_true_reject, y_pred_anomaly, zero_division=0)
        recall_rej = recall_score(y_true_reject, y_pred_anomaly, zero_division=0)
        f1_rej = f1_score(y_true_reject, y_pred_anomaly, zero_division=0)

        # 2. Ground truth = Reject or Flag (non-Accept)
        y_true_non_accept = (df["validation_label"] != "Accept").astype(int)
        precision_non_acc = precision_score(y_true_non_accept, y_pred_anomaly, zero_division=0)
        recall_non_acc = recall_score(y_true_non_accept, y_pred_anomaly, zero_division=0)
        f1_non_acc = f1_score(y_true_non_accept, y_pred_anomaly, zero_division=0)

        log.info("\nAnomaly Detection Performance vs Rule-Based Labels:")
        log.info(f"  1. Ground Truth = 'Reject' (Critical Violations):")
        log.info(f"     Precision: {precision_rej:.4f}")
        log.info(f"     Recall:    {recall_rej:.4f}")
        log.info(f"     F1-Score:  {f1_rej:.4f}")
        log.info(f"  2. Ground Truth = 'Reject' or 'Flag' (Any Violation):")
        log.info(f"     Precision: {precision_non_acc:.4f}")
        log.info(f"     Recall:    {recall_non_acc:.4f}")
        log.info(f"     F1-Score:  {f1_non_acc:.4f}")

        joblib.dump(iso, MODEL_ANOMALY)
        log.info(f"Saved: {MODEL_ANOMALY}")

        return {
            "model": "IsolationForest",
            "contamination": ANOMALY_CONTAMINATION,
            "training_anomalies_detected": int(anomaly_count),
            "training_anomaly_pct": round(anomaly_count / len(df) * 100, 2),
            "precision_reject": round(float(precision_rej), 4),
            "recall_reject": round(float(recall_rej), 4),
            "f1_reject": round(float(f1_rej), 4),
            "precision_non_accept": round(float(precision_non_acc), 4),
            "recall_non_accept": round(float(recall_non_acc), 4),
            "f1_non_accept": round(float(f1_non_acc), 4),
        }
    except Exception as e:
        import traceback
        log.error(f"TRAINING ERROR in train_anomaly_detector (Isolation Forest Anomaly Detector): {str(e)}\n{traceback.format_exc()}")
        raise e


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def _version_artifacts(results: dict = None):
    """
    Save timestamped copy of current artifacts.
    Keeps last 3 versions. Enables rollback.
    Directory: app/models/artifacts/versions/YYYYMMDD_HHMMSS/
    """
    import shutil
    import json
    from datetime import datetime
    versions_dir = ARTIFACTS_DIR / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    version_path = versions_dir / ts
    version_path.mkdir()

    for artifact in ARTIFACTS_DIR.glob("*.joblib"):
        shutil.copy2(artifact, version_path / artifact.name)

    if results:
        metadata = {
            "timestamp": ts,
            "metrics": results
        }
        with open(version_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

    log.info(f"Artifacts versioned → {version_path}")

    # Keep only last 3 versions
    all_versions = sorted(versions_dir.iterdir(), key=lambda p: p.stat().st_mtime)
    for old in all_versions[:-3]:
        shutil.rmtree(old)
        log.info(f"Pruned old version: {old.name}")


def list_versions() -> list:
    """Return available model versions for rollback."""
    versions_dir = ARTIFACTS_DIR / "versions"
    if not versions_dir.exists():
        return []
    return sorted(
        [{"version": p.name, "artifacts": [f.name for f in p.glob("*.joblib")]}
         for p in versions_dir.iterdir() if p.is_dir()],
        key=lambda x: x["version"], reverse=True
    )


def rollback_to(version_ts: str) -> bool:
    """
    Rollback all artifacts to a previous version.
    version_ts: timestamp string like "20240415_143022"
    Returns True on success.
    """
    import shutil
    version_path = ARTIFACTS_DIR / "versions" / version_ts
    if not version_path.exists():
        raise FileNotFoundError(f"Version {version_ts} not found")

    for artifact in version_path.glob("*.joblib"):
        shutil.copy2(artifact, ARTIFACTS_DIR / artifact.name)

    log.info(f"Rolled back artifacts to version: {version_ts}")
    return True


def train_all() -> dict:
    log.info("╔══════════════════════════════════════════════════╗")
    log.info("║      BAV SYSTEM — MODEL TRAINING                 ║")
    log.info("╚══════════════════════════════════════════════════╝")

    df = load_dataset()

    results = {}
    results["validator"]        = train_validator(df)
    results["forecaster"]       = train_forecaster(df)
    results["anomaly_detector"] = train_anomaly_detector(df)

    # ── Version the artifacts: save timestamped copy, keep last 3
    _version_artifacts(results)

    log.info("╔══════════════════════════════════════════════════╗")
    log.info("║      TRAINING COMPLETE — SUMMARY                 ║")
    log.info("╚══════════════════════════════════════════════════╝")
    log.info(f"Validator   accuracy : {results['validator']['test_accuracy']*100:.2f}%")
    log.info(f"Validator   CV       : {results['validator']['cv_accuracy_mean']*100:.2f}% ± {results['validator']['cv_accuracy_std']*100:.2f}%")
    log.info(f"Forecaster  R²       : {results['forecaster']['r2_score']:.4f}")
    log.info(f"Forecaster  MAE      : {results['forecaster']['mae_students']:.1f} students")
    log.info(f"Forecaster  RMSE     : {results['forecaster']['rmse_students']:.1f} students")
    log.info(f"Forecaster  MAPE     : {results['forecaster']['mape']*100:.2f}%")
    log.info(f"Anomaly     flagged  : {results['anomaly_detector']['training_anomaly_pct']:.1f}%")
    log.info(f"Anomaly     P/R (Reject): {results['anomaly_detector']['precision_reject']:.4f} / {results['anomaly_detector']['recall_reject']:.4f}")
    log.info(f"Anomaly     P/R (Non-Acc): {results['anomaly_detector']['precision_non_accept']:.4f} / {results['anomaly_detector']['recall_non_accept']:.4f}")

    return results


if __name__ == "__main__":
    try:
        train_all()
    except Exception as e:
        import traceback
        err_msg = f"FATAL ERROR during training execution: {str(e)}\n{traceback.format_exc()}"
        log.error(err_msg)
        try:
            # Save detail error trace in artifacts folder
            log_file = ARTIFACTS_DIR / "training_error.log"
            log_file.write_text(err_msg, encoding="utf-8")
        except Exception as write_err:
            log.error(f"Could not write training error log: {write_err}")
        sys.exit(1)