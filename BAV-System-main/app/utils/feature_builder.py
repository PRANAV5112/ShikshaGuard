"""
app/utils/feature_builder.py
─────────────────────────────
Builds the exact feature vector used by all ML models.
Called during training (on dataset rows) AND at prediction time
(on a single proposal dict). Same function = no train/serve skew.
"""

import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path

log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import PTR_THRESHOLDS, GRANT_NORMS, PRIMARY_COLS, UPPER_PRIMARY_COLS, SECONDARY_COLS


# ── These are the EXACT features the models are trained on.
# ── Order matters. Never change order after training.
FEATURE_COLUMNS = [
    "total_students",
    "total_boys",
    "total_girls",
    "students_primary",
    "students_upper_primary",
    "students_secondary",
    "total_tch",
    "regular",
    "contract",
    "ptr",
    "ptr_threshold",
    "students_per_classroom",
    "classrooms_total",
    "classrooms_pucca",
    "classrooms_good",
    "has_girls_toilet",
    "has_boys_toilet",
    "has_ramp",
    "has_library",
    "has_playground",
    "has_electricity",
    "has_internet",
    "has_handwash",
    "has_boundary_wall",
    "has_comp_lab",
    "infrastructure_gap",
    "eligible_grant_norm",
    "funding_ratio",
    "qualified_teacher_ratio",
    "contract_ratio",
    "risk_score",
]

KNOWN_COLUMNS = {
    "pseudocode", "school_level", "total_students", "total_boys", "total_girls",
    "students_primary", "students_upper_primary", "students_secondary",
    "total_tch", "regular", "contract", "classrooms_total", "classrooms_pucca",
    "classrooms_good", "has_girls_toilet", "has_boys_toilet", "has_ramp",
    "has_library", "has_playground", "has_electricity", "has_internet",
    "has_handwash", "has_boundary_wall", "has_comp_lab", "ptr",
    "infrastructure_gap", "risk_score", "risk_level", "validation_label",
    "urgency_score", "ptr_violation_severity", "students_per_classroom",
    "eligible_grant_norm", "funding_ratio", "qualified_teacher_ratio",
    "contract_ratio", "growth_rate",
}



def get_grant_norm(total_students: float) -> float:
    """Lookup Samagra Shiksha composite school grant based on enrollment."""
    for threshold, amount in GRANT_NORMS:
        if total_students <= threshold:
            return float(amount)
    return float(GRANT_NORMS[-1][1])


def build_features_from_row(row: dict) -> dict:
    """
    Input:  a dict with raw school fields (from DB, proposal, or CSV row)
    Output: a dict with all engineered features in FEATURE_COLUMNS order

    Safe to call with partial data — missing fields default to 0.
    """
    def safe_float(val):
        if val is None or pd.isna(val):
            return 0.0
        try:
            f = float(val)
            if np.isnan(f) or np.isinf(f):
                return 0.0
            return f
        except (ValueError, TypeError):
            return 0.0

    r = {k: safe_float(v) for k, v in row.items()}

    total_students  = r.get("total_students", 0.0)
    total_tch       = max(r.get("total_tch", 1.0), 1.0)
    classrooms      = max(r.get("classrooms_total", 1.0), 1.0)
    
    school_level    = row.get("school_level", "primary")
    if not isinstance(school_level, str):
        school_level = "primary"
    school_level = school_level.strip().lower()
    if school_level not in PTR_THRESHOLDS:
        if "upper" in school_level:
            school_level = "upper_primary"
        elif "second" in school_level:
            school_level = "secondary"
        elif "comp" in school_level:
            school_level = "composite"
        else:
            school_level = "primary"

    # ── PTR
    ptr = total_students / total_tch
    ptr_threshold = PTR_THRESHOLDS.get(school_level, 35)
    ptr_violation_severity = (ptr - ptr_threshold) / ptr_threshold

    # ── Overcrowding
    students_per_classroom = total_students / classrooms

    # ── Students by level
    students_primary = r.get("students_primary") or sum(r.get(c, 0.0) for c in PRIMARY_COLS)
    students_upper_primary = r.get("students_upper_primary") or sum(r.get(c, 0.0) for c in UPPER_PRIMARY_COLS)
    students_secondary = r.get("students_secondary") or sum(r.get(c, 0.0) for c in SECONDARY_COLS)

    # ── Infrastructure gap (mandatory items missing)
    mandatory = [
        "has_girls_toilet", "has_boys_toilet", "has_ramp",
        "has_library", "has_electricity", "has_boundary_wall",
    ]
    infrastructure_gap = sum(1 for m in mandatory if r.get(m, 0.0) == 0.0)

    # ── Grant norm
    eligible_grant_norm = get_grant_norm(total_students)

    # ── Funding ratio (proposal ask vs eligible norm)
    funding_requested = r.get("funding_requested", eligible_grant_norm)
    funding_ratio = funding_requested / eligible_grant_norm if eligible_grant_norm > 0 else 1.0

    # ── Teacher ratios
    post_grad = r.get("post_graduate_and_above", 0.0)
    graduate  = r.get("graduate", 0.0)
    qualified_teacher_ratio = min((post_grad + graduate) / total_tch, 1.0)

    contract = r.get("contract", 0.0)
    contract_ratio = min(contract / total_tch, 1.0)

    risk_score = r.get("risk_score", 0.0)

    features = {
        "total_students":          total_students,
        "total_boys":              r.get("total_boys", 0.0),
        "total_girls":             r.get("total_girls", 0.0),
        "students_primary":        students_primary,
        "students_upper_primary":  students_upper_primary,
        "students_secondary":      students_secondary,
        "total_tch":               total_tch,
        "regular":                 r.get("regular", 0.0),
        "contract":                contract,
        "ptr":                     round(ptr, 4),
        "ptr_threshold":           float(ptr_threshold),
        "ptr_violation_severity":  round(ptr_violation_severity, 4),
        "students_per_classroom":  round(students_per_classroom, 4),
        "classrooms_total":        float(classrooms),
        "classrooms_pucca":        r.get("classrooms_pucca", 0.0),
        "classrooms_good":         r.get("classrooms_good", 0.0),
        "has_girls_toilet":        r.get("has_girls_toilet", 0.0),
        "has_boys_toilet":         r.get("has_boys_toilet", 0.0),
        "has_ramp":                r.get("has_ramp", 0.0),
        "has_library":             r.get("has_library", 0.0),
        "has_playground":          r.get("has_playground", 0.0),
        "has_electricity":         r.get("has_electricity", 0.0),
        "has_internet":            r.get("has_internet", 0.0),
        "has_handwash":            r.get("has_handwash", 0.0),
        "has_boundary_wall":       r.get("has_boundary_wall", 0.0),
        "has_comp_lab":            r.get("has_comp_lab", 0.0),
        "infrastructure_gap":      float(infrastructure_gap),
        "eligible_grant_norm":     eligible_grant_norm,
        "funding_ratio":           round(funding_ratio, 4),
        "qualified_teacher_ratio": round(qualified_teacher_ratio, 4),
        "contract_ratio":          round(contract_ratio, 4),
        "risk_score":              risk_score,
    }
    return features


def build_feature_vector(row: dict) -> np.ndarray:
    """Returns a 1×N numpy array in FEATURE_COLUMNS order. For model inference."""
    features = build_features_from_row(row)
    import pandas as pd
    # Use DataFrame with column names to match training format → no sklearn warnings
    df = pd.DataFrame([[features.get(col, 0.0) for col in FEATURE_COLUMNS]],
                       columns=FEATURE_COLUMNS)
    return df.values


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a DataFrame with exactly FEATURE_COLUMNS, in order. For training."""
    result = []
    for _, row in df.iterrows():
        result.append(build_features_from_row(row.to_dict()))
    return pd.DataFrame(result, columns=FEATURE_COLUMNS)


def apply_rules_for_label(row) -> str:
    """Helper to apply rules and return Accept, Flag, or Reject label."""
    ptr = row.get("ptr", 0.0)
    threshold = row.get("ptr_threshold", 35.0)
    reject_limit = threshold * 1.5
    
    reject_triggered = False
    violations_count = 0
    
    if ptr > reject_limit:
        reject_triggered = True
    if row.get("total_students", 0.0) <= 0.0:
        reject_triggered = True
    if row.get("infrastructure_gap", 0.0) >= 5:
        reject_triggered = True
        
    if ptr > threshold:
        violations_count += 1
    if row.get("students_per_classroom", 0.0) > 45:
        violations_count += 1
    if row.get("infrastructure_gap", 0.0) >= 3:
        violations_count += 1
    if row.get("has_girls_toilet", 1.0) == 0.0:
        violations_count += 1
    if row.get("has_ramp", 1.0) == 0.0:
        violations_count += 1
    if row.get("contract_ratio", 0.0) > 0.6:
        violations_count += 1
        
    if reject_triggered:
        return "Reject"
    elif violations_count > 0:
        return "Flag"
    else:
        return "Accept"


def ensure_known_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the DataFrame contains all KNOWN_COLUMNS with sensible defaults.
    Also handles missing required columns, mapping unseen school levels/labels,
    and computing derived fields (like ptr, risk_score, validation_label) if they are missing.
    """
    log.info("Starting dataset preprocessing...")
    df = df.copy()
    
    # 1. Standardize column names to lowercase and stripped
    df.columns = df.columns.str.strip().str.lower()
    log.info(f"Preprocessing Step 1: Standardized column names to lowercase. Total columns found: {len(df.columns)}")
    
    # 2. Handle missing pseudocode
    if "pseudocode" not in df.columns:
        df["pseudocode"] = [f"gen_pseudo_{i+1:04d}" for i in range(len(df))]
        log.info("Preprocessing Step 2: 'pseudocode' column missing. Generated default pseudocodes.")
    else:
        df["pseudocode"] = df["pseudocode"].fillna("").astype(str).str.strip()
        empty_mask = (df["pseudocode"] == "") | (df["pseudocode"].str.lower() == "nan")
        if empty_mask.any():
            generated = [f"gen_pseudo_{i+1:04d}" for i in range(empty_mask.sum())]
            df.loc[empty_mask, "pseudocode"] = generated
            log.info(f"Preprocessing Step 2: Found {empty_mask.sum()} empty pseudocodes. Generated unique placeholders.")
        else:
            log.info("Preprocessing Step 2: 'pseudocode' column verified. No empty pseudocodes.")
            
    # 3. Handle school_level normalization and unseen categories
    if "school_level" not in df.columns:
        df["school_level"] = "primary"
        log.info("Preprocessing Step 3: 'school_level' column missing. Initialized to 'primary'.")
    else:
        df["school_level"] = df["school_level"].fillna("primary").astype(str).str.strip().str.lower()
        level_mapping = {
            "primary": "primary", "upper_primary": "upper_primary",
            "upper primary": "upper_primary", "secondary": "secondary",
            "composite": "composite", "comp": "composite"
        }
        def map_level(val):
            val = str(val).lower().strip()
            if val in level_mapping:
                return level_mapping[val]
            if "upper" in val or "mid" in val:
                return "upper_primary"
            if "second" in val or "high" in val or "senior" in val:
                return "secondary"
            if "comp" in val or "mix" in val:
                return "composite"
            return "primary"
        df["school_level"] = df["school_level"].apply(map_level)
        levels_dist = df["school_level"].value_counts().to_dict()
        log.info(f"Preprocessing Step 3: Normalized school levels. Distribution: {levels_dist}")

    # 4. Handle numeric columns - default to 0.0 first
    numeric_defaults = {
        "total_students": 0.0, "total_boys": 0.0, "total_girls": 0.0,
        "students_primary": 0.0, "students_upper_primary": 0.0, "students_secondary": 0.0,
        "total_tch": 1.0, "regular": 0.0, "contract": 0.0,
        "classrooms_total": 1.0, "classrooms_pucca": 0.0, "classrooms_good": 0.0,
        "has_girls_toilet": 0.0, "has_boys_toilet": 0.0, "has_ramp": 0.0,
        "has_library": 0.0, "has_playground": 0.0, "has_electricity": 0.0,
        "has_internet": 0.0, "has_handwash": 0.0, "has_boundary_wall": 0.0,
        "has_comp_lab": 0.0, "ptr": 0.0, "ptr_threshold": 35.0,
        "ptr_violation_severity": 0.0, "students_per_classroom": 0.0,
        "eligible_grant_norm": 10000.0, "funding_ratio": 1.0,
        "qualified_teacher_ratio": 1.0, "contract_ratio": 0.0, "growth_rate": 0.0,
        "risk_score": 0.0
    }
    
    nan_replacements = 0
    for col, default in numeric_defaults.items():
        if col not in df.columns:
            df[col] = default
        else:
            original_nans = df[col].isna().sum() + np.isinf(df[col]).sum()
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default)
            df[col] = df[col].replace([np.inf, -np.inf], default)
            nan_replacements += original_nans
            if col not in ["risk_score", "urgency_score", "funding_ratio", "ptr_violation_severity", "growth_rate"]:
                df[col] = df[col].clip(lower=0.0)
            if col.startswith("has_"):
                df[col] = df[col].clip(0.0, 1.0)
                
    df["total_tch"] = df["total_tch"].clip(lower=1.0)
    df["classrooms_total"] = df["classrooms_total"].clip(lower=1.0)
    log.info(f"Preprocessing Step 4: Sanitized numeric columns. Filled {nan_replacements} NaN/Inf values with defaults.")
    
    # 5. Derive / fill dependent numerical columns if they were initialized to defaults
    df["ptr"] = (df["total_students"] / df["total_tch"]).round(2)
    ptr_threshold_map = {"primary": 30, "upper_primary": 35, "secondary": 35, "composite": 35}
    df["ptr_threshold"] = df["school_level"].map(ptr_threshold_map).fillna(35).astype(float)
    df["ptr_violation_severity"] = ((df["ptr"] - df["ptr_threshold"]) / df["ptr_threshold"]).round(4)
    df["students_per_classroom"] = (df["total_students"] / df["classrooms_total"]).round(2)
    mandatory_infra = ["has_girls_toilet", "has_boys_toilet", "has_ramp", "has_library", "has_electricity", "has_boundary_wall"]
    df["infrastructure_gap"] = len(mandatory_infra) - df[mandatory_infra].sum(axis=1)
    
    def get_norm(students):
        for threshold, amount in GRANT_NORMS:
            if students <= threshold:
                return float(amount)
        return float(GRANT_NORMS[-1][1])
    df["eligible_grant_norm"] = df["total_students"].apply(get_norm)

    df["contract_ratio"] = (df["contract"] / df["total_tch"]).round(4).clip(0, 1)
    if "post_graduate_and_above" in df.columns and "graduate" in df.columns:
        df["qualified_teacher_ratio"] = (
            (df["post_graduate_and_above"].fillna(0) + df["graduate"].fillna(0)) / df["total_tch"]
        ).round(4).clip(0, 1)
    else:
        df["qualified_teacher_ratio"] = 1.0 - df["contract_ratio"]
    log.info("Preprocessing Step 5: Computed derived fields (PTR, overcrowding metrics, infrastructure gaps, grant norms).")

    # 6. Compute risk scores if missing or defaulted to 0
    if (df["risk_score"] == 0.0).all() or "risk_score" not in df.columns:
        ptr_score = (df["ptr_violation_severity"].clip(lower=0) * 25).clip(0, 25)
        infra_score = (df["infrastructure_gap"] / 6 * 20).clip(0, 20)
        funding_score = pd.Series([0.0] * len(df))
        overcrowd = ((df["students_per_classroom"] - 40) / 40 * 15).clip(0, 15)
        contract_score = (df["contract_ratio"] * 15).clip(0, 15)
        df["risk_score"] = (ptr_score + infra_score + funding_score + overcrowd + contract_score).round(2).clip(0, 100)
        log.info("Preprocessing Step 6: Generated risk scores based on features.")
    else:
        log.info("Preprocessing Step 6: Preserved existing risk scores.")

    # 7. Compute risk_level
    df["risk_level"] = pd.cut(
        df["risk_score"],
        bins=[0, 30, 70, 100],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    ).astype(str)
    risk_dist = df["risk_level"].value_counts().to_dict()
    log.info(f"Preprocessing Step 7: Classified risk levels. Distribution: {risk_dist}")

    # 8. Handle validation_label cleaning & rules validation
    label_mapping = {
        "accept": "Accept", "flag": "Flag", "reject": "Reject",
        "approved": "Accept", "flagged": "Flag", "rejected": "Reject"
    }
    
    if "validation_label" not in df.columns:
        df["validation_label"] = "Accept"
        labels = []
        for _, row in df.iterrows():
            lbl = apply_rules_for_label(row)
            labels.append(lbl)
        df["validation_label"] = labels
        log.info("Preprocessing Step 8: 'validation_label' missing. Synthesized labels from rules validation.")
    else:
        df["validation_label"] = df["validation_label"].fillna("Accept").astype(str).str.strip().str.lower()
        mapped = df["validation_label"].map(label_mapping)
        for idx in df.index:
            if pd.isna(mapped[idx]):
                mapped[idx] = apply_rules_for_label(df.loc[idx])
        df["validation_label"] = mapped
        log.info("Preprocessing Step 8: Standardized and aligned validation labels.")
    
    labels_dist = df["validation_label"].value_counts().to_dict()
    log.info(f"Label distribution after preprocessing: {labels_dist}")

    # 9. Return with exactly the KNOWN_COLUMNS ordered
    for col in KNOWN_COLUMNS:
        if col not in df.columns:
            if col == "risk_level":
                df[col] = "Low"
            else:
                df[col] = 0.0
    
    ordered_cols = [c for c in KNOWN_COLUMNS] + [c for c in df.columns if c not in KNOWN_COLUMNS]
    log.info("Preprocessing complete.")
    return df[ordered_cols]