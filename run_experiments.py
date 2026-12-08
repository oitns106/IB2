"""
run_experiments.py
Leakage-free Repeated Stratified 5-Fold Cross-Validation pipeline for:
  - Experiment 1: Feature Engineering Ablation (13 raw vs. 40 engineered features)
  - Experiment 2: Oversampling Benchmark (No Oversampling, Cost-Sensitive, SMOTE,
                  Borderline-SMOTE, ADASYN, SMOTE-NC, SMOTE-ENN, LS-GPR [No UAF],
                  and LS-GPR-UAF) across 4 classifier families + Wilcoxon signed-rank tests.

Recommended Python packages:
    pip install numpy pandas scipy scikit-learn imbalanced-learn lightgbm xgboost catboost

Usage:
    # Quick smoke test (5 folds x 1 repeat, fast subset)
    python run_experiments.py --quick_test

    # Full paper benchmark (5 folds x 10 repeats = 50 splits)
    python run_experiments.py --exp all --n_splits 5 --n_repeats 10
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler, label_binarize
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from imblearn.combine import SMOTEENN
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE, SMOTENC

from ls_gpr_uaf import LSGPRUAFSampler, build_col31_engineered_features

warnings.filterwarnings("ignore")

TARGET_COL = "Colonoscopy"
CLASS_LABELS = [0, 1, 2, 3, 4, 5, 6]
HIGH_RISK_CLASS = 4


# ---------------------------------------------------------------------------
# 1. Evaluation Metrics (Imbalance-Aware + Clinical Safety + Calibration)
# ---------------------------------------------------------------------------
def multiclass_brier_score(y_true: np.ndarray, y_proba: np.ndarray, classes: List[int]) -> float:
    y_bin = label_binarize(y_true, classes=classes)
    return float(np.mean(np.sum((y_proba - y_bin) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(y_proba, axis=1)
    predictions = np.argmax(y_proba, axis=1)
    accuracies = (predictions == y_true).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if np.any(mask):
            ece += np.abs(accuracies[mask].mean() - confidences[mask].mean()) * mask.mean()
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, float]:
    y_bin = label_binarize(y_true, classes=CLASS_LABELS)
    macro_pr_auc = float(average_precision_score(y_bin, y_proba, average="macro"))
    c4_idx = CLASS_LABELS.index(HIGH_RISK_CLASS)
    c4_pr_auc = float(average_precision_score(y_bin[:, c4_idx], y_proba[:, c4_idx]))
    c4_recall = float(recall_score(y_true == HIGH_RISK_CLASS, y_pred == HIGH_RISK_CLASS, zero_division=0))

    return {
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Macro_PR_AUC": macro_pr_auc,
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Balanced_Acc": float(balanced_accuracy_score(y_true, y_pred)),
        "Class4_PR_AUC": c4_pr_auc,
        "Class4_Recall": c4_recall,
        "Class4_FNR": 1.0 - c4_recall,
        "Brier_Score": multiclass_brier_score(y_true, y_proba, CLASS_LABELS),
        "ECE": expected_calibration_error(y_true, y_proba),
    }


# ---------------------------------------------------------------------------
# 2. Classifier Matrix (4 Inductive Bias Families)
# ---------------------------------------------------------------------------
def build_classifiers(seed: int = 42, quick_test: bool = False) -> Dict[str, Any]:
    clfs: Dict[str, Any] = {}

    # Optional GBDT libraries (gracefully skipped if not installed)
    try:
        from lightgbm import LGBMClassifier
        clfs["LightGBM"] = LGBMClassifier(
            n_estimators=150 if quick_test else 300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        print("[Info] lightgbm not installed; skipping LightGBM.")

    try:
        from xgboost import XGBClassifier
        clfs["XGBoost"] = XGBClassifier(
            n_estimators=150 if quick_test else 300,
            learning_rate=0.05,
            max_depth=6,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    except ImportError:
        print("[Info] xgboost not installed; skipping XGBoost.")

    if not quick_test:
        try:
            from catboost import CatBoostClassifier
            clfs["CatBoost"] = CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                random_seed=seed,
                verbose=0,
            )
        except ImportError:
            print("[Info] catboost not installed; skipping CatBoost.")

    # Bagging ensembles
    clfs["RandomForest"] = RandomForestClassifier(
        n_estimators=150 if quick_test else 300,
        random_state=seed,
        n_jobs=-1,
    )
    if not quick_test:
        clfs["ExtraTrees"] = ExtraTreesClassifier(
            n_estimators=300,
            random_state=seed,
            n_jobs=-1,
        )

    # Kernel / distance-sensitive learner
    clfs["RBF_SVM"] = SVC(
        kernel="rbf",
        C=1.0,
        probability=True,
        random_state=seed,
    )

    # Tabular neural architecture
    clfs["Tabular_MLP"] = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=1e-3,
        max_iter=150 if quick_test else 300,
        early_stopping=True,
        random_state=seed,
    )

    return clfs


# ---------------------------------------------------------------------------
# 3. Leakage-Free Scaling & Fold Execution Helper
# ---------------------------------------------------------------------------
def split_binary_continuous_cols(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    bin_cols = [c for c in df.columns if df[c].nunique() <= 2]
    cont_cols = [c for c in df.columns if c not in bin_cols]
    return bin_cols, cont_cols


def scale_continuous_only(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    cont_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit RobustScaler strictly on continuous columns of X_train, leaving binary {0,1} intact."""
    scaler = RobustScaler()
    X_tr = X_train.copy()
    X_te = X_test.copy()
    X_tr[cont_cols] = scaler.fit_transform(X_train[cont_cols])
    X_te[cont_cols] = scaler.transform(X_test[cont_cols])
    return X_tr, X_te


def fit_and_eval_fold(
    clf: Any,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    use_cost_sensitive: bool = False,
) -> Dict[str, float]:
    model = clone(clf)
    if use_cost_sensitive:
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_tr)
        try:
            model.fit(X_tr, y_tr, sample_weight=sample_weights)
        except TypeError:
            # Fallback if estimator (e.g., MLPClassifier) does not accept sample_weight
            model.fit(X_tr, y_tr)
    else:
        model.fit(X_tr, y_tr)

    if len(X_tr) != len(y_tr):
        raise ValueError(f"X_tr length ({len(X_tr)}) != y_tr length ({len(y_tr)})")

    y_pred = model.predict(X_te)
    raw_proba = model.predict_proba(X_te)
    # Align probability columns to canonical CLASS_LABELS in case a cleaner (e.g. SMOTE-ENN) drops a class
    if hasattr(model, "classes_") and list(model.classes_) != CLASS_LABELS:
        y_proba = np.zeros((len(X_te), len(CLASS_LABELS)), dtype=float)
        for src_i, cls_label in enumerate(model.classes_):
            if cls_label in CLASS_LABELS:
                y_proba[:, CLASS_LABELS.index(cls_label)] = raw_proba[:, src_i]
    else:
        y_proba = raw_proba
    return evaluate_predictions(y_te, y_pred, y_proba)


# ---------------------------------------------------------------------------
# 4. Experiment 1: Feature Engineering Ablation (13 raw vs. 40 engineered)
# ---------------------------------------------------------------------------
def run_experiment_1(
    X_raw: pd.DataFrame,
    X_eng: pd.DataFrame,
    y: np.ndarray,
    rskf: RepeatedStratifiedKFold,
    classifiers: Dict[str, Any],
    out_dir: str,
) -> pd.DataFrame:
    print("\n=== Running Experiment 1: Feature Engineering Ablation (13 Raw vs. 40 Engineered) ===")
    records: List[Dict[str, Any]] = []

    feature_sets = {"Raw_13": X_raw, "Engineered_40": X_eng}
    for fs_name, X_df in feature_sets.items():
        _, cont_cols = split_binary_continuous_cols(X_df)
        for split_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_df, y)):
            X_tr, X_te = scale_continuous_only(X_df.iloc[tr_idx], X_df.iloc[te_idx], cont_cols)
            y_tr, y_te = y[tr_idx], y[te_idx]

            for clf_name, clf in classifiers.items():
                metrics = fit_and_eval_fold(clf, X_tr, y_tr, X_te, y_te, use_cost_sensitive=False)
                records.append({
                    "Experiment": "Exp1_Ablation",
                    "Feature_Set": fs_name,
                    "Classifier": clf_name,
                    "Split": split_idx,
                    **metrics,
                })

    df_res = pd.DataFrame(records)
    df_res.to_csv(os.path.join(out_dir, "exp1_ablation_raw_folds.csv"), index=False)

    summary = (
        df_res.groupby(["Feature_Set", "Classifier"])[
            ["Macro_F1", "Macro_PR_AUC", "MCC", "Balanced_Acc", "Class4_PR_AUC", "Class4_Recall"]
        ]
        .agg(["mean", "std", "median"])
    )
    summary.to_csv(os.path.join(out_dir, "exp1_ablation_summary.csv"))
    print("Experiment 1 complete. Saved to:", out_dir)
    return df_res


# ---------------------------------------------------------------------------
# 5. Experiment 2: Oversampling Benchmark + Paired Wilcoxon + Holm-Bonferroni
# ---------------------------------------------------------------------------
def get_samplers(bin_indices: List[int], seed: int = 42) -> Dict[str, Optional[Any]]:
    return {
        "No_Oversampling": None,
        "Cost_Sensitive": "COST_SENSITIVE",
        "SMOTE": SMOTE(k_neighbors=3, random_state=seed),
        "Borderline_SMOTE": BorderlineSMOTE(k_neighbors=3, random_state=seed),
        "ADASYN": ADASYN(n_neighbors=3, random_state=seed),
        "SMOTE_NC": SMOTENC(categorical_features=bin_indices, k_neighbors=3, random_state=seed),
        "SMOTE_ENN": SMOTEENN(smote=SMOTE(k_neighbors=3, random_state=seed), random_state=seed),
        "LS_GPR_NoUAF": LSGPRUAFSampler(
            use_uncertainty_filter=False,
            n_restarts_optimizer=1,
            random_state=seed,
        ),
        "LS_GPR_UAF": LSGPRUAFSampler(
            use_uncertainty_filter=True,
            uncertainty_percentile=75.0,
            n_restarts_optimizer=1,
            random_state=seed,
        ),
    }


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted.tolist()


def run_wilcoxon_tests(df_res: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """Paired two-sided Wilcoxon signed-rank test: LS_GPR_UAF vs. each comparator."""
    ref_method = "LS_GPR_UAF"
    metrics_to_test = ["Macro_F1", "Macro_PR_AUC", "MCC", "Class4_PR_AUC"]
    rows: List[Dict[str, Any]] = []

    for clf_name in df_res["Classifier"].unique():
        sub = df_res[df_res["Classifier"] == clf_name]
        comparators = [m for m in sub["Sampler"].unique() if m != ref_method]

        for metric in metrics_to_test:
            p_raw_list = []
            temp_rows = []
            ref_vals = (
                sub[sub["Sampler"] == ref_method]
                .sort_values("Split")[metric]
                .to_numpy()
            )
            for comp in comparators:
                comp_vals = (
                    sub[sub["Sampler"] == comp]
                    .sort_values("Split")[metric]
                    .to_numpy()
                )
                diff = ref_vals - comp_vals
                if np.allclose(diff, 0.0):
                    stat, p_val = 0.0, 1.0
                else:
                    stat, p_val = wilcoxon(ref_vals, comp_vals, alternative="two-sided")
                p_raw_list.append(float(p_val))
                temp_rows.append({
                    "Classifier": clf_name,
                    "Metric": metric,
                    "Reference": ref_method,
                    "Comparator": comp,
                    "Ref_Mean": float(np.mean(ref_vals)),
                    "Comp_Mean": float(np.mean(comp_vals)),
                    "Mean_Diff": float(np.mean(diff)),
                    "Wilcoxon_Stat": float(stat),
                    "p_raw": float(p_val),
                })

            p_adj_list = holm_bonferroni(p_raw_list)
            for r, p_adj in zip(temp_rows, p_adj_list):
                r["p_holm"] = p_adj
                r["Significant_0.05"] = p_adj < 0.05
                rows.append(r)

    df_stats = pd.DataFrame(rows)
    df_stats.to_csv(os.path.join(out_dir, "exp2_wilcoxon_holm_tests.csv"), index=False)
    return df_stats


def run_experiment_2(
    X_eng: pd.DataFrame,
    y: np.ndarray,
    rskf: RepeatedStratifiedKFold,
    classifiers: Dict[str, Any],
    out_dir: str,
    seed: int = 42,
) -> pd.DataFrame:
    print("\n=== Running Experiment 2: Oversampling Benchmark (SMOTE Family vs. LS-GPR-UAF) ===")
    bin_cols, cont_cols = split_binary_continuous_cols(X_eng)
    bin_indices = [X_eng.columns.get_loc(c) for c in bin_cols]
    records: List[Dict[str, Any]] = []

    for split_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_eng, y)):
        t0 = time.time()
        X_tr_raw, X_te_raw = X_eng.iloc[tr_idx].reset_index(drop=True), X_eng.iloc[te_idx].reset_index(drop=True)
        y_tr, y_te = y[tr_idx], y[te_idx]

        samplers = get_samplers(bin_indices, seed=seed + split_idx)

        for samp_name, sampler in samplers.items():
            use_cost_sensitive = sampler == "COST_SENSITIVE"

            if isinstance(sampler, LSGPRUAFSampler):
                # Resample in raw clinical space so flags & ratios stay 100% consistent, then scale
                X_res_raw, y_res = sampler.fit_resample(X_tr_raw, y_tr)
                X_tr_scaled, X_te_scaled = scale_continuous_only(X_res_raw, X_te_raw, cont_cols)
            elif sampler is None or use_cost_sensitive:
                X_tr_scaled, X_te_scaled = scale_continuous_only(X_tr_raw, X_te_raw, cont_cols)
                y_res = y_tr
            else:
                # Distance-based SMOTE variants operate on RobustScaled continuous features
                X_tr_s, X_te_scaled = scale_continuous_only(X_tr_raw, X_te_raw, cont_cols)
                try:
                    X_res_arr, y_res = sampler.fit_resample(X_tr_s, y_tr)
                    X_tr_scaled = pd.DataFrame(X_res_arr, columns=X_eng.columns)
                except ValueError as e:
                    print(f"[Warn] Split {split_idx} {samp_name} failed ({e}); skipping.")
                    continue

            for clf_name, clf in classifiers.items():
                metrics = fit_and_eval_fold(
                    clf, X_tr_scaled, y_res, X_te_scaled, y_te, use_cost_sensitive=use_cost_sensitive
                )
                records.append({
                    "Experiment": "Exp2_Oversampling",
                    "Sampler": samp_name,
                    "Classifier": clf_name,
                    "Split": split_idx,
                    **metrics,
                })

        print(f"  Completed split {split_idx + 1} in {time.time() - t0:.1f}s")

    df_res = pd.DataFrame(records)
    df_res.to_csv(os.path.join(out_dir, "exp2_oversampling_raw_folds.csv"), index=False)

    summary = (
        df_res.groupby(["Classifier", "Sampler"])[
            [
                "Macro_F1",
                "Macro_PR_AUC",
                "MCC",
                "Balanced_Acc",
                "Class4_PR_AUC",
                "Class4_Recall",
                "Class4_FNR",
                "Brier_Score",
                "ECE",
            ]
        ]
        .agg(["mean", "std", "median"])
    )
    summary.to_csv(os.path.join(out_dir, "exp2_oversampling_summary.csv"))

    if df_res["Split"].nunique() >= 5:
        run_wilcoxon_tests(df_res, out_dir)
    print("Experiment 2 complete. Saved to:", out_dir)
    return df_res


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Col31 LS-GPR-UAF Leakage-Free Experiment Pipeline")
    parser.add_argument("--raw_csv", type=str, default="Col31.csv")
    parser.add_argument("--eng_csv", type=str, default="Col31_LeakFree_Engineered.csv")
    parser.add_argument("--exp", type=str, choices=["1", "2", "all"], default="all")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--n_repeats", type=int, default=10)
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick_test", action="store_true", help="Run 5 folds x 1 repeat for fast verification")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_repeats = 1 if args.quick_test else args.n_repeats

    df_raw = pd.read_csv(args.raw_csv)
    if os.path.exists(args.eng_csv):
        df_eng = pd.read_csv(args.eng_csv)
    else:
        print(f"[Info] {args.eng_csv} not found; rebuilding 40 leak-free features from {args.raw_csv}...")
        df_eng = build_col31_engineered_features(df_raw)

    y = df_raw[TARGET_COL].to_numpy(dtype=int)
    X_raw = df_raw.drop(columns=[TARGET_COL])
    X_eng = df_eng.drop(columns=[TARGET_COL])

    rskf = RepeatedStratifiedKFold(
        n_splits=args.n_splits,
        n_repeats=n_repeats,
        random_state=args.seed,
    )
    classifiers = build_classifiers(seed=args.seed, quick_test=args.quick_test)
    print(f"Loaded N={len(y)} | Raw features={X_raw.shape[1]} | Engineered features={X_eng.shape[1]}")
    print(f"Classifiers active: {list(classifiers.keys())} | CV splits={args.n_splits}x{n_repeats}")

    if args.exp in ("1", "all"):
        run_experiment_1(X_raw, X_eng, y, rskf, classifiers, args.out_dir)
    if args.exp in ("2", "all"):
        run_experiment_2(X_eng, y, rskf, classifiers, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
