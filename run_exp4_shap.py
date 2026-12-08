"""
run_exp4_shap.py
Experiment 4: Clinical Interpretability via TreeSHAP on Optimal LS-GPR-UAF Pipelines.

Strictly leakage-free protocol:
  1. Partition Col31_LeakFree_Engineered.csv into 80% Train / 20% Held-Out Test (Stratified).
  2. Fit LS-GPR-UAF and RobustScaler strictly on X_train.
  3. Train the chosen optimal classifier(s) (ExtraTrees, CatBoost, RandomForest, XGBoost, LightGBM).
  4. Compute exact TreeSHAP attributions strictly on the untouched X_test.
  5. Export:
       - Global multi-class mean |SHAP| feature importance CSV + stacked bar plot
       - High-risk Class 4 SHAP importance CSV + beeswarm plot (colored by unscaled clinical values)
       - 2x2 SHAP dependence plots for the top 4 continuous clinical risk factors of Class 4

Recommended install (Google Colab):
    pip install -q shap catboost

Usage:
    python run_exp4_shap.py --models ExtraTrees CatBoost --perturb_scale 0.20
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Any, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler

from ls_gpr_uaf import LSGPRUAFSampler

warnings.filterwarnings("ignore")

TARGET_COL = "Colonoscopy"
CLASS_LABELS = [0, 1, 2, 3, 4, 5, 6]
HIGH_RISK_CLASS = 4


def build_tree_model(name: str, seed: int = 42) -> Any:
    if name == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, random_seed=seed, verbose=0)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, eval_metric="mlogloss", random_state=seed, n_jobs=-1
        )
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=-1, verbose=-1
        )
    raise ValueError(f"Unsupported model for TreeSHAP: {name}")


def normalize_multiclass_shap(raw_shap_values: Any, n_classes: int = 7) -> np.ndarray:
    """
    Normalize SHAP output across versions (<0.45 list of arrays vs >=0.45 3D ndarray)
    into canonical shape: (n_samples, n_features, n_classes).
    """
    if isinstance(raw_shap_values, list):
        # List of n_classes arrays each of shape (n_samples, n_features)
        arr = np.stack(raw_shap_values, axis=-1)
    else:
        arr = np.asarray(raw_shap_values)
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        elif arr.ndim == 3 and arr.shape[0] == n_classes and arr.shape[-1] != n_classes:
            arr = np.transpose(arr, (1, 2, 0))
    return arr


def plot_global_shap_bar(shap_3d: np.ndarray, feature_names: List[str], model_name: str, out_dir: str, top_k: int = 15) -> pd.DataFrame:
    """Stacked mean |SHAP| bar plot across all 7 endoscopic classes."""
    # mean |SHAP| per feature per class: shape (n_features, n_classes)
    mean_abs_per_class = np.mean(np.abs(shap_3d), axis=0)
    total_importance = mean_abs_per_class.sum(axis=1)

    df_imp = pd.DataFrame(mean_abs_per_class, columns=[f"Class_{c}" for c in CLASS_LABELS])
    df_imp.insert(0, "Feature", feature_names)
    df_imp["Total_Mean_Abs_SHAP"] = total_importance
    df_imp = df_imp.sort_values("Total_Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    df_imp.to_csv(os.path.join(out_dir, f"exp4_shap_global_importance_{model_name}.csv"), index=False)

    top_df = df_imp.head(top_k).iloc[::-1]
    class_cols = [f"Class_{c}" for c in CLASS_LABELS]
    palette = ["#64748B", "#3B82F6", "#10B981", "#F59E0B", "#DC2626", "#8B5CF6", "#06B6D4"]

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=200)
    left = np.zeros(len(top_df))
    for col, color in zip(class_cols, palette):
        vals = top_df[col].to_numpy()
        label = f"{col} (High-Risk)" if col == f"Class_{HIGH_RISK_CLASS}" else col
        ax.barh(top_df["Feature"], vals, left=left, color=color, edgecolor="white", linewidth=0.4, label=label)
        left += vals

    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output Magnitude)", fontsize=10, fontweight="bold")
    ax.set_title(f"Global Multi-Class Feature Attribution ({model_name} + LS-GPR-UAF)", fontsize=11.5, fontweight="bold")
    ax.legend(title="Endoscopic Class", fontsize=8.5, title_fontsize=9, loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"exp4_shap_global_bar_{model_name}.png"), dpi=200, bbox_inches="tight")
    plt.close()
    return df_imp


def plot_class4_shap_analysis(
    shap_c4: np.ndarray,
    X_test_raw: pd.DataFrame,
    model_name: str,
    out_dir: str,
    top_k: int = 15,
) -> pd.DataFrame:
    """Export Class 4 SHAP importance, beeswarm plot, and 2x2 continuous dependence plots."""
    import shap

    feature_names = list(X_test_raw.columns)
    mean_abs_c4 = np.mean(np.abs(shap_c4), axis=0)
    df_c4 = pd.DataFrame({
        "Feature": feature_names,
        "Class4_Mean_Abs_SHAP": mean_abs_c4,
        "Class4_Mean_Signed_SHAP": np.mean(shap_c4, axis=0),
    }).sort_values("Class4_Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    df_c4.to_csv(os.path.join(out_dir, f"exp4_shap_class4_importance_{model_name}.csv"), index=False)

    # 1. Class 4 Beeswarm Plot (using raw clinical feature values for intuitive High/Low coloring)
    plt.figure(figsize=(9.5, 6.2), dpi=200)
    shap.summary_plot(
        shap_c4,
        X_test_raw,
        feature_names=feature_names,
        max_display=top_k,
        show=False,
    )
    plt.title(f"Class 4 (High-Risk Minority) SHAP Beeswarm ({model_name} + LS-GPR-UAF)", fontsize=11.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"exp4_shap_class4_beeswarm_{model_name}.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 2. 2x2 Dependence Plots for top 4 continuous features driving Class 4 risk
    cont_candidates = [f for f in df_c4["Feature"] if X_test_raw[f].nunique() > 5][:4]
    if len(cont_candidates) >= 1:
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=200)
        age_vals = X_test_raw["Age"].to_numpy() if "Age" in X_test_raw.columns else None

        for ax, feat in zip(axes.flat, cont_candidates):
            f_idx = feature_names.index(feat)
            x_vals = X_test_raw[feat].to_numpy()
            y_shap = shap_c4[:, f_idx]

            # Color by Age (or Gender if plotting Age itself)
            color_feat = "Gender" if feat == "Age" and "Gender" in X_test_raw.columns else "Age"
            c_vals = X_test_raw[color_feat].to_numpy() if color_feat in X_test_raw.columns else None

            sc = ax.scatter(x_vals, y_shap, c=c_vals, cmap="coolwarm", alpha=0.65, s=20, edgecolor="none")
            ax.axhline(0.0, color="#475569", linestyle="--", linewidth=0.9)
            ax.set_xlabel(f"{feat} (Original Clinical Scale)", fontsize=9.5, fontweight="bold")
            ax.set_ylabel(f"SHAP Value for Class 4", fontsize=9.5, fontweight="bold")
            ax.set_title(f"Dependence: {feat}", fontsize=10.5, fontweight="bold")
            if c_vals is not None:
                cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label(color_feat, fontsize=8.5)

        for ax in axes.flat[len(cont_candidates):]:
            ax.axis("off")

        plt.suptitle(f"Top Clinical Risk Factor Dependence Plots for Class 4 ({model_name} + LS-GPR-UAF)", fontsize=12, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"exp4_shap_class4_dependence_{model_name}.png"), dpi=200, bbox_inches="tight")
        plt.close()

    return df_c4


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: TreeSHAP Clinical Interpretability")
    parser.add_argument("--eng_csv", type=str, default="Col31_LeakFree_Engineered.csv")
    parser.add_argument("--models", nargs="+", default=["ExtraTrees", "CatBoost"],
                        choices=["ExtraTrees", "CatBoost", "RandomForest", "XGBoost", "LightGBM"])
    parser.add_argument("--perturb_scale", type=float, default=0.20)
    parser.add_argument("--out_dir", type=str, default="outputs_exp4")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import shap
    except ImportError as exc:
        raise SystemExit(
            "[Error] 'shap' package is not installed. Please run: pip install -q shap"
        ) from exc

    os.makedirs(args.out_dir, exist_ok=True)
    df_eng = pd.read_csv(args.eng_csv)
    X = df_eng.drop(columns=[TARGET_COL])
    y = df_eng[TARGET_COL].to_numpy(dtype=int)

    bin_cols = [c for c in X.columns if X[c].nunique() <= 2]
    cont_cols = [c for c in X.columns if c not in bin_cols]

    # Strict 80/20 stratified split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=args.seed)
    tr_idx, te_idx = next(sss.split(X, y))
    X_tr_raw = X.iloc[tr_idx].reset_index(drop=True)
    X_te_raw = X.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = y[tr_idx], y[te_idx]

    print(f"=== Running Experiment 4: TreeSHAP Interpretability (Train={len(y_tr)}, Held-Out Test={len(y_te)}) ===")
    print("Step 1/3: Synthesizing training fold with LS-GPR-UAF (leakage-free)...")
    sampler = LSGPRUAFSampler(
        use_uncertainty_filter=True,
        uncertainty_percentile=75.0,
        perturb_scale=args.perturb_scale,
        n_restarts_optimizer=1,
        random_state=args.seed,
    )
    X_res_raw, y_res = sampler.fit_resample(X_tr_raw, y_tr)

    scaler = RobustScaler()
    X_tr_scaled = X_res_raw.copy()
    X_te_scaled = X_te_raw.copy()
    X_tr_scaled[cont_cols] = scaler.fit_transform(X_res_raw[cont_cols])
    X_te_scaled[cont_cols] = scaler.transform(X_te_raw[cont_cols])

    for model_name in args.models:
        print(f"\nStep 2/3: Training {model_name} on LS-GPR-UAF resampled training fold...")
        try:
            clf = build_tree_model(model_name, seed=args.seed)
        except ImportError as e:
            print(f"[Warn] Skipping {model_name}: {e}")
            continue

        clf.fit(X_tr_scaled, y_res)

        print(f"Step 3/3: Computing exact TreeSHAP values on untouched X_test ({len(X_te_scaled)} patients)...")
        explainer = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_te_scaled)
        shap_3d = normalize_multiclass_shap(raw_shap, n_classes=len(CLASS_LABELS))

        df_global = plot_global_shap_bar(shap_3d, list(X.columns), model_name, args.out_dir)
        c4_idx = CLASS_LABELS.index(HIGH_RISK_CLASS)
        df_c4 = plot_class4_shap_analysis(shap_3d[:, :, c4_idx], X_te_raw, model_name, args.out_dir)

        print(f"\nTop 8 Global Features ({model_name}):")
        print(df_global[["Feature", "Total_Mean_Abs_SHAP", "Class_4"]].head(8).round(4).to_string(index=False))
        print(f"\nTop 8 Class 4 (High-Risk) Features ({model_name}):")
        print(df_c4.head(8).round(4).to_string(index=False))

    print(f"\nExperiment 4 complete! Outputs saved to: {args.out_dir}/")


if __name__ == "__main__":
    main()
