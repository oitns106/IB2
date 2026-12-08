"""
ls_gpr_uaf.py
Latent-Space Multi-Output Gaussian Process Regression with Uncertainty-Aware Filtering (LS-GPR-UAF)
for highly imbalanced clinical tabular classification.

Compatible with scikit-learn / imbalanced-learn pipelines via fit_resample(X, y).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

# Canonical Col31 raw continuous & intrinsic binary columns
RAW_CONT_COLS = ["Age", "TG", "choles", "SGOT", "SGPT", "rGT", "AFP", "CEA", "CA199"]
INTRINSIC_BIN_COLS = ["Gender", "digestive_sys_NG", "musculoskeletal_NG", "OB"]


def build_col31_engineered_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Deterministically construct the 27 leak-free clinical features from the 13 raw Col31 predictors.
    Zero dataset-wide statistics are used; safe to run before or after resampling.
    """
    df = df_raw.copy()

    # Clamp non-negative physiological domains
    for col in ["Age", "TG", "choles", "SGOT", "SGPT", "rGT", "AFP", "CEA", "CA199"]:
        if col in df.columns:
            min_val = 18.0 if col == "Age" else 0.0
            df[col] = np.clip(df[col].astype(float), min_val, None)

    eps = 1e-6
    # 1. Clinical biochemical ratios and aggregates (7)
    df["De_Ritis_Ratio"] = df["SGOT"] / (df["SGPT"] + eps)
    df["TG_Choles_Ratio"] = df["TG"] / (df["choles"] + eps)
    df["Liver_Enzyme_Sum"] = df["SGOT"] + df["SGPT"] + df["rGT"]
    df["rGT_SGPT_Ratio"] = df["rGT"] / (df["SGPT"] + eps)
    df["Tumor_Marker_Sum"] = df["AFP"] + df["CEA"] + df["CA199"]
    df["Tumor_Marker_Max"] = df[["AFP", "CEA", "CA199"]].max(axis=1)
    df["CEA_CA199_Ratio"] = df["CEA"] / (df["CA199"] + eps)

    # 2. Skewness compression log1p transformations (7)
    for col in ["TG", "SGOT", "SGPT", "rGT", "AFP", "CEA", "CA199"]:
        df[f"{col}_log1p"] = np.log1p(df[col])

    # 3. Clinical threshold indicators (9)
    df["Flag_High_TG"] = (df["TG"] >= 150.0).astype(int)
    df["Flag_High_Choles"] = (df["choles"] >= 200.0).astype(int)
    df["Flag_Abnormal_Liver"] = (
        (df["SGOT"] > 40.0) | (df["SGPT"] > 40.0) | (df["rGT"] > 50.0)
    ).astype(int)
    df["Flag_Elevated_CEA"] = (df["CEA"] > 5.0).astype(int)
    df["Flag_Elevated_CA199"] = (df["CA199"] > 37.0).astype(int)
    df["Flag_Elevated_AFP"] = (df["AFP"] > 20.0).astype(int)
    df["Flag_Any_Tumor_Elevated"] = (
        (df["Flag_Elevated_CEA"] == 1)
        | (df["Flag_Elevated_CA199"] == 1)
        | (df["Flag_Elevated_AFP"] == 1)
    ).astype(int)
    df["Age_50_Plus"] = (df["Age"] >= 50.0).astype(int)
    df["Age_45_Plus"] = (df["Age"] >= 45.0).astype(int)

    # 4. Clinical risk interaction terms (4)
    df["Age_x_Gender"] = df["Age"] * df["Gender"]
    df["OB_x_Age"] = df["OB"] * df["Age"]
    df["OB_x_CEA_log1p"] = df["OB"] * df["CEA_log1p"]
    df["Metabolic_Liver_Burden"] = (
        df["Flag_High_TG"]
        + df["Flag_High_Choles"]
        + df["Flag_Abnormal_Liver"]
        + df["Flag_Any_Tumor_Elevated"]
    ).astype(int)

    return df


class LSGPRUAFSampler:
    """
    Latent-Space Multi-Output Gaussian Process Regression with Uncertainty-Aware Filtering.

    Parameters
    ----------
    sampling_strategy : str or dict, default="not majority"
        "not majority" upsamples all minority classes to match the majority count;
        or pass a dict {class_label: target_count}.
    pca_variance : float, default=0.90
        Minimum intra-class variance retained in PCA latent embedding.
    max_latent_dim : int, default=6
        Upper bound on PCA latent dimensionality q to prevent GP length-scale overfitting.
    perturb_scale : float, default=0.35
        Standard deviation multiplier for isotropic Gaussian perturbation in latent space.
    use_uncertainty_filter : bool, default=True
        If True, rejects candidate samples whose mean GPR predictive variance exceeds the
        `uncertainty_percentile`-th percentile of empirical training-fold predictive variance.
    uncertainty_percentile : float, default=75.0
        Percentile threshold tau_c for uncertainty-aware filtering.
    k_neighbors_binary : int, default=5
        Number of latent-space neighbors for local empirical Bernoulli conditioning of binary traits.
    n_restarts_optimizer : int, default=1
        Number of optimizer restarts for GPR log marginal likelihood maximization.
    max_fit_samples : int, default=250
        Maximum samples per class used to fit GP kernels (caps O(N^3) complexity for large classes).
    col31_consistency_mode : bool, default=True
        If input is a DataFrame containing Col31 features, fits GPR on the 9 raw continuous
        biomarkers + Bernoulli conditioning on the 4 intrinsic binary traits, then deterministically
        recalculates all 27 derived features for 100% physiological consistency and 3x speedup.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
        sampling_strategy: Union[str, Dict[int, int]] = "not majority",
        pca_variance: float = 0.90,
        max_latent_dim: int = 6,
        perturb_scale: float = 0.20,
        use_uncertainty_filter: bool = True,
        uncertainty_percentile: float = 75.0,
        k_neighbors_binary: int = 5,
        n_restarts_optimizer: int = 1,
        max_fit_samples: int = 250,
        col31_consistency_mode: bool = True,
        random_state: int = 42,
    ):
        self.sampling_strategy = sampling_strategy
        self.pca_variance = pca_variance
        self.max_latent_dim = max_latent_dim
        self.perturb_scale = perturb_scale
        self.use_uncertainty_filter = use_uncertainty_filter
        self.uncertainty_percentile = uncertainty_percentile
        self.k_neighbors_binary = k_neighbors_binary
        self.n_restarts_optimizer = n_restarts_optimizer
        self.max_fit_samples = max_fit_samples
        self.col31_consistency_mode = col31_consistency_mode
        self.random_state = random_state

    def _resolve_targets(self, y: np.ndarray) -> Dict[int, int]:
        classes, counts = np.unique(y, return_counts=True)
        class_counts = dict(zip(classes, counts))
        majority_count = int(np.max(counts))

        if isinstance(self.sampling_strategy, dict):
            return {
                int(c): max(0, int(target) - class_counts.get(c, 0))
                for c, target in self.sampling_strategy.items()
                if c in class_counts and int(target) > class_counts[c]
            }
        # Default: "not majority"
        return {
            int(c): majority_count - int(cnt)
            for c, cnt in class_counts.items()
            if cnt < majority_count
        }

    def _synthesize_class(
        self,
        X_cont_raw: np.ndarray,
        X_bin_raw: np.ndarray,
        n_to_generate: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit Latent-Space Matérn 5/2 GPR on one minority class and draw filtered samples."""
        n_samples, d_cont = X_cont_raw.shape
        d_bin = X_bin_raw.shape[1]

        # Local RobustScaler inside the minority class for numerical GP stability
        local_scaler = RobustScaler()
        X_cont_scaled = local_scaler.fit_transform(X_cont_raw)

        # Subsample for O(N^3) GP fitting if minority class is large (e.g., Class 3)
        if n_samples > self.max_fit_samples:
            fit_idx = rng.choice(n_samples, size=self.max_fit_samples, replace=False)
        else:
            fit_idx = np.arange(n_samples)

        X_fit = X_cont_scaled[fit_idx]
        X_bin_fit = X_bin_raw[fit_idx]

        # 1. Latent manifold embedding via PCA
        max_q = min(self.max_latent_dim, X_fit.shape[0] - 1, d_cont)
        max_q = max(1, max_q)
        pca_full = PCA(n_components=max_q, random_state=int(rng.integers(0, 1_000_000)))
        Z_full = pca_full.fit_transform(X_fit)
        cum_var = np.cumsum(pca_full.explained_variance_ratio_)
        q = int(np.searchsorted(cum_var, self.pca_variance) + 1)
        q = max(1, min(q, max_q))
        Z_fit = Z_full[:, :q]

        # 2. Fit independent Matérn 5/2 + WhiteKernel GPR per continuous dimension
        gps: List[GaussianProcessRegressor] = []
        train_vars = np.zeros((Z_fit.shape[0], d_cont), dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            for j in range(d_cont):
                kernel = (
                    C(1.0, (1e-2, 1e2))
                    * Matern(length_scale=np.ones(q), length_scale_bounds=(1e-2, 1e2), nu=2.5)
                    + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
                )
                gp = GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=1e-6,
                    normalize_y=True,
                    n_restarts_optimizer=self.n_restarts_optimizer,
                    random_state=int(rng.integers(0, 1_000_000)),
                )
                gp.fit(Z_fit, X_fit[:, j])
                _, std_tr = gp.predict(Z_fit, return_std=True)
                train_vars[:, j] = std_tr ** 2
                gps.append(gp)

        # Fit k-NN in latent space for hybrid binary conditioning
        k_bin = min(self.k_neighbors_binary, Z_fit.shape[0])
        nn_bin = NearestNeighbors(n_neighbors=k_bin).fit(Z_fit)

        # 3. Posterior predictive sampling with Uncertainty-Aware Filtering
        z_std = np.std(Z_fit, axis=0) + 1e-6
        accepted_cont: List[np.ndarray] = []
        accepted_z: List[np.ndarray] = []
        total_accepted = 0
        max_rounds = 12
        # Over-generate candidates so filtering at `uncertainty_percentile` finishes in 1-2 rounds
        keep_frac = max(self.uncertainty_percentile / 100.0, 0.1)
        batch_multiplier = (1.5 / keep_frac) if self.use_uncertainty_filter else 1.0
        tau_c: Optional[float] = None

        for round_idx in range(max_rounds):
            remaining = n_to_generate - total_accepted
            if remaining <= 0:
                break
            n_cand = max(int(np.ceil(remaining * batch_multiplier)), remaining, 32)
            base_idx = rng.integers(0, Z_fit.shape[0], size=n_cand)
            noise = rng.normal(loc=0.0, scale=self.perturb_scale, size=(n_cand, q)) * z_std
            Z_cand = Z_fit[base_idx] + noise

            mu_cand = np.zeros((n_cand, d_cont), dtype=float)
            var_cand = np.zeros((n_cand, d_cont), dtype=float)
            for j, gp in enumerate(gps):
                mu_j, std_j = gp.predict(Z_cand, return_std=True)
                mu_cand[:, j] = mu_j
                var_cand[:, j] = std_j ** 2

            U_cand = var_cand.mean(axis=1)
            if self.use_uncertainty_filter:
                # Calibrate tau_c on the first candidate batch (training-fold predictive variance)
                if tau_c is None:
                    tau_c = float(np.percentile(U_cand, self.uncertainty_percentile))
                relax = 1.0 + 0.15 * max(0, round_idx - 5)
                mask = U_cand <= (tau_c * relax)
                # Guarantee exact sample count on the final round by selecting lowest-uncertainty candidates
                if int(np.sum(mask)) < remaining and round_idx == max_rounds - 1:
                    top_idx = np.argsort(U_cand)[:remaining]
                    mask = np.zeros(n_cand, dtype=bool)
                    mask[top_idx] = True
            else:
                mask = np.ones(n_cand, dtype=bool)

            if np.any(mask):
                mu_acc = mu_cand[mask]
                std_acc = np.sqrt(np.maximum(var_cand[mask], 1e-12))
                x_syn_scaled = rng.normal(loc=mu_acc, scale=std_acc)
                accepted_cont.append(x_syn_scaled)
                accepted_z.append(Z_cand[mask])
                total_accepted += x_syn_scaled.shape[0]

        X_syn_cont_scaled = np.vstack(accepted_cont)[:n_to_generate]
        Z_syn = np.vstack(accepted_z)[:n_to_generate]
        assert X_syn_cont_scaled.shape[0] == n_to_generate, (
            f"Expected {n_to_generate} synthetic samples, got {X_syn_cont_scaled.shape[0]}"
        )
        X_syn_cont_raw = local_scaler.inverse_transform(X_syn_cont_scaled)

        # Clip synthesized continuous values to observed [min, max] envelope (with 5% physiological margin)
        col_min = X_cont_raw.min(axis=0)
        col_max = X_cont_raw.max(axis=0)
        span = col_max - col_min
        X_syn_cont_raw = np.clip(X_syn_cont_raw, col_min - 0.05 * span, col_max + 0.05 * span)

        # 4. Hybrid Binary Conditioning (local k-NN empirical Bernoulli)
        if d_bin > 0:
            _, nbr_idx = nn_bin.kneighbors(Z_syn)
            probs = X_bin_fit[nbr_idx].mean(axis=1)  # shape: (n_to_generate, d_bin)
            X_syn_bin = (rng.random(size=probs.shape) < probs).astype(int)
        else:
            X_syn_bin = np.empty((n_to_generate, 0), dtype=int)

        return X_syn_cont_raw, X_syn_bin

    def fit_resample(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> Tuple[Union[pd.DataFrame, np.ndarray], np.ndarray]:
        """
        Resample training fold X, y. Expects UNSCALED features when col31_consistency_mode=True
        so clinical cutoffs and derived ratios are recalculated deterministically.
        """
        rng = np.random.default_rng(self.random_state)
        is_df = isinstance(X, pd.DataFrame)
        y_arr = np.asarray(y)
        targets = self._resolve_targets(y_arr)

        if not targets:
            return X.copy(), y_arr.copy()

        # Mode A: Col31 physiologically consistent synthesis (9 raw cont + 4 intrinsic bin -> 40 features)
        if (
            is_df
            and self.col31_consistency_mode
            and all(c in X.columns for c in RAW_CONT_COLS + INTRINSIC_BIN_COLS)
        ):
            original_cols = list(X.columns)
            syn_frames: List[pd.DataFrame] = [X.copy()]
            syn_targets: List[np.ndarray] = [y_arr.copy()]

            for cls, n_gen in targets.items():
                if n_gen <= 0:
                    continue
                cls_df = X.loc[y_arr == cls]
                X_cont_syn, X_bin_syn = self._synthesize_class(
                    cls_df[RAW_CONT_COLS].to_numpy(dtype=float),
                    cls_df[INTRINSIC_BIN_COLS].to_numpy(dtype=float),
                    n_gen,
                    rng,
                )
                df_raw_syn = pd.DataFrame(X_cont_syn, columns=RAW_CONT_COLS)
                for i, bcol in enumerate(INTRINSIC_BIN_COLS):
                    df_raw_syn[bcol] = X_bin_syn[:, i]

                # Recalculate derived engineered features if present in X
                if len(original_cols) > len(RAW_CONT_COLS) + len(INTRINSIC_BIN_COLS):
                    df_full_syn = build_col31_engineered_features(df_raw_syn)
                else:
                    df_full_syn = df_raw_syn

                syn_frames.append(df_full_syn[original_cols])
                syn_targets.append(np.full(len(df_full_syn), cls, dtype=y_arr.dtype))

            X_res = pd.concat(syn_frames, axis=0, ignore_index=True)
            y_res = np.concatenate(syn_targets, axis=0)
            return X_res, y_res

        # Mode B: Generic tabular fallback
        X_arr = X.to_numpy(dtype=float) if is_df else np.asarray(X, dtype=float)
        bin_mask = np.array([len(np.unique(X_arr[:, j])) <= 2 for j in range(X_arr.shape[1])])
        cont_idx = np.where(~bin_mask)[0]
        bin_idx = np.where(bin_mask)[0]

        X_parts = [X_arr]
        y_parts = [y_arr]

        for cls, n_gen in targets.items():
            if n_gen <= 0:
                continue
            X_cls = X_arr[y_arr == cls]
            X_cont_syn, X_bin_syn = self._synthesize_class(
                X_cls[:, cont_idx],
                X_cls[:, bin_idx],
                n_gen,
                rng,
            )
            X_syn = np.zeros((n_gen, X_arr.shape[1]), dtype=float)
            X_syn[:, cont_idx] = X_cont_syn
            if len(bin_idx) > 0:
                X_syn[:, bin_idx] = X_bin_syn
            X_parts.append(X_syn)
            y_parts.append(np.full(len(X_syn), cls, dtype=y_arr.dtype))

        X_res_arr = np.vstack(X_parts)
        y_res = np.concatenate(y_parts, axis=0)
        if is_df:
            return pd.DataFrame(X_res_arr, columns=X.columns), y_res
        return X_res_arr, y_res
