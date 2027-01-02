"""Clustered conformal classification for problems with many classes.

Implements Ding, Angelopoulos, Bates, Jordan and Tibshirani (NeurIPS 2023):
classes with similar calibration nonconformity score distributions are
grouped into clusters via quantile-embedding k-means, and a single conformal
threshold is calibrated per cluster. Rare classes with too few calibration
samples for class-conditional coverage are pooled into a fallback cluster
instead of producing trivial all-class prediction sets.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.scores import get_score

__all__ = ["ClusteredConformalClassifier", "SUREConformalClassifier"]


def _kmeans(X: np.ndarray, k: int, rng: np.random.Generator, n_init: int = 8, max_iter: int = 50) -> np.ndarray:
    """Pure-NumPy k-means++ returning integer cluster assignments in ``0..k-1``."""
    n = X.shape[0]
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=np.int64)
    k = min(k, n)
    best_labels = np.zeros(n, dtype=np.int64)
    best_inertia = math.inf
    for _ in range(n_init):
        # k-means++ seeding
        centers = np.empty((k, X.shape[1]), dtype=float)
        c0 = int(rng.integers(0, n))
        centers[0] = X[c0]
        d2 = np.sum((X - centers[0]) ** 2, axis=1)
        for j in range(1, k):
            tot = float(d2.sum())
            if tot <= 0.0:
                idx = int(rng.integers(0, n))
            else:
                probs = d2 / tot
                idx = int(rng.choice(n, p=probs))
            centers[j] = X[idx]
            d2 = np.minimum(d2, np.sum((X - centers[j]) ** 2, axis=1))
        labels = np.zeros(n, dtype=np.int64)
        for _it in range(max_iter):
            dist2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dist2, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    centers[j] = X[mask].mean(axis=0)
                else:
                    centers[j] = X[int(rng.integers(0, n))]
        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


class ClusteredConformalClassifier(_Conformal):
    """Clustered conformal prediction for many-class classification
    (Ding, Angelopoulos, Bates, Jordan and Tibshirani, NeurIPS 2023).

    Standard class-conditional (Mondrian) conformal classification needs at
    least ``ceil(1 / alpha) - 1`` calibration examples *per class* to produce
    non-trivial sets. When there are dozens or hundreds of classes, rare
    classes get infinite thresholds and enter every prediction set.

    ``ClusteredConformalClassifier`` splits the calibration set into a
    clustering subset (fraction ``frac_clustering``) and a disjoint conformal
    calibration subset (``1 - frac_clustering``):

    1. On the clustering subset, each sufficiently populated class is
       represented by its empirical score quantile vector over
       ``quantile_grid`` and grouped into ``n_clusters`` clusters by k-means.
       Rare classes (fewer than ``min_class_samples`` clustering samples) are
       assigned to a shared fallback cluster ``-1`` whose scores are pooled
       with the full calibration split.
    2. On the disjoint calibration split, exact ``conformal_quantile`` is
       computed per cluster, guaranteeing exact finite-sample
       **cluster-conditional coverage** ``>= 1 - alpha`` (and therefore exact
       marginal coverage ``>= 1 - alpha``) without data snooping.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional classifier with ``predict_proba`` and ``classes_``.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% prediction sets.
    score : {"lac", "aps", "raps", "saps"} or score object, default="lac"
        Classification nonconformity score.
    n_clusters : int or "auto", default="auto"
        Number of class clusters. ``"auto"`` chooses
        ``max(1, min(n_eligible // 2, int(round(sqrt(n_eligible)))))``.
    frac_clustering : float, default=0.5
        Fraction of calibration data reserved for learning class clusters
        (must lie in ``(0, 1)``).
    quantile_grid : tuple of float, default=(0.5, 0.6, 0.7, 0.8, 0.9)
        Quantile levels used to embed each class's score distribution.
    min_class_samples : int or None, default=None
        Minimum clustering samples required for a class to participate in
        clustering (defaults to ``max(4, ceil(0.5 / alpha))``).
    random_state : int, np.random.Generator or None, default=None
        Seed for the clustering/calibration split, k-means, and randomized
        classification scores.
    classes : array-like or None, default=None
        Explicit class labels for probability columns when ``estimator=None``.

    Reference
    ---------
    Ding, Angelopoulos, Bates, Jordan and Tibshirani (2023). Class-conditional
    conformal prediction with many classes. NeurIPS 2023. arXiv:2306.09335.
    """

    _model_method = "predict_proba"
    _given = "proba"
    _calibration_attrs = (
        "calibration_scores_",
        "class_clusters_",
        "cluster_thresholds_",
        "_cluster_scores",
        "_n_classes",
    )

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        score="lac",
        n_clusters: int | str = "auto",
        frac_clustering: float = 0.5,
        quantile_grid: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
        min_class_samples: int | None = None,
        random_state=None,
        classes=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.score = score
        self._score = get_score(score)
        if n_clusters != "auto" and (not isinstance(n_clusters, (int, np.integer)) or int(n_clusters) < 1):
            raise ValueError("n_clusters must be 'auto' or a positive integer.")
        self.n_clusters = n_clusters if n_clusters == "auto" else int(n_clusters)
        fc = float(frac_clustering)
        if not (0.0 < fc < 1.0):
            raise ValueError("frac_clustering must lie strictly between 0 and 1.")
        self.frac_clustering = fc
        qg = np.asarray(quantile_grid, dtype=float).ravel()
        if qg.size == 0 or np.any(qg <= 0.0) or np.any(qg >= 1.0) or not np.all(np.isfinite(qg)):
            raise ValueError("quantile_grid must contain finite values strictly in (0, 1).")
        self.quantile_grid = quantile_grid
        self._qgrid = qg
        if min_class_samples is not None and int(min_class_samples) < 1:
            raise ValueError("min_class_samples must be a positive integer or None.")
        self.min_class_samples = None if min_class_samples is None else int(min_class_samples)
        self.random_state = random_state
        self.classes = classes
        self._rng = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )
        self._n_classes = None
        self.calibration_scores_ = None
        self.class_clusters_ = None
        self.cluster_thresholds_ = None
        self._cluster_scores = None
        self._cache: dict = {}

    @property
    def classes_(self):
        if self.classes is not None:
            return np.asarray(self.classes)
        if self.estimator is not None:
            return np.asarray(self.estimator.classes_)
        if self._n_classes is None:
            raise RuntimeError("Call calibrate() first.")
        return np.arange(self._n_classes)

    def _proba(self, X, proba) -> np.ndarray:
        P = self._output(X, proba)
        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] < 2:
            raise ValueError("Probabilities must have shape (n_samples, n_classes) with n_classes >= 2.")
        if self._n_classes is not None and P.shape[1] != self._n_classes:
            raise ValueError(f"Expected {self._n_classes} probability columns; got {P.shape[1]}.")
        if not np.all(np.isfinite(P)) or P.min() < -1e-12 or P.max() > 1.0 + 1e-12:
            raise ValueError("Probabilities must be finite and between 0 and 1.")
        if np.max(np.abs(P.sum(axis=1) - 1.0)) > 1e-4:
            raise ValueError("Each row of probabilities must sum to 1 (within 1e-4).")
        return P

    def _encode(self, y, K: int) -> np.ndarray:
        yv = np.asarray(y).ravel()
        labels = (
            np.asarray(self.classes)
            if self.classes is not None
            else (np.asarray(self.estimator.classes_) if self.estimator is not None else np.arange(K))
        )
        if labels.shape[0] != K:
            raise ValueError("Number of classes does not match probability columns.")
        idx_map = {lbl: j for j, lbl in enumerate(labels.tolist())}
        out = np.empty(yv.shape[0], dtype=np.int64)
        for i, v in enumerate(yv.tolist()):
            if v not in idx_map:
                raise ValueError(f"Label {v!r} not in classes {labels.tolist()}.")
            out[i] = idx_map[v]
        return out

    def calibrate(self, X=None, y=None, *, proba=None):
        """Learn class clusters on the first split and calibrate cluster
        thresholds on the disjoint second split."""
        if y is None:
            raise TypeError("calibrate() needs the true labels y.")
        P = self._proba(X, proba)
        n, K = P.shape
        y_idx = self._encode(y, K)
        if y_idx.shape[0] != n:
            raise ValueError("Predictions and y have different lengths.")
        if n < 2:
            raise ValueError("Need at least 2 calibration samples.")

        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        u = rng.random(n) if self._score.randomized else None
        all_scores = self._score.label_scores(P, y_idx, u)

        # Stratified-friendly random split into clustering vs calibration sets
        perm = rng.permutation(n)
        n_clust = max(1, min(n - 1, int(round(n * self.frac_clustering))))
        idx_cl, idx_cal = perm[:n_clust], perm[n_clust:]
        s_cl, y_cl = all_scores[idx_cl], y_idx[idx_cl]
        s_cal, y_cal = all_scores[idx_cal], y_idx[idx_cal]

        min_n = self.min_class_samples if self.min_class_samples is not None else max(4, math.ceil(0.5 / self.alpha))
        eligible = []
        embs = []
        for c in range(K):
            sc = s_cl[y_cl == c]
            if sc.size >= min_n:
                eligible.append(c)
                embs.append(np.quantile(sc, self._qgrid))

        class_clusters = np.full(K, -1, dtype=np.int64)
        if eligible:
            E = np.asarray(embs, dtype=float)
            # Standardize embedding columns safely
            sd = E.std(axis=0)
            E_std = np.where(sd > 1e-12, (E - E.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0), 0.0)
            n_el = len(eligible)
            if self.n_clusters == "auto":
                k_eff = max(1, min(n_el, int(round(math.sqrt(n_el)))))
            else:
                k_eff = max(1, min(int(self.n_clusters), n_el))
            cl_ids = _kmeans(E_std, k_eff, rng)
            for c, cid in zip(eligible, cl_ids.tolist()):
                class_clusters[c] = cid

        # Pool calibration scores per cluster; fallback cluster -1 uses all calibration scores
        cluster_scores: dict[int, np.ndarray] = {-1: s_cal}
        for cid in sorted(set(class_clusters.tolist())):
            if cid == -1:
                continue
            members = np.flatnonzero(class_clusters == cid)
            sc = s_cal[np.isin(y_cal, members)]
            cluster_scores[cid] = sc if sc.size > 0 else s_cal

        self._n_classes = K
        self._rng = rng
        self.calibration_scores_ = s_cal
        self.class_clusters_ = class_clusters
        self._cluster_scores = cluster_scores
        self._cache = {}
        self.cluster_thresholds_ = self._thresholds_for(self.alpha)
        return self

    def _thresholds_for(self, alpha: float) -> dict[int, float]:
        cached = self._cache.get(alpha)
        if cached is None:
            cached = {cid: conformal_quantile(sc, alpha) for cid, sc in self._cluster_scores.items()}
            self._cache[alpha] = cached
        return cached

    def predict_set(self, X=None, *, proba=None, alpha=None) -> np.ndarray:
        """Boolean prediction sets of shape ``(n, K)`` (or ``(n, K, A)`` for
        multiple alphas)."""
        if self._cluster_scores is None:
            raise RuntimeError("Call calibrate() before predict_set().")
        P = self._proba(X, proba)
        n, K = P.shape
        u = self._rng.random(n) if self._score.randomized else None
        S = self._score.scores(P, u)
        alphas, single = self._alphas(alpha)
        outs = []
        for a in alphas:
            th = self._thresholds_for(a)
            per_class = np.array([th[int(self.class_clusters_[c])] for c in range(K)], dtype=float)
            outs.append(S <= per_class[None, :])
        if single:
            return outs[0]
        return np.stack(outs, axis=-1)

    def predict(self, X=None, *, proba=None) -> np.ndarray:
        """Top-1 predicted class label."""
        P = self._proba(X, proba)
        return self.classes_[np.argmax(P, axis=1)]


def _l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return np.where(norms > 1e-12, X / np.where(norms > 1e-12, norms, 1.0), 0.0)


def _js_divergence_matrix(H: np.ndarray) -> np.ndarray:
    """Pairwise Jensen-Shannon divergence matrix (natural log) for rows of H."""
    H_safe = np.clip(H, 1e-15, 1.0)
    H_safe = H_safe / H_safe.sum(axis=1, keepdims=True)
    log_H = np.log(H_safe)
    M = 0.5 * (H_safe[:, None, :] + H_safe[None, :, :])
    log_M = np.log(np.clip(M, 1e-15, 1.0))
    kl_1 = np.sum(H_safe[:, None, :] * (log_H[:, None, :] - log_M), axis=2)
    kl_2 = np.sum(H_safe[None, :, :] * (log_H[None, :, :] - log_M), axis=2)
    js = 0.5 * (kl_1 + kl_2)
    return np.clip(js, 0.0, math.log(2.0))


class SUREConformalClassifier(_Conformal):
    """Support-Driven Calibration Sharing for Grouped Conformal Prediction
    under Extreme Data Scarcity (SURE-CP; Feng et al., AAAI 2027).

    In many-class classification with only 1--3 calibration examples per class,
    class-conditional (Mondrian) thresholds collapse to ``+inf``, while
    standard ``ClusteredConformalClassifier`` couples quantile-embedding
    estimation to the scarce calibration set itself.

    ``SUREConformalClassifier`` strictly decouples structural grouping from
    conformal calibration (Algorithm A.1 of Feng et al., 2027):

    1. On a separate **support set** ``(features_sup, y_sup)`` (or
       ``proba_sup`` when feature embeddings are not supplied), computes
       Dirichlet(1)-bootstrapped L2-normalized class prototypes, fusing
       direct prototype cosine affinity ``(1 + <p_i, p_j>) / 2`` with
       prototype-induced softmax-JS confusion affinity.
    2. Penalizes unstable edges via bootstrap std ``U_ij`` and within-class
       prototype dispersion ``v_y`` to obtain the structural reliability
       matrix ``A_sure``.
    3. Greedily merges classes maximizing mean cross-group reliability
       ``B(G_a, G_b)`` until every group contains enough calibration examples
       to meet the quantile-grid resolution constraint
       ``1 / (|S_m| + 1) <= resolution`` (``|S_m| >= ceil(1 / resolution - 1)``).
    4. Freezes the partition and computes exact ``conformal_quantile`` per
       group on the disjoint calibration set ``D_cal``, guaranteeing exact
       finite-sample **group-conditional coverage** ``>= 1 - alpha`` (and
       exact marginal coverage ``>= 1 - alpha``).

    Parameters
    ----------
    estimator : object or None, default=None
        Optional classifier with ``predict_proba`` and ``classes_``.
    alpha : float, default=0.1
        Default miscoverage level.
    score : {"lac", "aps", "raps", "saps"} or score object, default="lac"
        Classification nonconformity score.
    resolution : float or None, default=None
        Maximum tolerated quantile-grid step ``rho`` (Eq. 29). Defaults to
        ``min(0.05, alpha / 2)`` so every group has at least
        ``ceil(1 / resolution - 1)`` calibration samples and finite thresholds
        at ``alpha``.
    n_bootstrap : int, default=50
        Number of Dirichlet(1) bootstrap replicates ``R`` (Eq. 19-21).
    tau : float, default=0.1
        Softmax temperature for prototype-induced confusion profiles (Eq. 23).
    lambda_proto : float, default=0.5
        Fusion weight ``lambda_p`` on prototype affinity; confusion weight is
        ``1 - lambda_proto`` (Eq. 26).
    gamma_u : float, default=0.5
        Edge bootstrap-uncertainty penalty ``gamma_u`` (Eq. 28).
    gamma_v : float, default=0.25
        Within-class instability penalty ``gamma_v`` (Eq. 28).
    max_group_size : int or None, default=None
        Optional upper cap on the number of classes per group during merging.
    random_state : int, np.random.Generator or None, default=None
        Seed for Dirichlet bootstrap replicates and randomized scores.
    classes : array-like or None, default=None
        Explicit class labels when ``estimator=None``.

    Attributes
    ----------
    class_groups_ : ndarray of int, shape (K,)
        Frozen group ID assigned to each class ``0..K-1``.
    affinity_matrix_ : ndarray of shape (K, K)
        Structural reliability affinity matrix ``A_sure``.
    group_thresholds_ : dict[int, float]
        Split-conformal threshold per group at default ``alpha``.

    Reference
    ---------
    Feng, G., Zhang, J. Z., Long, Y., Chen, L., Xu, W. and Hu, P. (2027).
    SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal
    Prediction with Extremely Data-Scarce Classes. AAAI 2027. arXiv:2612.12149.
    """

    _model_method = "predict_proba"
    _given = "proba"
    _calibration_attrs = (
        "calibration_scores_",
        "class_groups_",
        "affinity_matrix_",
        "group_thresholds_",
        "_group_scores",
        "_n_classes",
    )

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        score="lac",
        resolution: float | None = None,
        n_bootstrap: int = 50,
        tau: float = 0.1,
        lambda_proto: float = 0.5,
        gamma_u: float = 0.5,
        gamma_v: float = 0.25,
        max_group_size: int | None = None,
        random_state=None,
        classes=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.score = score
        self._score = get_score(score)
        if resolution is not None:
            res = float(resolution)
            if not (0.0 < res < 1.0):
                raise ValueError("resolution must lie strictly in (0, 1).")
            self.resolution = res
        else:
            self.resolution = None
        if int(n_bootstrap) < 2:
            raise ValueError("n_bootstrap must be an integer >= 2.")
        self.n_bootstrap = int(n_bootstrap)
        if not (math.isfinite(float(tau)) and float(tau) > 0.0):
            raise ValueError("tau must be a positive finite float.")
        self.tau = float(tau)
        lp = float(lambda_proto)
        if not (0.0 <= lp <= 1.0):
            raise ValueError("lambda_proto must lie in [0, 1].")
        self.lambda_proto = lp
        self.gamma_u = float(gamma_u)
        self.gamma_v = float(gamma_v)
        if max_group_size is not None and int(max_group_size) < 1:
            raise ValueError("max_group_size must be a positive integer or None.")
        self.max_group_size = None if max_group_size is None else int(max_group_size)
        self.random_state = random_state
        self.classes = classes
        self.classes_ = None
        self.calibration_scores_ = None
        self.class_groups_ = None
        self.affinity_matrix_ = None
        self.group_thresholds_ = None
        self._group_scores = None
        self._n_classes = 0
        self._cache: dict[float, dict[int, float]] = {}

    def get_params(self, deep: bool = False):
        return {
            "estimator": self.estimator,
            "alpha": self.alpha,
            "score": self.score,
            "resolution": self.resolution,
            "n_bootstrap": self.n_bootstrap,
            "tau": self.tau,
            "lambda_proto": self.lambda_proto,
            "gamma_u": self.gamma_u,
            "gamma_v": self.gamma_v,
            "max_group_size": self.max_group_size,
            "random_state": self.random_state,
            "classes": self.classes,
        }

    def _proba(self, X, proba):
        if proba is not None:
            if X is not None:
                raise TypeError("Pass X or proba=, not both.")
            P = np.asarray(proba, dtype=float)
        elif X is not None:
            if self.estimator is None:
                raise TypeError("Pass proba= or supply an estimator with predict_proba().")
            P = np.asarray(self.estimator.predict_proba(X), dtype=float)
        else:
            raise TypeError("Pass X or proba=.")
        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] < 2:
            raise ValueError(f"Expected 2-D probability array with >= 2 classes, got {P.shape}.")
        if not np.all(np.isfinite(P)):
            raise ValueError("Probabilities must be finite.")
        return P

    def _encode_y(self, y, K: int) -> np.ndarray:
        yv = np.asarray(y).ravel()
        if self.classes is not None:
            cls = np.asarray(self.classes)
        elif self.estimator is not None and hasattr(self.estimator, "classes_"):
            cls = np.asarray(self.estimator.classes_)
        else:
            cls = np.arange(K)
        if cls.shape[0] != K:
            raise ValueError(f"classes has {cls.shape[0]} entries but probability matrix has {K} columns.")
        self.classes_ = cls
        lookup = {c.item() if hasattr(c, "item") else c: i for i, c in enumerate(cls)}
        idx = np.empty(yv.shape[0], dtype=np.int64)
        for i, val in enumerate(yv):
            key = val.item() if hasattr(val, "item") else val
            if key not in lookup:
                raise ValueError(f"Label {key!r} is not in classes.")
            idx[i] = lookup[key]
        return idx

    def _compute_sure_affinity(self, Z_sup: np.ndarray, y_sup_idx: np.ndarray, K: int,
                               rng: np.random.Generator) -> np.ndarray:
        """Compute structural reliability matrix A_sure (Eq. 19-28)."""
        Z = _l2_normalize_rows(np.asarray(Z_sup, dtype=float))
        d = Z.shape[1]

        class_feats: list[np.ndarray] = []
        prototypes = np.zeros((K, d), dtype=float)
        instability = np.ones(K, dtype=float)
        has_sup = np.zeros(K, dtype=bool)
        for c in range(K):
            Zc = Z[y_sup_idx == c]
            class_feats.append(Zc)
            if Zc.shape[0] > 0:
                has_sup[c] = True
                p_c = Zc.mean(axis=0)
                nrm = float(np.linalg.norm(p_c))
                p_c = p_c / nrm if nrm > 1e-12 else p_c
                prototypes[c] = p_c
                # Within-class instability v_y = mean(1 - <z, p_y>) (Eq. 27)
                instability[c] = float(np.mean(1.0 - Zc @ p_c))

        # Dirichlet(1) bootstrap replicates (Eq. 19-26)
        R = self.n_bootstrap
        A_sum = np.zeros((K, K), dtype=float)
        A_sq = np.zeros((K, K), dtype=float)
        inv_ln2 = 1.0 / math.log(2.0)

        for _ in range(R):
            P_boot = np.zeros((K, d), dtype=float)
            for c in range(K):
                Zc = class_feats[c]
                if Zc.shape[0] == 0:
                    continue
                if Zc.shape[0] == 1:
                    P_boot[c] = Zc[0]
                else:
                    # Dirichlet(1) = normalized Exp(1) draws (pure NumPy)
                    w = rng.exponential(1.0, size=Zc.shape[0])
                    w /= float(w.sum())
                    pb = w @ Zc
                    nrm = float(np.linalg.norm(pb))
                    P_boot[c] = pb / nrm if nrm > 1e-12 else pb

            # Prototype affinity (Eq. 22)
            sim = np.clip(P_boot @ P_boot.T, -1.0, 1.0)
            A_proto = 0.5 * (1.0 + sim)

            # Prototype-induced confusion profile & JS affinity (Eq. 23-25)
            logits = sim / self.tau
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            H = exp_l / exp_l.sum(axis=1, keepdims=True)
            js = _js_divergence_matrix(H)
            A_conf = 1.0 - js * inv_ln2

            A_r = self.lambda_proto * A_proto + (1.0 - self.lambda_proto) * A_conf
            A_sum += A_r
            A_sq += A_r * A_r

        A_mean = A_sum / R
        var = np.maximum((A_sq - R * (A_mean * A_mean)) / max(R - 1, 1), 0.0)
        U = np.sqrt(var)

        V_pair = 0.5 * (instability[:, None] + instability[None, :])
        A_sure = np.clip(A_mean - self.gamma_u * U - self.gamma_v * V_pair, 0.0, 1.0)
        np.fill_diagonal(A_sure, 1.0)
        return A_sure

    def _greedy_merge(
        self,
        A_sure: np.ndarray,
        cal_counts: np.ndarray,
        min_cal_per_group: int,
    ) -> np.ndarray:
        """Calibration-feasible greedy group merging (Eq. 30-34)."""
        K = A_sure.shape[0]
        groups: list[list[int]] = [[c] for c in range(K)]
        g_counts: list[int] = [int(cal_counts[c]) for c in range(K)]
        max_sz = self.max_group_size if self.max_group_size is not None else K

        while len(groups) > 1 and min(g_counts) < min_cal_per_group:
            best_score = -math.inf
            best_pair: tuple[int, int] | None = None
            m = len(groups)
            for a in range(m):
                for b in range(a + 1, m):
                    # Eligible iff at least one group is undersized (Eq. 32)
                    if g_counts[a] >= min_cal_per_group and g_counts[b] >= min_cal_per_group:
                        continue
                    if len(groups[a]) + len(groups[b]) > max_sz:
                        continue
                    sub = A_sure[np.ix_(groups[a], groups[b])]
                    score = float(sub.mean())
                    if score > best_score:
                        best_score = score
                        best_pair = (a, b)
            if best_pair is None:
                # Relax max_group_size only if no eligible pair remains
                for a in range(m):
                    for b in range(a + 1, m):
                        if g_counts[a] >= min_cal_per_group and g_counts[b] >= min_cal_per_group:
                            continue
                        sub = A_sure[np.ix_(groups[a], groups[b])]
                        score = float(sub.mean())
                        if score > best_score:
                            best_score = score
                            best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            groups[a] = groups[a] + groups[b]
            g_counts[a] = g_counts[a] + g_counts[b]
            del groups[b]
            del g_counts[b]

        class_groups = np.empty(K, dtype=np.int64)
        for gid, members in enumerate(groups):
            for c in members:
                class_groups[c] = gid
        return class_groups

    def calibrate(
        self,
        X=None,
        y=None,
        *,
        proba=None,
        X_sup=None,
        y_sup=None,
        features_sup=None,
        proba_sup=None,
        support_frac: float = 0.5,
    ) -> "SUREConformalClassifier":
        """Learn calibration-sharing groups on the disjoint support set and
        calibrate exact per-group split-conformal thresholds on ``D_cal``.

        Provide explicit disjoint support data via ``(features_sup, y_sup)``,
        ``(proba_sup, y_sup)``, or ``(X_sup, y_sup)``. If omitted, a
        class-stratified split of the provided calibration set (fraction
        ``support_frac``) is used so the grouping remains strictly disjoint
        from calibration scores.
        """
        P_cal = self._proba(X, proba)
        if y is None:
            raise TypeError("y is required for calibrate().")
        n_cal, K = P_cal.shape
        y_cal_idx = self._encode_y(y, K)
        if y_cal_idx.shape[0] != n_cal:
            raise ValueError("y length must match calibration samples.")

        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )

        # Resolve disjoint support features (Algorithm A.1)
        if any(v is not None for v in (features_sup, proba_sup, X_sup)):
            if y_sup is None:
                raise TypeError("y_sup is required when supplying support data.")
            y_sup_idx = self._encode_y(y_sup, K)
            if features_sup is not None:
                Z_sup = np.asarray(features_sup, dtype=float)
            elif proba_sup is not None:
                Z_sup = np.asarray(proba_sup, dtype=float)
            else:
                Z_sup = self._proba(X_sup, None)
            if Z_sup.ndim != 2 or Z_sup.shape[0] != y_sup_idx.shape[0]:
                raise ValueError("Support features must be 2-D and match y_sup length.")
            if not np.all(np.isfinite(Z_sup)):
                raise ValueError("Support features must be finite.")
        else:
            sf = float(support_frac)
            if not (0.0 < sf < 1.0):
                raise ValueError("support_frac must lie strictly in (0, 1).")
            sup_mask = np.zeros(n_cal, dtype=bool)
            for c in range(K):
                idx_c = np.flatnonzero(y_cal_idx == c)
                if idx_c.size >= 2:
                    n_s = max(1, min(idx_c.size - 1, int(round(sf * idx_c.size))))
                    chosen = rng.choice(idx_c, size=n_s, replace=False)
                    sup_mask[chosen] = True
            if not np.any(sup_mask) or np.all(sup_mask):
                perm = rng.permutation(n_cal)
                n_s = max(1, min(n_cal - 1, int(round(sf * n_cal))))
                sup_mask = np.zeros(n_cal, dtype=bool)
                sup_mask[perm[:n_s]] = True
            Z_sup = P_cal[sup_mask]
            y_sup_idx = y_cal_idx[sup_mask]
            P_cal = P_cal[~sup_mask]
            y_cal_idx = y_cal_idx[~sup_mask]
            n_cal = P_cal.shape[0]

        A_sure = self._compute_sure_affinity(Z_sup, y_sup_idx, K, rng)
        cal_counts = np.bincount(y_cal_idx, minlength=K)

        rho = self.resolution if self.resolution is not None else min(0.05, 0.5 * self.alpha)
        min_cal_per_group = min(max(1, int(math.ceil(1.0 / rho - 1.0))), n_cal)
        class_groups = self._greedy_merge(A_sure, cal_counts, min_cal_per_group)

        # Compute calibration nonconformity scores strictly AFTER freezing partition
        u = rng.random(n_cal) if self._score.randomized else None
        cal_scores = self._score.scores(P_cal, u)[np.arange(n_cal), y_cal_idx]

        group_scores: dict[int, np.ndarray] = {}
        for gid in sorted(set(class_groups.tolist())):
            members = np.flatnonzero(class_groups == gid)
            sc = cal_scores[np.isin(y_cal_idx, members)]
            group_scores[gid] = sc if sc.size > 0 else cal_scores

        self._n_classes = K
        self._rng = rng
        self.calibration_scores_ = cal_scores
        self.class_groups_ = class_groups
        self.affinity_matrix_ = A_sure
        self._group_scores = group_scores
        self._cache = {}
        self.group_thresholds_ = self._thresholds_for(self.alpha)
        return self

    def _thresholds_for(self, alpha: float) -> dict[int, float]:
        cached = self._cache.get(alpha)
        if cached is None:
            cached = {gid: conformal_quantile(sc, alpha) for gid, sc in self._group_scores.items()}
            self._cache[alpha] = cached
        return cached

    def predict_set(self, X=None, *, proba=None, alpha=None) -> np.ndarray:
        """Boolean prediction sets of shape ``(n, K)`` (or ``(n, K, A)`` for
        multiple alphas)."""
        if self._group_scores is None:
            raise RuntimeError("Call calibrate() before predict_set().")
        P = self._proba(X, proba)
        n, K = P.shape
        u = self._rng.random(n) if self._score.randomized else None
        S = self._score.scores(P, u)
        alphas, single = self._alphas(alpha)
        outs = []
        for a in alphas:
            th = self._thresholds_for(a)
            per_class = np.array([th[int(self.class_groups_[c])] for c in range(K)], dtype=float)
            outs.append(S <= per_class[None, :])
        return outs[0] if single else np.stack(outs, axis=-1)

    def predict(self, X=None, *, proba=None) -> np.ndarray:
        """Top-1 predicted class label."""
        P = self._proba(X, proba)
        return self.classes_[np.argmax(P, axis=1)]
