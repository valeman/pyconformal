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

__all__ = ["ClusteredConformalClassifier"]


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
