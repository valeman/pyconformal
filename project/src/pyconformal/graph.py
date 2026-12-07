"""Graph conformal prediction for semi-supervised node classification:
DAPS (Zargarbashi, Akhondzadeh & Bojchevski, ICML 2023) and CF-GNN
(Huang, Jin, Candès & Leskovec, NeurIPS 2023).

In transductive node classification on a fixed graph ``G = (V, E)``, calibration
and test nodes are exchangeable under random node splits. Neighborhood smoothing
of either the nonconformity scores (``method="daps"``) or node probabilities
(``method="cfgnn"``) exploits graph homophily to produce much tighter prediction
sets while preserving **exact finite-sample marginal coverage >= 1 - alpha** —
with **NumPy as the only required dependency** (optional Numba sparse edge-list
message passing; no PyTorch Geometric or SciPy required).

References
----------
Zargarbashi, Akhondzadeh and Bojchevski (2023). Conformal prediction sets for
graph neural networks. ICML 2023. arXiv:2307.01915.

Huang, Jin, Candès and Leskovec (2023). Uncertainty quantification over graph
with conformalized graph neural networks. NeurIPS 2023. arXiv:2305.14535.
"""

from __future__ import annotations

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.scores import get_score

__all__ = ["GraphConformalClassifier"]


try:  # pragma: no cover - exercised when numba is installed
    from numba import njit

    @njit(cache=True)
    def _diffuse_nb(src, dst, deg_inv, X0, lam, n_hops):
        n, K = X0.shape
        E = src.shape[0]
        cur = X0.copy()
        nxt = np.empty_like(cur)
        one_minus = 1.0 - lam
        for _ in range(n_hops):
            agg = np.zeros((n, K), dtype=np.float64)
            for e in range(E):
                u = src[e]
                v = dst[e]
                for k in range(K):
                    agg[v, k] += cur[u, k]
            for i in range(n):
                di = deg_inv[i]
                if di > 0.0:
                    for k in range(K):
                        nxt[i, k] = one_minus * X0[i, k] + lam * (agg[i, k] * di)
                else:
                    for k in range(K):
                        nxt[i, k] = X0[i, k]
            cur, nxt = nxt, cur
        return cur

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - numpy-only fallback
    _HAVE_NUMBA = False


def _parse_edges(edges, n_nodes: int, undirected: bool) -> tuple[np.ndarray, np.ndarray]:
    """Accept ``(2, E)`` edge_index, ``(E, 2)`` edge pairs, or ``(N, N)`` adjacency."""
    arr = np.asarray(edges)
    if arr.ndim != 2:
        raise ValueError("edge_index / adjacency must be a 2-D array.")
    if arr.shape == (n_nodes, n_nodes) and (arr.dtype == bool or np.all((arr == 0) | (arr == 1)) or n_nodes != 2):
        # Treat square (N, N) matrix as adjacency unless it is clearly a (2, E) edge_index with E == 2
        if not (arr.shape[0] == 2 and n_nodes == 2 and np.max(arr) < 2):
            src, dst = np.nonzero(arr)
            src = src.astype(np.int64)
            dst = dst.astype(np.int64)
        else:
            src, dst = arr[0].astype(np.int64), arr[1].astype(np.int64)
    elif arr.shape[0] == 2:
        src = arr[0].astype(np.int64)
        dst = arr[1].astype(np.int64)
    elif arr.shape[1] == 2:
        src = arr[:, 0].astype(np.int64)
        dst = arr[:, 1].astype(np.int64)
    else:
        raise ValueError(
            f"edge_index must have shape (2, E), (E, 2), or ({n_nodes}, {n_nodes}), got {arr.shape}."
        )
    if src.size > 0 and (int(src.min()) < 0 or int(src.max()) >= n_nodes or int(dst.min()) < 0 or int(dst.max()) >= n_nodes):
        raise ValueError(f"Edge indices must lie in [0, {n_nodes - 1}].")
    if undirected and src.size > 0:
        # Symmetrize without duplicating already-symmetric directed pairs
        s_all = np.concatenate([src, dst])
        d_all = np.concatenate([dst, src])
        # Drop self-loops so neighborhood average reflects actual neighbors
        keep = s_all != d_all
        s_all, d_all = s_all[keep], d_all[keep]
        if s_all.size > 0:
            keys = s_all * n_nodes + d_all
            _, uniq_idx = np.unique(keys, return_index=True)
            src, dst = s_all[uniq_idx], d_all[uniq_idx]
        else:
            src, dst = s_all, d_all
    elif src.size > 0:
        keep = src != dst
        src, dst = src[keep], dst[keep]
    return np.ascontiguousarray(src, dtype=np.int64), np.ascontiguousarray(dst, dtype=np.int64)


def _diffuse(X0: np.ndarray, src: np.ndarray, dst: np.ndarray, lam: float, n_hops: int) -> np.ndarray:
    """Personalized PageRank / neighborhood diffusion:
    ``X^{(t)} = (1 - lam) * X0 + lam * D^{-1} A X^{(t-1)}``."""
    X0 = np.ascontiguousarray(X0, dtype=np.float64)
    n, K = X0.shape
    if lam == 0.0 or n_hops == 0 or src.size == 0:
        return X0.copy()
    deg = np.bincount(dst, minlength=n).astype(np.float64)
    deg_inv = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
    if _HAVE_NUMBA:
        return _diffuse_nb(src, dst, deg_inv, X0, float(lam), int(n_hops))
    cur = X0.copy()
    has_nb = deg > 0.0
    for _ in range(int(n_hops)):
        agg = np.zeros((n, K), dtype=np.float64)
        np.add.at(agg, dst, cur[src])
        cur = np.where(has_nb[:, None], (1.0 - lam) * X0 + lam * (agg * deg_inv[:, None]), X0)
    return cur


class GraphConformalClassifier(_Conformal):
    """Transductive Graph Conformal Prediction for node classification:
    **DAPS** (Zargarbashi et al., ICML 2023) and **CF-GNN** (Huang et al.,
    NeurIPS 2023).

    Smooths either node nonconformity scores (``method="daps"``) or node
    predicted probabilities (``method="cfgnn"``) across graph neighborhoods
    before calibrating on the held-out calibration nodes ``cal_idx``. Under
    random transductive node splits, preserves **exact finite-sample marginal
    coverage >= 1 - alpha** while shrinking prediction sets on homophilic graphs.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level (0.1 gives 90% prediction sets).
    method : {"daps", "cfgnn"}, default="daps"
        ``"daps"`` diffuses the ``(N, K)`` nonconformity score matrix across
        neighborhoods (Zargarbashi et al., ICML 2023); ``"cfgnn"`` diffuses
        the ``(N, K)`` probability matrix before computing nonconformity scores
        (Huang et al., NeurIPS 2023).
    score : {"lac", "aps", "raps", "saps", "socop"} or score object, default="aps"
        Base classification nonconformity score.
    lam : float, default=0.5
        Neighborhood diffusion weight in ``[0, 1]`` (``0.0`` recovers plain
        split conformal prediction).
    n_hops : int, default=1
        Number of diffusion / message-passing hops (``>= 0``).
    undirected : bool, default=True
        Symmetrize directed edge lists before computing neighborhood averages.
    random_state : int, np.random.Generator or None, default=None
        Seed for randomized base scores (APS, RAPS, SAPS).
    classes : array-like or None, default=None
        Explicit class labels matching probability columns.
    """

    _calibration_attrs = ("calibration_scores_", "_node_scores", "classes_", "_n_nodes")

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        method: str = "daps",
        score="aps",
        lam: float = 0.5,
        n_hops: int = 1,
        undirected: bool = True,
        random_state=None,
        classes=None,
    ):
        self.alpha = _check_alpha(alpha)
        if method not in ("daps", "cfgnn"):
            raise ValueError("method must be 'daps' or 'cfgnn'.")
        self.method = method
        self.score = score
        self._score = get_score(score)
        lv = float(lam)
        if not (0.0 <= lv <= 1.0):
            raise ValueError("lam must lie in [0, 1].")
        self.lam = lv
        nh = int(n_hops)
        if nh < 0:
            raise ValueError("n_hops must be >= 0.")
        self.n_hops = nh
        self.undirected = bool(undirected)
        self.random_state = random_state
        self.classes = classes

        self.calibration_scores_ = None
        self._node_scores = None
        self.classes_ = None
        self._n_nodes = None

    def calibrate(self, *, proba, edge_index, cal_idx, y_cal):
        """Calibrate graph conformal scores on all graph nodes using labels on
        ``cal_idx``.

        Parameters
        ----------
        proba : array-like of shape (N, K)
            Predicted class probabilities for **all** ``N`` nodes in the graph.
        edge_index : array-like of shape (2, E), (E, 2), or (N, N)
            Graph edge list or adjacency matrix.
        cal_idx : array-like of int, shape (n_cal,)
            Node indices belonging to the calibration split.
        y_cal : array-like of shape (n_cal,)
            True class labels for the calibration nodes.
        """
        P = np.asarray(proba, dtype=np.float64)
        if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 2 or not np.all(np.isfinite(P)):
            raise ValueError("proba must be a finite 2-D array of shape (N, K) with N >= 2, K >= 2.")
        n_nodes, K = P.shape
        cidx = np.asarray(cal_idx, dtype=np.int64).ravel()
        yc = np.asarray(y_cal).ravel()
        if cidx.size == 0 or cidx.size != yc.size:
            raise ValueError("cal_idx and y_cal must be non-empty arrays of the same length.")
        if int(cidx.min()) < 0 or int(cidx.max()) >= n_nodes:
            raise ValueError(f"cal_idx must lie in [0, {n_nodes - 1}].")

        classes = np.arange(K) if self.classes is None else np.asarray(self.classes)
        if classes.size != K:
            raise ValueError("classes length must match proba.shape[1].")
        cols = np.searchsorted(classes, yc)
        if np.any(cols >= K) or not np.array_equal(classes[cols], yc):
            # Handle unsorted classes
            cmap = {c: i for i, c in enumerate(classes)}
            try:
                cols = np.array([cmap[v] for v in yc], dtype=np.int64)
            except KeyError as err:
                raise ValueError(f"Label {err.args[0]!r} not in classes.") from err

        src, dst = _parse_edges(edge_index, n_nodes, self.undirected)
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        u = rng.random(n_nodes) if getattr(self._score, "randomized", False) else None

        if self.method == "daps":
            S0 = self._score.scores(P, u)
            S = _diffuse(S0, src, dst, self.lam, self.n_hops)
        else:
            P_diff = _diffuse(P, src, dst, self.lam, self.n_hops)
            row_sum = P_diff.sum(axis=1, keepdims=True)
            P_diff = np.where(row_sum > 1e-12, P_diff / np.maximum(row_sum, 1e-12), P)
            S = self._score.scores(P_diff, u)

        self._node_scores = S
        self.calibration_scores_ = S[cidx, cols]
        self.classes_ = classes
        self._n_nodes = n_nodes
        return self

    def threshold(self, alpha: float | None = None) -> float:
        """Conformal quantile of calibration node scores."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() first.")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        return conformal_quantile(self.calibration_scores_, a, allow_inf=True)

    def predict_set(self, test_idx=None, *, alpha=None) -> np.ndarray:
        """Boolean prediction sets for ``test_idx`` (or all ``N`` nodes when
        ``test_idx=None``), shape ``(n_test, K)`` or ``(n_test, K, A)``."""
        if self._node_scores is None:
            raise RuntimeError("Call calibrate() first.")
        S = self._node_scores if test_idx is None else self._node_scores[np.asarray(test_idx, dtype=np.int64).ravel()]
        alphas, single = self._alphas(alpha)
        qs = [self.threshold(a) for a in alphas]
        if single:
            return S <= qs[0]
        return np.stack([S <= q for q in qs], axis=-1)
