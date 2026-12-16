"""Array-based OLS, WLS and GLS. The user supplies any intercept."""
import numpy as np

from . import families
from ._common import array, covariance, decompose, matrix, vector
from ._results import RegressionResults


class OLS:
    """Ordinary least squares on a full-column-rank design."""
    def __init__(self, endog, exog):
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)
        self.family = families.Gaussian()

    def _whiten(self):
        return self.exog, self.endog

    def fit(self, cov_type="nonrobust", cov_kwds=None, use_t=None):
        x, y = self._whiten()
        u, scaled = decompose(x)
        params = scaled @ (u.T @ y)
        residuals = y - x @ params
        scale = residuals @ residuals / (len(y) - len(params))
        cov = covariance(u, scaled, residuals, scale, cov_type, cov_kwds)
        df_resid_cov = None
        if cov_type == "cluster":
            df_resid_cov = int(np.unique(np.asarray(cov_kwds["groups"])).size) - 1
        return RegressionResults(
            self, params, cov, scale, cov_type,
            cov_type == "nonrobust" if use_t is None else use_t, 1,
            cov_kwds=cov_kwds, df_resid_cov=df_resid_cov,
        )


class WLS(OLS):
    """Weights are proportional to inverse observation variance."""
    def __init__(self, endog, exog, weights=1.):
        super().__init__(endog, exog)
        w = array(weights, "weights")
        self.weights = np.full(len(self.endog), float(w)) if w.ndim == 0 else vector(w, len(self.endog), "weights").copy()
        if np.any(self.weights <= 0):
            raise ValueError("Weights must be strictly positive")

    def _whiten(self):
        root = np.sqrt(self.weights)
        return self.exog * root[:, None], self.endog * root


class GLS(OLS):
    """Generalized least squares with a scalar, diagonal or full covariance."""
    def __init__(self, endog, exog, sigma=None):
        super().__init__(endog, exog)
        n = len(self.endog)
        s = array(1. if sigma is None else sigma, "sigma")
        if s.ndim == 0:
            s = np.full(n, float(s))
        if s.shape == (n,):
            if np.any(s <= 0):
                raise ValueError("Diagonal variances must be positive")
            self._root = np.sqrt(s)
        elif s.shape == (n, n) and np.allclose(s, s.T, rtol=1e-12, atol=1e-14):
            self._root = np.linalg.cholesky(s)
        else:
            raise ValueError("sigma must be a scalar, variance vector or symmetric matrix")

    def _whiten(self):
        if self._root.ndim == 1:
            return self.exog / self._root[:, None], self.endog / self._root
        both = np.linalg.solve(self._root, np.column_stack((self.exog, self.endog)))
        return both[:, :-1], both[:, -1]
