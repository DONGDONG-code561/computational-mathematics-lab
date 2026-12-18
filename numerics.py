"""Dense educational algorithms for real matrices and scalar functions."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


def _matrix(values):
    a = np.asarray(values)
    if a.ndim != 2 or min(a.shape) == 0 or np.iscomplexobj(a):
        raise ValueError("expected a nonempty real matrix")
    a = a.astype(float, copy=True)
    if not np.isfinite(a).all():
        raise ValueError("matrix entries must be finite")
    return a


def _square(values, *, symmetric=False):
    a = _matrix(values)
    if a.shape[0] != a.shape[1]:
        raise ValueError("expected a square matrix")
    if symmetric:
        scale = np.max(np.abs(a))
        if scale and np.max(np.abs(a / scale - a.T / scale)) > 1e-12:
            raise ValueError("expected a symmetric matrix")
    return a


def _validate_iteration(tol, max_iter):
    if not isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")


def gram_schmidt(values, *, modified=False):
    """Compute thin QR using classical or modified Gram–Schmidt."""
    a = _matrix(values)
    m, n = a.shape
    if m < n:
        raise ValueError("expected at least as many rows as columns")
    q = np.zeros((m, n))
    r = np.zeros((n, n))
    threshold = np.finfo(float).eps * max(m, n) * np.linalg.norm(a, ord="fro")
    for j in range(n):
        column = a[:, j]
        v = column.copy()
        if modified:
            for i in range(j):
                r[i, j] = q[:, i] @ v
                v -= r[i, j] * q[:, i]
        else:
            r[:j, j] = q[:, :j].T @ column
            v -= q[:, :j] @ r[:j, j]
        r[j, j] = np.linalg.norm(v)
        if r[j, j] <= threshold:
            raise np.linalg.LinAlgError("columns are numerically dependent")
        q[:, j] = v / r[j, j]
    return q, r


def hessenberg(values):
    """Return H and Q such that H = Q.T @ A @ Q, using reflectors."""
    h = _square(values)
    n = h.shape[0]
    q = np.eye(n)
    for k in range(n - 2):
        x = h[k + 1 :, k].copy()
        if not np.any(x[1:]):
            continue
        v = x / np.linalg.norm(x)
        v[0] += np.copysign(1.0, v[0])
        v /= np.linalg.norm(v)
        h[k + 1 :, k:] -= 2 * np.outer(v, v @ h[k + 1 :, k:])
        h[:, k + 1 :] -= 2 * np.outer(h[:, k + 1 :] @ v, v)
        h[k + 2 :, k] = 0
        q[:, k + 1 :] -= 2 * np.outer(q[:, k + 1 :] @ v, v)
    return h, q


@dataclass
class PowerResult:
    eigenvalue: float
    eigenvector: np.ndarray
    residuals: np.ndarray
    converged: bool


def power_iteration(values, start, *, tol=1e-10, max_iter=1000):
    """Estimate an eigenpair of a real symmetric matrix."""
    a = _square(values, symmetric=True)
    _validate_iteration(tol, max_iter)
    v = np.asarray(start)
    if v.shape != (a.shape[0],) or np.iscomplexobj(v) or not np.isfinite(v).all():
        raise ValueError("expected a finite real start vector matching the matrix")
    norm = np.linalg.norm(v)
    if norm == 0 or not isfinite(norm):
        raise ValueError("start vector must have a finite nonzero norm")
    v = v / norm
    target = tol * max(np.linalg.norm(a, ord="fro"), np.finfo(float).tiny)
    residuals = []
    for iteration in range(max_iter + 1):
        av = a @ v
        eigenvalue = float(v @ av)
        residual = np.linalg.norm(av - eigenvalue * v)
        residuals.append(residual)
        if residual <= target or iteration == max_iter:
            break
        v = av / np.linalg.norm(av)
    return PowerResult(eigenvalue, v, np.array(residuals), bool(residual <= target))


@dataclass
class QRResult:
    eigenvalues: np.ndarray
    iterations: int
    converged: bool


def qr_eigenvalues(values, *, shifted=False, tol=1e-12, max_iter=2000):
    """Estimate all eigenvalues of a real symmetric matrix by explicit dense QR."""
    a = _square(values, symmetric=True)
    _validate_iteration(tol, max_iter)
    a = (a + a.T) / 2
    target = tol * max(np.linalg.norm(a, ord="fro"), np.finfo(float).tiny)
    active = a.shape[0]
    iterations = 0
    while active > 1:
        if np.linalg.norm(a[active - 1, : active - 1]) <= target:
            active -= 1
            continue
        if iterations == max_iter:
            break
        block = a[:active, :active]
        mu = 0.0
        if shifted:
            pair = np.linalg.eigvalsh(block[-2:, -2:])
            mu = pair[np.argmin(np.abs(pair - block[-1, -1]))]
        identity = np.eye(active)
        q, r = np.linalg.qr(block - mu * identity)
        updated = r @ q + mu * identity
        block[:] = (updated + updated.T) / 2
        iterations += 1
    return QRResult(np.sort(a.diagonal()), iterations, active == 1)


@dataclass
class NewtonResult:
    root: float
    residuals: np.ndarray
    status: str

    @property
    def converged(self):
        return self.status == "converged"


def newton(function, derivative, x0, *, tol=1e-12, max_iter=100):
    """Track absolute residuals and report common reasons for stopping."""
    _validate_iteration(tol, max_iter)
    x = float(x0)
    if not isfinite(x):
        raise ValueError("x0 must be finite")
    residuals = []
    status = "iteration limit"
    for iteration in range(max_iter + 1):
        fx = float(function(x))
        if not isfinite(fx):
            status = "nonfinite function value"
            break
        residuals.append(abs(fx))
        if abs(fx) <= tol:
            status = "converged"
            break
        if iteration == max_iter:
            break
        slope = float(derivative(x))
        if slope == 0 or not isfinite(slope):
            status = "zero or nonfinite derivative"
            break
        x_next = x - fx / slope
        if not isfinite(x_next):
            status = "nonfinite step"
            break
        if x_next == x:
            status = "stagnation"
            break
        x = x_next
    return NewtonResult(x, np.array(residuals), status)
