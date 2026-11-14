"""TS-DLS lower layer: damped least squares, no constraints beyond a velocity clip."""
import numpy as np


def dls(jac: np.ndarray, v: np.ndarray, lam: float) -> np.ndarray:
    """qd = J^T (J J^T + lam I)^-1 v, the minimiser of ||J qd - v||^2 + lam ||qd||^2."""
    return jac.T @ np.linalg.solve(jac @ jac.T + lam * np.eye(jac.shape[0]), v)
