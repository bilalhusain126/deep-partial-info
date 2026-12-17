"""
The execution problem with an Ornstein–Uhlenbeck factor,

    dA_t = −κ A_t dt + η_A dB_t,   A_0 ~ N(0, Σ_0),

with B a d-dimensional Brownian motion independent of W. The filter is the Kalman–Bucy filter

    dÂ_t = −κ Â_t dt + Σ_t (η η⊤)⁻¹ (dF_t − Â_t dt),   Â_0 = 0,
    Σ̇_t = −κ Σ_t − Σ_t κ⊤ + η_A η_A⊤ − Σ_t (η η⊤)⁻¹ Σ_t.

The function R(t) = h(t)⁻¹ ∫_t^T h(u) e^{−κ (u − t)} du, with h(t) = 2a Γ⁻¹ + (T − t) I, solves

    Ṙ(t) = −I − P(t) (2a)⁻¹ R(t) + R(t) κ,   R(T) = 0.

Shapes: B is the number of paths, n the number of simulated paths, N the number of time steps and d
the number of assets.
"""

from dataclasses import dataclass

import numpy as np
import torch

from ..simulator import Simulator
from .model import ClosedForm, Parameters


@dataclass(kw_only=True)
class OUParameters(Parameters):
    """
    Parameters of the execution problem with an Ornstein–Uhlenbeck factor.

    Matrices are d × d. Unset fields take the values of the paper.
    """

    kappa: np.ndarray = None      # mean reversion κ, default 1 on the diagonal and 0.3 on the first off-diagonals
    eta_A: np.ndarray = None      # factor volatility η_A, default 0.5 (I + 0.2 on the first subdiagonal)
    Sigma0: np.ndarray = None     # covariance Σ_0 of A_0, default 0.125 I

    def __post_init__(self):
        """Set the defaults of the unset fields."""
        super().__post_init__()
        I = np.eye(self.d)
        if self.kappa is None:  self.kappa = I + 0.3 * (np.eye(self.d, k=1) + np.eye(self.d, k=-1))
        if self.eta_A is None:  self.eta_A = 0.5 * (I + 0.2 * np.eye(self.d, k=-1))
        if self.Sigma0 is None: self.Sigma0 = 0.125 * I


class OUSimulator(Simulator):
    """Simulator of (A, F) by the Euler–Maruyama scheme."""

    def __init__(self, params: OUParameters, N: int = 100, *, seed: int):
        """
        Initialize the simulator.

        Args:
            params (OUParameters): Parameters.
            N (int): Number of time steps. Default 100.
            seed (int): Seed of the random number generators.
        """
        super().__init__(params.T, N, seed)
        self.params, self.d = params, params.d
        self.Ahat0, self.eta = np.zeros(params.d), params.eta

    def _simulate(self, n: int, sampler):
        """Simulate n paths of (A, ΔF) by the Euler–Maruyama scheme."""
        params, N, dt, d = self.params, self.N, self.dt, self.d
        kappa, eta, eta_A = sampler.tensor(params.kappa), sampler.tensor(params.eta), sampler.tensor(params.eta_A)
        A = torch.empty(n, N + 1, d, dtype=sampler.dtype, device=sampler.device)
        dF = torch.empty(n, N, d, dtype=sampler.dtype, device=sampler.device)
        A[:, 0] = sampler.normal(n, d) @ sampler.tensor(np.linalg.cholesky(params.Sigma0)).T
        dW_dB = sampler.normal(n, N, 2 * d) * dt ** 0.5
        for i in range(N):
            dW, dB = dW_dB[:, i, :d], dW_dB[:, i, d:]
            dF[:, i] = A[:, i] * dt + dW @ eta.T
            A[:, i + 1] = A[:, i] - A[:, i] @ kappa.T * dt + dB @ eta_A.T
        return A, dF


class OUClosedForm(ClosedForm):
    """The Kalman–Bucy filter, its covariance Σ and R, on the time grid."""

    def __init__(self, params: OUParameters, N: int = 100):
        """
        Compute Σ, P and R on the time grid by the fourth-order Runge–Kutta scheme.

        Args:
            params (OUParameters): Parameters.
            N (int): Number of time steps. Default 100.
        """
        super().__init__(params, N)
        self.Ahat0 = np.zeros(params.d)
        self._inv_eta_eta_T = np.linalg.inv(params.eta @ params.eta.T)
        self.Sigma = self._Sigma_curve()
        self.R = self._R_curve()

    def _Sigma_rhs(self, Sigma: np.ndarray) -> np.ndarray:
        """Return the right-hand side of the Riccati equation of Σ."""
        params = self.params
        return (-params.kappa @ Sigma - Sigma @ params.kappa.T + params.eta_A @ params.eta_A.T
                - Sigma @ self._inv_eta_eta_T @ Sigma)

    def _Sigma_curve(self) -> np.ndarray:
        """Integrate the Riccati equation forward from Σ_0 and return Σ [N+1, d, d]."""
        Sigma = np.empty((self.N + 1, self.params.d, self.params.d))
        Sigma[0] = self.params.Sigma0
        h = self.dt
        for k in range(self.N):
            k1 = self._Sigma_rhs(Sigma[k])
            k2 = self._Sigma_rhs(Sigma[k] + 0.5 * h * k1)
            k3 = self._Sigma_rhs(Sigma[k] + 0.5 * h * k2)
            k4 = self._Sigma_rhs(Sigma[k] + h * k3)
            Sigma[k + 1] = Sigma[k] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return Sigma

    def _R_rhs(self, R: np.ndarray, t: float) -> np.ndarray:
        """Return the right-hand side of the equation of R."""
        return -np.eye(self.params.d) - self._P_at(t) @ self._inv_2a @ R + R @ self.params.kappa

    def _R_curve(self) -> np.ndarray:
        """Integrate the equation of R backward from R(T) = 0 and return R [N+1, d, d]."""
        R = np.empty((self.N + 1, self.params.d, self.params.d))
        R[self.N] = 0.0
        h = self.dt
        for k in range(self.N, 0, -1):
            t = self.t[k]
            k1 = self._R_rhs(R[k], t)
            k2 = self._R_rhs(R[k] - 0.5 * h * k1, t - 0.5 * h)
            k3 = self._R_rhs(R[k] - 0.5 * h * k2, t - 0.5 * h)
            k4 = self._R_rhs(R[k] - h * k3, t - h)
            R[k - 1] = R[k] - (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return R

    def filter(self, dF: np.ndarray) -> np.ndarray:
        """
        Compute the Kalman–Bucy filter along observed increments by the Euler–Maruyama scheme.

        Args:
            dF (np.ndarray): [B, N, d] observed increments.

        Returns:
            np.ndarray: [B, N+1, d] filter at t_0, ..., t_N.
        """
        params, dt = self.params, self.dt
        Ahat = np.zeros((dF.shape[0], self.N + 1, params.d))
        for k in range(self.N):
            gain = self.Sigma[k] @ self._inv_eta_eta_T
            innovation = dF[:, k] - Ahat[:, k] * dt
            Ahat[:, k + 1] = Ahat[:, k] - Ahat[:, k] @ params.kappa.T * dt + innovation @ gain.T
        return Ahat
