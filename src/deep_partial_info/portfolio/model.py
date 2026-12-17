"""
The portfolio problem: parameters, the simulator, the wealth and the FBSDE.

The returns are dF_t = A_t dt + η dW_t, with the Ornstein–Uhlenbeck factor

    dA_t = −κ (A_t − Ā) dt + η_A dB_t,   A_0 ~ N(Ā, Σ_0),   ⟨W, B⟩_t = ρ t.

The wealth under the fractions π is dX_t = X_t π_t⊤ dF_t, with X_0 > 0. The investor maximizes
E[U(X_T)], with U(x) = −x^γ and γ < 0. The covariance rates are Σ_S = η η⊤ and Σ_SA = η ρ η_A⊤, and
c = γ / (1 − γ). With Y_t ∈ ℝ and Z_t ∈ ℝ^{1 × d}, the FBSDE is

    −dY_t = ((1/2) |Z_t|² + (c/2) |η⁻¹ Â_t + Z_t⊤|²) dt − Z_t dŴ_t,   Y_T = 0,

and the optimal fractions are π*_t = (1/(1 − γ)) (Σ_S⁻¹ Â_t + η⁻⊤ Z_t⊤).

Shapes: B is the number of paths, n the number of simulated paths, N the number of time steps and d
the number of risky assets.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .. import simulator
from ..fbsde import FilteredFBSDE


@dataclass(kw_only=True)
class Parameters:
    """
    Parameters of the portfolio problem.

    Matrices are d × d. Unset fields take the values of the paper.
    """

    d: int                        # number of risky assets
    T: float = 1.0                # horizon
    X0: float = 1.0               # initial wealth X_0
    gamma: float = -3.0           # utility exponent γ < 0
    kappa: np.ndarray = None      # mean reversion κ, default 1 on the diagonal and 0.3 on the first off-diagonals
    Abar: np.ndarray = None       # [d] long-run mean Ā, default (0.05/√d) (1, ..., 1)
    eta_A: np.ndarray = None      # factor volatility η_A, default (0.1/√d) (I + 0.2 on the first subdiagonal)
    eta: np.ndarray = None        # return volatility η, default 0.2 I
    rho: np.ndarray = None        # correlation ρ of W and B, default 0.3 I
    Sigma0: np.ndarray = None     # covariance Σ_0 of A_0, default (0.005/d) I

    def __post_init__(self):
        """
        Set the defaults of the unset fields.

        Raises:
            ValueError: If γ is not negative.
        """
        if self.gamma >= 0:
            raise ValueError('gamma must be negative')
        d, I = self.d, np.eye(self.d)
        if self.kappa is None:  self.kappa = I + 0.3 * (np.eye(d, k=1) + np.eye(d, k=-1))
        if self.Abar is None:   self.Abar = 0.05 / np.sqrt(d) * np.ones(d)
        if self.eta_A is None:  self.eta_A = 0.1 / np.sqrt(d) * (I + 0.2 * np.eye(d, k=-1))
        if self.eta is None:    self.eta = 0.2 * I
        if self.rho is None:    self.rho = 0.3 * I
        if self.Sigma0 is None: self.Sigma0 = 0.005 / d * I

    @property
    def SigmaS(self) -> np.ndarray:
        """Covariance rate Σ_S = η η⊤ of the returns."""
        return self.eta @ self.eta.T

    @property
    def Sigma_SA(self) -> np.ndarray:
        """Covariance rate Σ_SA = η ρ η_A⊤ of the returns and the factor."""
        return self.eta @ self.rho @ self.eta_A.T


def wealth_path(params: Parameters, dF, pi, dt: float) -> np.ndarray:
    """
    Compute the wealth under the fractions π along the returns.

    The wealth follows the exact discretization of the stochastic exponential,

        X_{t_{k+1}} = X_{t_k} exp(π_k⊤ ΔF_k − (1/2) π_k⊤ Σ_S π_k Δt).

    Args:
        params (Parameters): Parameters.
        dF (np.ndarray): [B, N, d] return increments.
        pi (np.ndarray): [B, N, d] fractions.
        dt (float): Time step Δt.

    Returns:
        np.ndarray: [B, N+1] wealth.
    """
    log_wealth_increments = (np.einsum('bki,bki->bk', pi, dF)
                             - 0.5 * np.einsum('bki,ij,bkj->bk', pi, params.SigmaS, pi) * dt)
    log_X = np.concatenate([np.zeros((dF.shape[0], 1)), np.cumsum(log_wealth_increments, axis=1)], axis=1)
    return params.X0 * np.exp(log_X)


class Simulator(simulator.Simulator):
    """Simulator of (A, F) by the Euler–Maruyama scheme."""

    def __init__(self, params: Parameters, N: int = 100, *, seed: int):
        """
        Initialize the simulator.

        Args:
            params (Parameters): Parameters.
            N (int): Number of time steps. Default 100.
            seed (int): Seed of the random number generators.
        """
        super().__init__(params.T, N, seed)
        self.params, self.d = params, params.d
        self.Ahat0, self.eta = params.Abar, params.eta
        I = np.eye(params.d)
        self._noise_cholesky = np.linalg.cholesky(np.block([[I, params.rho], [params.rho.T, I]]))

    def _simulate(self, n: int, sampler):
        """Simulate n paths of (A, ΔF), with the increments (ΔW, ΔB) drawn jointly with correlation ρ."""
        params, N, dt, d = self.params, self.N, self.dt, self.d
        kappa, eta, eta_A, Abar = (sampler.tensor(params.kappa), sampler.tensor(params.eta),
                                   sampler.tensor(params.eta_A), sampler.tensor(params.Abar))
        A = torch.empty(n, N + 1, d, dtype=sampler.dtype, device=sampler.device)
        dF = torch.empty(n, N, d, dtype=sampler.dtype, device=sampler.device)
        A[:, 0] = Abar + sampler.normal(n, d) @ sampler.tensor(np.linalg.cholesky(params.Sigma0)).T
        dW_dB = sampler.normal(n, N, 2 * d) * dt ** 0.5 @ sampler.tensor(self._noise_cholesky).T
        for i in range(N):
            dW, dB = dW_dB[:, i, :d], dW_dB[:, i, d:]
            dF[:, i] = A[:, i] * dt + dW @ eta.T
            A[:, i + 1] = A[:, i] - (A[:, i] - Abar) @ kappa.T * dt + dB @ eta_A.T
        return A, dF


class PortfolioFBSDE(FilteredFBSDE):
    """The portfolio FBSDE, without a controlled state (d_X = 0) and with d_Y = 1."""

    def __init__(self, params: Parameters, device: str = 'cpu'):
        """
        Initialize the equation.

        Args:
            params (Parameters): Parameters.
            device (str): Torch device. Default 'cpu'.
        """
        super().__init__(d=params.d, d_Y=1, device=device)
        self.gamma = params.gamma
        self._c = params.gamma / (1.0 - params.gamma)
        self._inv_eta = torch.tensor(np.linalg.inv(params.eta), dtype=torch.float32, device=device)
        self._inv_SigmaS = torch.tensor(np.linalg.inv(params.SigmaS), dtype=torch.float32, device=device)

    def f(self, t, X, Ahat, Y, Z):
        """Return the driver (1/2) |Z|² + (c/2) |η⁻¹ Â + Z⊤|²."""
        z = Z[:, 0, :]
        price_of_risk_plus_z = Ahat @ self._inv_eta.T + z
        return (0.5 * (z ** 2).sum(-1) + 0.5 * self._c * (price_of_risk_plus_z ** 2).sum(-1)).unsqueeze(1)

    def Phi(self, X, Ahat):
        """Return the terminal condition Y_T = 0."""
        return torch.zeros(Ahat.shape[0], 1, device=Ahat.device, dtype=Ahat.dtype)

    def fraction(self, Ahat, Z):
        """
        Compute the optimal fractions (1/(1 − γ)) (Σ_S⁻¹ Â + η⁻⊤ Z⊤).

        Args:
            Ahat (torch.Tensor): [B, d] filter Â.
            Z (torch.Tensor): [B, 1, d] Z.

        Returns:
            torch.Tensor: [B, d] fractions.
        """
        return (Ahat @ self._inv_SigmaS.T + Z[:, 0, :] @ self._inv_eta) / (1.0 - self.gamma)
