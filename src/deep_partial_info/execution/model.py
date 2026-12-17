"""
The execution problem for any latent factor: parameters, the FBSDE and the parts of the closed form
shared by the factors.

The inventory is dq_t = ν_t dt and the prices are dF_t = A_t dt + η dW_t. With temporary impact a and
permanent impact b, the trader maximizes

    J[ν] = E[X_T + q_T⊤ (S_T − α q_T)].

With Γ = 2α − b, the optimal rate solves

    dq_t = ν_t dt,   −dν_t = (2a)⁻¹ Â_t dt − Z_t dŴ_t,   ν_T = −(2a)⁻¹ Γ q_T.

Shapes: B is the number of paths, N the number of time steps and d the number of assets.
"""

from dataclasses import dataclass

import numpy as np
import torch

from ..fbsde import FilteredFBSDE


@dataclass(kw_only=True)
class Parameters:
    """
    Parameters of the execution problem shared by the factors.

    Matrices are d × d. Unset fields take the values of the paper.
    """

    d: int                        # number of assets
    T: float = 1.0                # horizon
    q0: np.ndarray = None         # [d] initial inventory q_0, default (1, ..., 1)
    eta: np.ndarray = None        # price volatility η, default 0.5 I
    a: np.ndarray = None          # temporary impact a, symmetric positive definite, default 0.5 I
    b: np.ndarray = None          # permanent impact b, symmetric, default 0.01 I
    alpha: np.ndarray = None      # terminal penalty α, symmetric, default 0.25 I

    def __post_init__(self):
        """Set the defaults of the unset fields."""
        I = np.eye(self.d)
        if self.q0 is None:    self.q0 = np.ones(self.d)
        if self.eta is None:   self.eta = 0.5 * I
        if self.a is None:     self.a = 0.5 * I
        if self.b is None:     self.b = 0.01 * I
        if self.alpha is None: self.alpha = 0.25 * I

    @property
    def Gamma(self) -> np.ndarray:
        """Matrix Γ = 2α − b of the terminal condition."""
        return 2.0 * self.alpha - self.b


class ExecutionFBSDE(FilteredFBSDE):
    """The execution FBSDE, with the inventory q as the controlled state X and Y = ν."""

    def __init__(self, params: Parameters, device: str = 'cpu'):
        """
        Initialize the equation.

        Args:
            params (Parameters): Parameters of the execution problem.
            device (str): Torch device. Default 'cpu'.
        """
        super().__init__(d=params.d, d_Y=params.d, X0=params.q0, device=device)
        inv_2a = np.linalg.inv(2.0 * params.a)
        self._inv_2a = torch.tensor(inv_2a, dtype=torch.float32, device=device)
        self._terminal_matrix = torch.tensor(-inv_2a @ params.Gamma, dtype=torch.float32, device=device)

    def mu(self, t, X, Ahat, Y, Z):
        """Return the drift ν = Y of q."""
        return Y

    def f(self, t, X, Ahat, Y, Z):
        """Return the driver (2a)⁻¹ Â."""
        return Ahat @ self._inv_2a.T

    def Phi(self, X, Ahat):
        """Return the terminal condition −(2a)⁻¹ Γ q_T."""
        return X @ self._terminal_matrix.T


class ClosedForm:
    """
    Base class of the closed forms of the factors.

    The optimal rate is ν*_t = (2a)⁻¹ (R(t) Â_t + P(t) q_t). The matrix P(t) = −(Γ⁻¹ + (T − t)(2a)⁻¹)⁻¹
    is the same for every factor. A subclass sets the attributes

        R       [N+1, d, d] R(t) on the time grid
        Ahat0   [d] initial value Â_0 of the filter

    and defines `filter(dF)`.
    """

    def __init__(self, params: Parameters, N: int):
        """
        Compute P on the time grid.

        Args:
            params (Parameters): Parameters of the execution problem.
            N (int): Number of time steps.
        """
        self.params, self.T, self.N = params, params.T, N
        self.dt = params.T / N
        self.t = np.linspace(0.0, params.T, N + 1)
        self._inv_2a = np.linalg.inv(2.0 * params.a)
        self.P = np.stack([self._P_at(t) for t in self.t])

    def _P_at(self, t: float) -> np.ndarray:
        """Return P(t) = −(Γ⁻¹ + (T − t)(2a)⁻¹)⁻¹."""
        return -np.linalg.inv(np.linalg.inv(self.params.Gamma) + (self.params.T - t) * self._inv_2a)

    def filter(self, dF: np.ndarray) -> np.ndarray:
        """
        Compute the exact filter along observed increments.

        Args:
            dF (np.ndarray): [B, N, d] observed increments.

        Returns:
            np.ndarray: [B, N+1, d] filter at t_0, ..., t_N.
        """
        raise NotImplementedError

    def nu_star(self, k: int, q: np.ndarray, Ahat: np.ndarray) -> np.ndarray:
        """
        Compute the optimal rate (2a)⁻¹ (P(t_k) q + R(t_k) Â) at time t_k.

        Args:
            k (int): Index of the time.
            q (np.ndarray): [B, d] inventory.
            Ahat (np.ndarray): [B, d] filter Â.

        Returns:
            np.ndarray: [B, d] optimal rate.
        """
        return (q @ self.P[k].T + Ahat @ self.R[k].T) @ self._inv_2a.T

    def simulate_optimal(self, dF: np.ndarray):
        """
        Compute the exact filter, the optimal rate and the inventory along observed increments.

        Args:
            dF (np.ndarray): [B, N, d] observed increments.

        Returns:
            q (np.ndarray): [B, N+1, d] inventory.
            nu (np.ndarray): [B, N, d] optimal rate at t_0, ..., t_{N-1}.
            Ahat (np.ndarray): [B, N+1, d] filter.
        """
        B, d = dF.shape[0], self.params.d
        Ahat = self.filter(dF)
        q = np.empty((B, self.N + 1, d))
        nu = np.empty((B, self.N, d))
        q[:, 0] = self.params.q0
        for k in range(self.N):
            nu[:, k] = self.nu_star(k, q[:, k], Ahat[:, k])
            q[:, k + 1] = q[:, k] + nu[:, k] * self.dt
        return q, nu, Ahat
