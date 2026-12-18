"""
The execution problem with a Markov chain factor, A^i_t = Θ^i_t, i = 1, ..., d.

The chains Θ^1, ..., Θ^d are independent of each other and of W. Each chain takes values in {−θ, θ},
switches with rate λ/2 in each direction and starts at θ with probability 1/2. The price volatility η
is diagonal. The filter is Â^i_t = θ (2 p^i_t − 1), with p^i_t = P(Θ^i_t = θ | F_s, s ≤ t) the Wonham
filter. The function R is

    R(t) = h(t)⁻¹ ∫_t^T h(u) e^{−λ (u − t)} du,   h(t) = 2a Γ⁻¹ + (T − t) I.

On the time grid, each chain is constant over a time step. Between grid points, the chain moves with
its transition probabilities over Δt. The filter is computed by the Euler–Maruyama scheme for the
logarithm of the unnormalized filter of Casgrain and Jaimungal (2019), Theorem 3.1.

Shapes: B is the number of paths, n the number of simulated paths, N the number of time steps and d
the number of assets.
"""

from dataclasses import dataclass

import numpy as np
import torch

from ..simulator import Simulator
from .model import ClosedForm, Parameters


@dataclass(kw_only=True)
class MarkovParameters(Parameters):
    """
    Parameters of the execution problem with a Markov chain factor.

    Unset fields take the values of the paper.
    """

    theta: float = 0.5            # level θ of the chains, default 0.5
    lam: float = 1.0              # switching rate λ, with rate λ/2 in each direction, default 1


def _transition_probabilities(lam: float, dt: float):
    """Return P(Θ_{t+Δt} = θ | Θ_t = −θ) and P(Θ_{t+Δt} = θ | Θ_t = θ) over a time step Δt."""
    decay = np.exp(-lam * dt)
    return 0.5 * (1.0 - decay), 0.5 + 0.5 * decay


class MarkovSimulator(Simulator):
    """Simulator of the chains on the time grid and of F by the Euler–Maruyama scheme."""

    def __init__(self, params: MarkovParameters, N: int = 100, *, seed: int):
        """
        Initialize the simulator.

        Args:
            params (MarkovParameters): Parameters.
            N (int): Number of time steps. Default 100.
            seed (int): Seed of the random number generators.
        """
        super().__init__(params.T, N, seed)
        self.params, self.d = params, params.d
        self.Ahat0, self.eta = np.zeros(params.d), params.eta

    def _simulate(self, n: int, sampler):
        """Simulate n paths of (Θ, ΔF)."""
        params, N, dt, d = self.params, self.N, self.dt, self.d
        eta, theta = sampler.tensor(params.eta), sampler.tensor(params.theta)
        switch, stay = _transition_probabilities(params.lam, dt)
        Theta = torch.empty(n, N + 1, d, dtype=sampler.dtype, device=sampler.device)
        Theta[:, 0] = torch.where(sampler.uniform(n, d) < 0.5, theta, -theta)
        uniforms = sampler.uniform(n, N, d)
        dW = sampler.normal(n, N, d) * dt ** 0.5
        for i in range(N):
            probability_theta = torch.where(Theta[:, i] > 0, stay, switch)
            Theta[:, i + 1] = torch.where(uniforms[:, i] < probability_theta, theta, -theta)
        dF = Theta[:, :-1] * dt + dW @ eta.T
        return Theta, dF


class MarkovClosedForm(ClosedForm):
    """The Wonham filter by the Euler–Maruyama scheme and R in closed form."""

    def __init__(self, params: MarkovParameters, N: int = 100):
        """
        Compute P and R on the time grid.

        Args:
            params (MarkovParameters): Parameters.
            N (int): Number of time steps. Default 100.

        Raises:
            ValueError: If η is not diagonal.
        """
        if not np.allclose(params.eta, np.diag(np.diag(params.eta))):
            raise ValueError('the Markov chain factor needs a diagonal eta')
        super().__init__(params, N)
        self.Ahat0 = np.zeros(params.d)
        self.R = np.stack([self._R_at(t) for t in self.t])

    def _R_at(self, t: float) -> np.ndarray:
        """Return R(t) = h(t)⁻¹ ∫_t^T h(u) e^{−λ (u − t)} du."""
        d, lam = self.params.d, self.params.lam
        tau = self.params.T - t
        C = 2.0 * self.params.a @ np.linalg.inv(self.params.Gamma)               # h(u) = C + (T − u) I
        decay = np.exp(-lam * tau)
        discount_integral = (1.0 - decay) / lam                                  # ∫_0^τ e^{−λ s} ds
        weighted_discount_integral = (1.0 - (1.0 + lam * tau) * decay) / lam**2  # ∫_0^τ s e^{−λ s} ds
        return np.linalg.inv(C + tau * np.eye(d)) @ (C * discount_integral
                                                     + (tau * discount_integral - weighted_discount_integral) * np.eye(d))

    def filter(self, dF: np.ndarray) -> np.ndarray:
        """
        Compute the Wonham filter Â = θ (2p − 1) along observed increments.

        The filter is p = Λ⁺ / (Λ⁺ + Λ⁻), where the unnormalized filter of Casgrain and Jaimungal
        (2019), Theorem 3.1, satisfies

            dΛ^± / Λ^± = ± η⁻² θ dF + (λ/2) (Λ^∓ / Λ^± − 1) dt,   Λ^±_0 = 1/2,

        for each asset. The Euler–Maruyama scheme is applied to log Λ⁺ and log Λ⁻.

        Args:
            dF (np.ndarray): [B, N, d] observed increments.

        Returns:
            np.ndarray: [B, N+1, d] filter at t_0, ..., t_N.
        """
        theta, lam, dt = self.params.theta, self.params.lam, self.dt
        eta2 = np.diag(self.params.eta) ** 2
        log_up = np.full((dF.shape[0], self.params.d), np.log(0.5))      # log Λ⁺
        log_down = log_up.copy()                                         # log Λ⁻
        Ahat = np.zeros((dF.shape[0], self.N + 1, self.params.d))
        for k in range(self.N):
            ratio = np.exp(log_down - log_up)                            # Λ⁻ / Λ⁺
            log_up, log_down = (
                log_up + (theta * dF[:, k] - 0.5 * theta**2 * dt) / eta2 + 0.5 * lam * (ratio - 1.0) * dt,
                log_down + (-theta * dF[:, k] - 0.5 * theta**2 * dt) / eta2 + 0.5 * lam * (1.0 / ratio - 1.0) * dt)
            Ahat[:, k + 1] = theta * np.tanh(0.5 * (log_up - log_down))  # θ (2p − 1)
        return Ahat
