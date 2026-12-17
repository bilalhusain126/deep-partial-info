"""
The closed form of the portfolio problem.

Σ_t is the conditional covariance of A_t, and H_t = Σ_t + Σ_SA. The filter is the Kalman–Bucy filter
with correlated noise,

    dÂ_t = −κ (Â_t − Ā) dt + H_t⊤ Σ_S⁻¹ (dF_t − Â_t dt),   Â_0 = Ā,
    Σ̇_t = η_A η_A⊤ − κ Σ_t − Σ_t κ⊤ − H_t⊤ Σ_S⁻¹ H_t.

With Q_t = H_t⊤ Σ_S⁻¹ H_t and c = γ / (1 − γ), the functions G_2, G_1 and G_0 solve

    Ġ_2 = −(2/(1 − γ)) G_2 Q_t G_2 + κ⊤ G_2 + G_2 κ − c (Σ_S⁻¹ H_t G_2 + G_2 H_t⊤ Σ_S⁻¹) − (c/2) Σ_S⁻¹,
    Ġ_1 = −(2/(1 − γ)) G_2 Q_t G_1 + κ⊤ G_1 − c Σ_S⁻¹ H_t G_1 − 2 G_2 κ Ā,
    Ġ_0 = −(1/(2(1 − γ))) G_1⊤ Q_t G_1 − tr(Q_t G_2) − G_1⊤ κ Ā,

with G_2(T) = G_1(T) = G_0(T) = 0. Then

    Y_t = Â_t⊤ G_2(t) Â_t + G_1(t)⊤ Â_t + G_0(t),
    π*_t = (1/(1 − γ)) Σ_S⁻¹ (Â_t + H_t (2 G_2(t) Â_t + G_1(t))).

Shapes: B is the number of paths, N the number of time steps and d the number of risky assets.
"""

import numpy as np

from .model import Parameters, wealth_path


class ClosedForm:
    """The filter, its covariance Σ, G_2, G_1 and G_0 on the time grid, and the optimal fractions."""

    def __init__(self, params: Parameters, N: int = 100):
        """
        Compute Σ, G_2, G_1 and G_0 on the time grid by the fourth-order Runge–Kutta scheme.

        Σ is computed on a grid twice as fine. This grid gives its values at the midpoints of the steps
        of the backward equations.

        Args:
            params (Parameters): Parameters.
            N (int): Number of time steps. Default 100.
        """
        self.params, self.T, self.N = params, params.T, N
        self.dt = params.T / N
        self.t = np.linspace(0.0, params.T, N + 1)
        self.Ahat0 = params.Abar
        self._inv_SigmaS = np.linalg.inv(params.SigmaS)
        self._c = params.gamma / (1.0 - params.gamma)
        self._Sigma_half_step = self._Sigma_curve(2 * N)
        self.Sigma = self._Sigma_half_step[::2]
        self.G2, self.G1, self.G0 = self._G_curves()

    def _Sigma_rhs(self, Sigma: np.ndarray) -> np.ndarray:
        """Return the right-hand side of the Riccati equation of Σ."""
        params, inv_SigmaS = self.params, self._inv_SigmaS
        return (params.eta_A @ params.eta_A.T - params.kappa @ Sigma - Sigma @ params.kappa.T
                - (Sigma + params.Sigma_SA.T) @ inv_SigmaS @ (Sigma + params.Sigma_SA))

    def _Sigma_curve(self, n_steps: int) -> np.ndarray:
        """Integrate the Riccati equation forward from Σ_0 on `n_steps` steps and return Σ [n_steps+1, d, d]."""
        Sigma = np.empty((n_steps + 1, self.params.d, self.params.d))
        Sigma[0] = self.params.Sigma0
        h = self.params.T / n_steps
        for k in range(n_steps):
            k1 = self._Sigma_rhs(Sigma[k])
            k2 = self._Sigma_rhs(Sigma[k] + 0.5 * h * k1)
            k3 = self._Sigma_rhs(Sigma[k] + 0.5 * h * k2)
            k4 = self._Sigma_rhs(Sigma[k] + h * k3)
            Sigma[k + 1] = Sigma[k] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return Sigma

    def _G_rhs(self, G2, G1, G0, Sigma):
        """Return the right-hand sides of the equations of (G_2, G_1, G_0) at the covariance Σ."""
        params, inv_SigmaS, c = self.params, self._inv_SigmaS, self._c
        two_over_one_minus_gamma = 2.0 / (1.0 - params.gamma)
        H = Sigma + params.Sigma_SA
        Q = H.T @ inv_SigmaS @ H
        kappa_Abar = params.kappa @ params.Abar
        dG2 = (-two_over_one_minus_gamma * G2 @ Q @ G2 + params.kappa.T @ G2 + G2 @ params.kappa
               - c * inv_SigmaS @ H @ G2 - c * G2 @ H.T @ inv_SigmaS - 0.5 * c * inv_SigmaS)
        dG1 = (-two_over_one_minus_gamma * G2 @ Q @ G1 - 2.0 * G2 @ kappa_Abar + params.kappa.T @ G1
               - c * inv_SigmaS @ H @ G1)
        dG0 = -np.trace(Q @ G2) - 0.5 / (1.0 - params.gamma) * G1 @ Q @ G1 - G1 @ kappa_Abar
        return dG2, dG1, dG0

    def _G_curves(self):
        """
        Integrate (G_2, G_1, G_0) backward from zero at T.

        Returns:
            G2 (np.ndarray): [N+1, d, d] G_2 on the time grid.
            G1 (np.ndarray): [N+1, d] G_1.
            G0 (np.ndarray): [N+1] G_0.
        """
        d, h, Sigma = self.params.d, self.dt, self._Sigma_half_step
        G2 = np.zeros((self.N + 1, d, d)); G1 = np.zeros((self.N + 1, d)); G0 = np.zeros(self.N + 1)
        for k in range(self.N, 0, -1):
            Sigma_k, Sigma_mid, Sigma_prev = Sigma[2 * k], Sigma[2 * k - 1], Sigma[2 * k - 2]
            k1 = self._G_rhs(G2[k], G1[k], G0[k], Sigma_k)
            k2 = self._G_rhs(G2[k] - 0.5 * h * k1[0], G1[k] - 0.5 * h * k1[1], G0[k] - 0.5 * h * k1[2], Sigma_mid)
            k3 = self._G_rhs(G2[k] - 0.5 * h * k2[0], G1[k] - 0.5 * h * k2[1], G0[k] - 0.5 * h * k2[2], Sigma_mid)
            k4 = self._G_rhs(G2[k] - h * k3[0], G1[k] - h * k3[1], G0[k] - h * k3[2], Sigma_prev)
            G2[k - 1] = G2[k] - (h / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            G1[k - 1] = G1[k] - (h / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            G0[k - 1] = G0[k] - (h / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        return G2, G1, G0

    def filter(self, dF: np.ndarray) -> np.ndarray:
        """
        Compute the filter along observed increments by the Euler–Maruyama scheme.

        Args:
            dF (np.ndarray): [B, N, d] observed increments.

        Returns:
            np.ndarray: [B, N+1, d] filter at t_0, ..., t_N.
        """
        params, dt = self.params, self.dt
        Ahat = np.empty((dF.shape[0], self.N + 1, params.d))
        Ahat[:, 0] = params.Abar
        for k in range(self.N):
            gain = (self.Sigma[k] + params.Sigma_SA.T) @ self._inv_SigmaS                # H⊤ Σ_S⁻¹
            innovation = dF[:, k] - Ahat[:, k] * dt
            Ahat[:, k + 1] = Ahat[:, k] - (Ahat[:, k] - params.Abar) @ params.kappa.T * dt + innovation @ gain.T
        return Ahat

    def Y(self, k: int, Ahat: np.ndarray) -> np.ndarray:
        """
        Compute Y = Â⊤ G_2 Â + G_1⊤ Â + G_0 at time t_k.

        Args:
            k (int): Index of the time.
            Ahat (np.ndarray): [B, d] filter Â.

        Returns:
            np.ndarray: [B] Y.
        """
        return np.einsum('bi,ij,bj->b', Ahat, self.G2[k], Ahat) + Ahat @ self.G1[k] + self.G0[k]

    def gradient_Y(self, k: int, Ahat: np.ndarray) -> np.ndarray:
        """
        Compute the gradient 2 G_2 Â + G_1 of Y in Â at time t_k.

        Args:
            k (int): Index of the time.
            Ahat (np.ndarray): [B, d] filter Â.

        Returns:
            np.ndarray: [B, d] gradient.
        """
        return Ahat @ (2.0 * self.G2[k]).T + self.G1[k]

    def fraction(self, k: int, Ahat: np.ndarray) -> np.ndarray:
        """
        Compute the optimal fractions (1/(1 − γ)) Σ_S⁻¹ (Â + H (2 G_2 Â + G_1)) at time t_k.

        Args:
            k (int): Index of the time.
            Ahat (np.ndarray): [B, d] filter Â.

        Returns:
            np.ndarray: [B, d] fractions.
        """
        H = self.Sigma[k] + self.params.Sigma_SA
        return (Ahat + self.gradient_Y(k, Ahat) @ H.T) @ self._inv_SigmaS.T / (1.0 - self.params.gamma)

    def simulate_optimal(self, dF: np.ndarray):
        """
        Compute the filter, the optimal fractions and the wealth along observed increments.

        Args:
            dF (np.ndarray): [B, N, d] observed increments.

        Returns:
            X (np.ndarray): [B, N+1] wealth.
            pi (np.ndarray): [B, N, d] optimal fractions at t_0, ..., t_{N-1}.
            Ahat (np.ndarray): [B, N+1, d] filter.
        """
        Ahat = self.filter(dF)
        pi = np.empty((dF.shape[0], self.N, self.params.d))
        for k in range(self.N):
            pi[:, k] = self.fraction(k, Ahat[:, k])
        return wealth_path(self.params, dF, pi, self.dt), pi, Ahat
