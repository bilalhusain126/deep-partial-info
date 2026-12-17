"""
Comparison of the learned trading rate with the optimal rate on common paths.

Shapes: B is the number of paths, N the number of time steps and d the number of assets.
"""

import numpy as np
import torch

from ..metrics import relative_l2
from ..learned_filter import filter_paths
from ..simulator import innovation_increments
from ..deep_picard import simulate_forward
from .model import ClosedForm, ExecutionFBSDE, Parameters


def _objective_per_path(params: Parameters, A, q, nu, dt: float) -> np.ndarray:
    """
    Compute ∫_0^T (−ν⊤ a ν + q⊤ (A − Γ ν)) dt along each path.

    This equals the objective up to a constant and a martingale with zero mean.

    Args:
        params (Parameters): Parameters.
        A (np.ndarray): [B, N+1, d] latent factor.
        q (np.ndarray): [B, N+1, d] inventory.
        nu (np.ndarray): [B, N, d] rate at t_0, ..., t_{N-1}.
        dt (float): Time step.

    Returns:
        np.ndarray: [B] value of each path.
    """
    nu_a_nu = np.einsum('bki,ij,bkj->bk', nu, params.a, nu)
    q_term = np.einsum('bki,bki->bk', q[:, :-1], A[:, :-1] - nu @ params.Gamma.T)
    return np.sum(-nu_a_nu + q_term, axis=1) * dt


def terminal_wealth(params: Parameters, dF, q, nu, dt: float) -> np.ndarray:
    """
    Compute the terminal wealth, the cash plus the marked inventory, along each path.

    With F_0 = 0 and the price S_k = F_k + b (q_k − q_0), the terminal wealth is

        −∑_k (S_k + a ν_k)⊤ ν_k Δt + q_N⊤ S_N.

    Args:
        params (Parameters): Parameters.
        dF (np.ndarray): [B, N, d] price increments.
        q (np.ndarray): [B, N+1, d] inventory.
        nu (np.ndarray): [B, N, d] rate.
        dt (float): Time step.

    Returns:
        np.ndarray: [B] terminal wealth.
    """
    F = np.concatenate([np.zeros_like(dF[:, :1]), np.cumsum(dF, axis=1)], axis=1)
    S = F + (q - q[:, :1]) @ params.b.T
    cost = np.einsum('bki,bki->bk', S[:, :-1] + nu @ params.a.T, nu)
    return -np.sum(cost, axis=1) * dt + np.einsum('bi,bi->b', q[:, -1], S[:, -1])


class ClosedFormComparison:
    """
    Comparison of learned rates with the optimal rate on fixed paths of (A, F).

    The optimal rate and the learned filter do not depend on N_Y. They are computed once, in the
    constructor.
    """

    def __init__(self, closed_form: ClosedForm, filter_net: torch.nn.Module, paths):
        """
        Compute the optimal rate and the learned filter along the paths.

        Args:
            closed_form (ClosedForm): Closed form of the factor.
            filter_net (nn.Module): The filter network, a trained `FilterRNN` or an `ExactFilter`.
            paths (tuple): (A, dF), as returned by `simulate_paths`.
        """
        self.params, self.N, self.dt, self.t = closed_form.params, closed_form.N, closed_form.dt, closed_form.t
        self.A, self.dF = paths
        self.q_exact, self.nu_exact, _ = closed_form.simulate_optimal(self.dF)
        self.J_exact = float(_objective_per_path(self.params, self.A, self.q_exact, self.nu_exact, self.dt).mean())
        self.wealth_exact = terminal_wealth(self.params, self.dF, self.q_exact, self.nu_exact, self.dt)
        self.Ahat_learned = filter_paths(filter_net, self.dF, closed_form.Ahat0)
        self.dW_hat_learned = innovation_increments(self.dF, self.Ahat_learned[:, :-1], self.dt, self.params.eta)

    def evaluate(self, nn_Y: torch.nn.Module) -> dict:
        """
        Run the rate of N_Y along the paths and compare it with the optimal rate.

        N_Y runs on its own device. The rate is ν = Y, so Z is not needed.

        Args:
            nn_Y (nn.Module): The network N_Y.

        Returns:
            dict: With the keys
                nu_exact, nu_learned (np.ndarray): [B, N, d] optimal and learned rates.
                err_nu (float): Relative L2 error of the rate.
                err_q (float): Relative L2 error of the inventory.
                value_gap (float): Relative value loss (J[ν*] − J[ν]) / |J[ν*]|.
                wealth_exact, wealth_learned (np.ndarray): [B] optimal and learned terminal wealth.
        """
        params, dt = self.params, self.dt
        device = next(nn_Y.parameters(), torch.empty(0)).device
        to_tensor = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        q_learned, nu_learned, _ = simulate_forward(ExecutionFBSDE(params, device=device), to_tensor(self.t), dt,
                                                    to_tensor(self.Ahat_learned), to_tensor(self.dW_hat_learned), nn_Y)
        q_learned, nu_learned = q_learned.cpu().numpy(), nu_learned.cpu().numpy()
        J_learned = float(_objective_per_path(params, self.A, q_learned, nu_learned, dt).mean())
        return {"nu_exact": self.nu_exact, "nu_learned": nu_learned,
                "err_nu": relative_l2(nu_learned, self.nu_exact),
                "err_q": relative_l2(q_learned, self.q_exact),
                "value_gap": (self.J_exact - J_learned) / abs(self.J_exact),
                "wealth_exact": self.wealth_exact,
                "wealth_learned": terminal_wealth(params, self.dF, q_learned, nu_learned, dt)}
