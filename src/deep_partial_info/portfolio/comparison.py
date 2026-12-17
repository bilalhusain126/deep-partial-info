"""
Comparison of the learned fractions with the optimal fractions on common paths.

Shapes: B is the number of paths, N the number of time steps and d the number of risky assets.
"""

import numpy as np
import torch

from ..metrics import relative_l2
from ..learned_filter import filter_paths
from ..simulator import innovation_increments
from ..deep_picard import simulate_forward
from .closed_form import ClosedForm
from .model import PortfolioFBSDE, wealth_path


def expected_utility(X_T, gamma: float) -> float:
    """
    Estimate J = E[U(X_T)], U(x) = −x^γ, by the mean over paths.

    Args:
        X_T (np.ndarray): [B] terminal wealth.
        gamma (float): Utility exponent γ.

    Returns:
        float: Estimate of J.
    """
    return float(-np.mean(X_T ** gamma))


class ClosedFormComparison:
    """
    Comparison of learned fractions with the optimal fractions on fixed paths of (A, F).

    The optimal fractions, the learned filter and the closed-form Y along the learned filter do not
    depend on the networks. They are computed once, in the constructor.
    """

    def __init__(self, closed_form: ClosedForm, filter_net: torch.nn.Module, paths):
        """
        Compute the optimal fractions, the learned filter and the closed-form Y along the paths.

        Args:
            closed_form (ClosedForm): Closed form.
            filter_net (nn.Module): The filter network, a trained `FilterRNN` or an `ExactFilter`.
            paths (tuple): (A, dF), as returned by `simulate_paths`.
        """
        self.closed_form = closed_form
        self.params, self.N, self.dt = closed_form.params, closed_form.N, closed_form.dt
        self.A, self.dF = paths
        self.X_exact, self.pi_exact, self.Ahat_exact = closed_form.simulate_optimal(self.dF)
        self.J_exact = expected_utility(self.X_exact[:, -1], self.params.gamma)
        self.Ahat_learned = filter_paths(filter_net, self.dF, closed_form.Ahat0)
        self.dW_hat_learned = innovation_increments(self.dF, self.Ahat_learned[:, :-1], self.dt, self.params.eta)
        self.Y_exact = np.empty((self.dF.shape[0], self.N))
        for k in range(self.N):
            self.Y_exact[:, k] = closed_form.Y(k, self.Ahat_learned[:, k])

    def evaluate(self, nn_Y: torch.nn.Module, nn_Z: torch.nn.Module) -> dict:
        """
        Compute the fractions from N_Z along the paths and compare them with the optimal fractions.

        The networks run on their own device.

        Args:
            nn_Y (nn.Module): The network N_Y.
            nn_Z (nn.Module): The network N_Z.

        Returns:
            dict: With the keys
                pi_exact, pi_learned (np.ndarray): [B, N, d] optimal and learned fractions.
                X_exact, X_learned (np.ndarray): [B, N+1] optimal and learned wealth.
                Ahat_exact, Ahat_learned (np.ndarray): [B, N+1, d] exact and learned filters.
                err_pi (float): Relative L2 error of the fractions.
                err_Y (float): Relative L2 error of N_Y against the closed-form Y along the learned filter.
                value_gap (float): Relative value loss (J[π*] − J[π]) / |J[π*]|.
        """
        params, N, dt = self.params, self.N, self.dt
        device = next(nn_Y.parameters(), torch.empty(0)).device
        to_tensor = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        fbsde = PortfolioFBSDE(params, device=device)
        Ahat = to_tensor(self.Ahat_learned)
        _, Y, Z = simulate_forward(fbsde, to_tensor(self.closed_form.t), dt, Ahat, to_tensor(self.dW_hat_learned),
                                   nn_Y, nn_Z)
        pi_learned = np.empty((self.dF.shape[0], N, params.d))
        for k in range(N):
            pi_learned[:, k] = fbsde.fraction(Ahat[:, k], Z[:, k]).cpu().numpy()
        X_learned = wealth_path(params, self.dF, pi_learned, dt)
        J_learned = expected_utility(X_learned[:, -1], params.gamma)
        return {"pi_exact": self.pi_exact, "pi_learned": pi_learned,
                "X_exact": self.X_exact, "X_learned": X_learned,
                "Ahat_exact": self.Ahat_exact, "Ahat_learned": self.Ahat_learned,
                "err_pi": relative_l2(pi_learned, self.pi_exact),
                "err_Y": relative_l2(Y[:, :, 0].cpu().numpy(), self.Y_exact),
                "value_gap": (self.J_exact - J_learned) / abs(self.J_exact)}
