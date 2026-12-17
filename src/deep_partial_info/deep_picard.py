"""
Deep Picard iteration with a learned filter.

The observations are dF_t = A_t dt + η_t dW_t, and the FBSDE is that of `deep_partial_info.fbsde`.

Shapes: B is the number of paths in a batch, M the number of paths simulated at each outer iteration,
N the number of time steps, d the dimension of A, d_X of X and d_Y of Y.

A new example provides

    simulator       simulator of (A, F), as in `deep_partial_info.simulator`
    filter_net      module that maps dF [B, N, d] to the estimates of A at t_1, ..., t_N [B, N, d],
                    with attributes `N` and `T`; `FilterRNN` is learned, and `ExactFilter` wraps the
                    exact filter of a closed form
    equation        subclass of `FilteredFBSDE`, as in `deep_partial_info.fbsde`
    nn_Y            network N_Y, which maps [t, X, Â] [B, 1 + d_X + d] to Y [B, d_Y]
    nn_Z            network N_Z, which maps the same input to Z flattened [B, d_Y d]; optional

With N_Z, Z is computed by regression. Without N_Z, Z is not computed.
"""

import copy
import dataclasses

import numpy as np
import torch

from dim_fbsde.solvers.coupled import CoupledFBSDESolver
from dim_fbsde.solvers.uncoupled import UncoupledFBSDESolver

from .fbsde import FilteredFBSDE
from .learned_filter import filter_paths


def simulate_forward(equation: FilteredFBSDE, t: torch.Tensor, dt: float, Ahat: torch.Tensor,
                     dW_hat: torch.Tensor, nn_Y: torch.nn.Module, nn_Z: torch.nn.Module = None):
    """
    Simulate X along filter paths, with Y and Z from the networks.

    X starts at X_0 (`equation.X0`) and moves by the step `equation.step`,

        X_{t_{i+1}} = step(t_i, X_{t_i}, Â_{t_i}, Y_{t_i}, Z_{t_i}, ΔŴ_i, Δt),

    with Y_{t_i} = N_Y(t_i, X_{t_i}, Â_{t_i}) and Z_{t_i} = N_Z(t_i, X_{t_i}, Â_{t_i}). The tensors and
    the networks are on one device.

    Args:
        equation (FilteredFBSDE): The equation.
        t (torch.Tensor): [N+1] time grid.
        dt (float): Time step Δt.
        Ahat (torch.Tensor): [B, N+1, d] filter paths.
        dW_hat (torch.Tensor): [B, N, d] innovation increments.
        nn_Y (nn.Module): The network N_Y.
        nn_Z (nn.Module): The network N_Z, or None. Default None.

    Returns:
        X (torch.Tensor): [B, N+1, d_X] controlled state.
        Y (torch.Tensor): [B, N, d_Y] Y at t_0, ..., t_{N-1}.
        Z (torch.Tensor): [B, N, d_Y, d] Z at t_0, ..., t_{N-1}, or None without N_Z.
    """
    M, N, d = dW_hat.shape
    X = torch.zeros(M, N + 1, equation.d_X, device=Ahat.device)
    Y = torch.empty(M, N, equation.d_Y, device=Ahat.device)
    Z = None if nn_Z is None else torch.empty(M, N, equation.d_Y, d, device=Ahat.device)
    X[:, 0] = equation.X0
    nn_Y.eval()
    if nn_Z is not None:
        nn_Z.eval()
    for i in range(N):
        t_i = t[i].repeat(M).unsqueeze(1)
        inputs = torch.cat([t_i, X[:, i], Ahat[:, i]], dim=1)
        with torch.no_grad():
            Y[:, i] = nn_Y(inputs)
            if nn_Z is not None:
                Z[:, i] = nn_Z(inputs).reshape(M, equation.d_Y, d)
        if equation.d_X:
            X[:, i + 1] = equation.step(t_i, X[:, i], Ahat[:, i], Y[:, i], None if Z is None else Z[:, i],
                                        dW_hat[:, i], dt)
    return X, Y, Z


def _check_grids(solver_config, simulator, filter_net):
    """Raise a ValueError if the time grids of the simulator, the filter network and `solver_config` differ."""
    for name, grid in (('simulator', simulator), ('filter_net', filter_net)):
        if grid.N != solver_config.N or not np.isclose(grid.T, solver_config.T):
            raise ValueError(f'the time grid of {name} (N = {grid.N}, T = {grid.T}) differs from that of '
                             f'solver_config (N = {solver_config.N}, T = {solver_config.T})')


class _PicardSolver(UncoupledFBSDESolver):
    """The uncoupled solver of dim-fbsde, which also stores the weights of N_Z after each Picard iteration."""

    def __init__(self, *args, **kwargs):
        """Initialize the solver with the arguments of `UncoupledFBSDESolver`."""
        super().__init__(*args, **kwargs)
        self.nn_Z_states = []

    def _train_networks(self, Y_prev, Z_prev):
        """Train the networks as the uncoupled solver does, then store the weights of N_Z."""
        losses = super()._train_networks(Y_prev, Z_prev)
        self.nn_Z_states.append(None if self.nn_Z is None else copy.deepcopy(self.nn_Z.state_dict()))
        return losses


class FilteredSolver(CoupledFBSDESolver):
    """
    Deep Picard iteration on the forward state (X, Â), with the filter along simulated observations.

    Each outer iteration

        1. simulates M new paths of F,
        2. computes the filter and the innovation increments,
        3. simulates X by `simulate_forward` with the current networks,
        4. runs `solver_config.picard_iterations` Picard iterations along these paths.

    The number of outer iterations is `solver_config.global_iterations`. It is 1 for an uncoupled system.
    """

    def __init__(self, equation: FilteredFBSDE, solver_config, training_config, nn_Y: torch.nn.Module,
                 simulator, filter_net: torch.nn.Module, nn_Z: torch.nn.Module = None):
        """
        Initialize the solver.

        Args:
            equation (FilteredFBSDE): The equation.
            solver_config (SolverConfig): Configuration of the dim-fbsde solvers. Its `z_method` is set
                to 'regression' with N_Z and to 'none' without N_Z.
            training_config (TrainingConfig): Configuration of the training of the networks.
            nn_Y (nn.Module): The network N_Y.
            simulator: Simulator of (A, F).
            filter_net (nn.Module): The filter network, a trained `FilterRNN` or an `ExactFilter`.
            nn_Z (nn.Module): The network N_Z, for Z by regression. Default None, for no Z.

        Raises:
            ValueError: If the time grids of the simulator, the filter network and `solver_config` differ.
        """
        _check_grids(solver_config, simulator, filter_net)
        solver_config = dataclasses.replace(solver_config, z_method='none' if nn_Z is None else 'regression')
        super().__init__(equation, solver_config, training_config, nn_Y, nn_Z=nn_Z)
        self.inner_solver = _PicardSolver(equation, solver_config, training_config, nn_Y, nn_Z=nn_Z)
        self.simulator, self.filter_net = simulator, filter_net
        self.history = []

    def solve(self) -> dict:
        """
        Run the outer iterations and record the history.

        `history` is a list with one dict per Picard iteration, with the keys

            outer (int): Outer iteration, from 1.
            iteration (int): Picard iteration within the outer iteration, from 1.
            error (float): Root mean square change of Y.
            nn_Y_state (dict): Weights of N_Y after the iteration.
            nn_Z_state (dict): Weights of N_Z after the iteration, or None without N_Z.

        Returns:
            dict: The solution of the coupled solver of dim-fbsde.
        """
        solution = super().solve()
        K = self.cfg.picard_iterations
        self.history = [{'outer': i // K + 1, 'iteration': i % K + 1, 'error': record['error'],
                         'nn_Y_state': record['nn_Y_state'], 'nn_Z_state': nn_Z_state}
                        for i, (record, nn_Z_state) in enumerate(zip(self.inner_solver.history,
                                                                     self.inner_solver.nn_Z_states))]
        return solution

    def _simulate_coupled_forward(self):
        """
        Simulate the forward paths (X, Â) along new observations with the current networks.

        Returns:
            x (torch.Tensor): [M, N+1, d_X + d] forward paths (X, Â).
            dW_hat (torch.Tensor): [M, N, d] innovation increments.
        """
        M, N = self.cfg.num_paths, self.cfg.N
        _, dF = self.simulator.simulate_paths(M)
        Ahat = filter_paths(self.filter_net, dF, self.simulator.Ahat0)
        dW_hat = self.simulator.innovation_increments(dF, Ahat[:, :-1])
        Ahat = torch.tensor(Ahat, dtype=torch.float32, device=self.device)
        dW_hat = torch.tensor(dW_hat, dtype=torch.float32, device=self.device)
        t = torch.linspace(0, self.cfg.T, N + 1, device=self.device)
        X, _, _ = simulate_forward(self.eqn, t, self.cfg.dt, Ahat, dW_hat, self.nn_Y, self.nn_Z)
        return torch.cat([X, Ahat], dim=2), dW_hat
