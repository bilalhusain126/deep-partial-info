"""
Z by regression in the coupled solver, on the execution example with an Ornstein–Uhlenbeck factor.

The optimal rate is ν*_t = (2a)⁻¹ (R(t) Â_t + P(t) q_t). Its martingale part is (2a)⁻¹ R(t) dÂ_t, with
dÂ_t = −κ Â_t dt + Σ_t η⁻⊤ dŴ_t. Then Z_t = (2a)⁻¹ R(t) Σ_t η⁻⊤, the same on every path.

Shapes: B is the number of paths, N the number of time steps and d = `D` the number of assets.
"""

import numpy as np
import torch
from dim_fbsde.config import SolverConfig, TrainingConfig
from dim_fbsde.nets.mlp import MLP

from deep_partial_info import ExactFilter, FilteredSolver, filter_paths, simulate_forward
from deep_partial_info.execution import ExecutionFBSDE, OUClosedForm, OUParameters, OUSimulator
from deep_partial_info.simulator import innovation_increments

D, N = 2, 100


def closed_form_Z(closed_form: OUClosedForm) -> np.ndarray:
    """Return Z = (2a)⁻¹ R Σ η⁻⊤ [N+1, d, d] on the time grid."""
    params = closed_form.params
    return np.linalg.inv(2.0 * params.a) @ closed_form.R @ closed_form.Sigma @ np.linalg.inv(params.eta).T


def relative_error(Z, Z_exact) -> float:
    """Return the relative L2 error of Z [B, N, d, d] or [N, d, d] against `Z_exact` [N, d, d]."""
    return float(np.sqrt(((Z - Z_exact) ** 2).sum((-2, -1)).mean() / (Z_exact ** 2).sum((-2, -1)).mean()))


def test_closed_form_Z():
    """Check the closed-form Z against E[(ν*_{t_{k+1}} − ν*_{t_k}) ΔŴ_k⊤] / Δt on simulated paths."""
    params = OUParameters(d=D)
    closed_form = OUClosedForm(params, N)
    _, dF = OUSimulator(params, N, seed=5).simulate_paths(50_000)
    _, nu, Ahat = closed_form.simulate_optimal(dF)
    dW_hat = innovation_increments(dF, Ahat[:, :-1], closed_form.dt, params.eta)
    Z_regression = np.einsum('bki,bkj->kij', nu[:, 1:] - nu[:, :-1], dW_hat[:, :-1]) / len(dF) / closed_form.dt
    assert relative_error(Z_regression, closed_form_Z(closed_form)[:N - 1]) < 0.05


def learned_Z_error(paths: int, outer: int, epochs: int) -> float:
    """Learn Z with the exact filter and return its relative error against the closed-form Z on test paths."""
    torch.manual_seed(0)
    params = OUParameters(d=D)
    closed_form = OUClosedForm(params, N)
    filter_net = ExactFilter(closed_form)
    steps = epochs * int(np.ceil(N * paths / 1000))
    solver_config = SolverConfig(T=params.T, N=N, num_paths=paths, picard_iterations=1, global_iterations=outer)
    training_config = TrainingConfig(batch_size=1000, epochs=epochs, learning_rate=3e-4,
                                     lr_decay_step=max(1, steps // 4), lr_decay_rate=0.9, verbose=False)
    solver = FilteredSolver(ExecutionFBSDE(params), solver_config, training_config, MLP(1 + 2 * D, D, [64] * 3),
                            OUSimulator(params, N, seed=1), filter_net, nn_Z=MLP(1 + 2 * D, D * D, [64] * 3))
    solver.solve()

    _, dF = OUSimulator(params, N, seed=2).simulate_paths(2000)
    Ahat = filter_paths(filter_net, dF, closed_form.Ahat0)
    dW_hat = innovation_increments(dF, Ahat[:, :-1], closed_form.dt, params.eta)
    to_tensor = lambda x: torch.tensor(x, dtype=torch.float32)
    _, _, Z = simulate_forward(ExecutionFBSDE(params), to_tensor(closed_form.t), closed_form.dt, to_tensor(Ahat),
                               to_tensor(dW_hat), solver.nn_Y, solver.nn_Z)
    return relative_error(Z.numpy(), closed_form_Z(closed_form)[:N])


def test_learned_Z():
    """Check the learned Z at a tiny budget against the closed-form Z, with a loose tolerance."""
    error = learned_Z_error(paths=1000, outer=3, epochs=2)
    assert error < 0.75, error


if __name__ == '__main__':
    test_closed_form_Z()
    test_learned_Z()
    print(f'learned Z, 10000 paths, 10 outer iterations: relative error {learned_Z_error(10_000, 10, 4):.4f}')
