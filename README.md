# deep-partial-info

PyTorch code of the paper "Learning to Filter and Control: A Deep FBSDE Approach to Partial
Information" (Husain and Jaimungal, 2026).

The code solves stochastic control problems in which the dynamics depend on a latent factor that the
agent does not observe. A recurrent neural network learns the filter of the factor from simulated
paths. Deep Picard iteration then solves the forward-backward stochastic differential equation
(FBSDE) that characterizes the optimal control, with the learned filter in place of the exact one.
The method is in Section 2 of the paper. The FBSDE solvers come from
[dim-fbsde](https://github.com/bilalhusain126/dim-fbsde).

## Setting

The latent factor is $A_t \in \mathbb{R}^d$. The agent observes $F_t \in \mathbb{R}^d$, with

$$
dF_t = A_t \, dt + \eta_t \, dW_t ,
$$

where $W$ is a Brownian motion and $\eta_t$ is invertible. With the filter
$\widehat{A}_t = \mathbb{E}[A_t \mid F_s, s \le t]$ and the innovation process
$d\widehat{W}_t = \eta_t^{-1} (dF_t - \widehat{A}_t \, dt)$, the optimal control is characterized by an
FBSDE of the form

$$
\begin{aligned}
dX_t &= \mu(t, X_t, \widehat{A}_t, Y_t, Z_t) \, dt + \sigma(t, X_t, \widehat{A}_t, Y_t, Z_t) \, d\widehat{W}_t , \\
-dY_t &= f(t, X_t, \widehat{A}_t, Y_t, Z_t) \, dt - Z_t \, d\widehat{W}_t , \qquad Y_T = \Phi(X_T, \widehat{A}_T) ,
\end{aligned}
$$

where $X$ is a controlled state. The system is coupled if the forward equation depends on $Y$ or $Z$.
As in the paper, the control affects neither $A$ nor $F$, so the filter is learned first, and the
optimal control depends on $A$ only through the filter.

## Installation

```bash
pip install git+https://github.com/bilalhusain126/deep-partial-info.git
```

Python 3.10 or later is required. For development:

```bash
git clone https://github.com/bilalhusain126/deep-partial-info.git
cd deep-partial-info
pip install -e ".[notebooks,test]"
python -m pytest tests
```

## Quick start

The execution example with an Ornstein–Uhlenbeck factor and $d = 2$ assets, at a small budget. It
runs in about two minutes on a laptop CPU.

```python
import torch
from dim_fbsde.config import SolverConfig, TrainingConfig
from dim_fbsde.nets.mlp import MLP
from deep_partial_info import FilterRNN, FilterTrainer, FilteredSolver
from deep_partial_info.execution import (OUParameters, OUSimulator, OUClosedForm, ExecutionFBSDE,
                                         ClosedFormComparison)

torch.manual_seed(0)
d, N = 2, 100
params = OUParameters(d=d)                     # the parameters of the paper
closed_form = OUClosedForm(params, N)          # Kalman–Bucy filter and optimal rate

# 1. Learn the filter from simulated paths of (A, F)
filter_net = FilterRNN(d, N)
FilterTrainer(OUSimulator(params, N, seed=0), filter_net, batch=256).train(steps=2000, verbose=False)

# 2. Solve the coupled FBSDE by deep Picard iteration with the learned filter
solver_config = SolverConfig(T=params.T, N=N, num_paths=2000, picard_iterations=1, global_iterations=5)
training_config = TrainingConfig(batch_size=1000, epochs=4, learning_rate=3e-4, verbose=False)
solver = FilteredSolver(ExecutionFBSDE(params), solver_config, training_config, MLP(1 + 2 * d, d, [64, 64, 64]),
                        OUSimulator(params, N, seed=1), filter_net)
solver.solve()

# 3. Compare with the optimal rate on test paths
paths = OUSimulator(params, N, seed=2).simulate_paths(5000)
result = ClosedFormComparison(closed_form, filter_net, paths).evaluate(solver.nn_Y)
print(f"control error {result['err_nu']:.4f}, relative value loss {result['value_gap']:.1e}")
```

## Package

```
deep_partial_info/
├── simulator.py          base class of the simulators of (A, F)
├── learned_filter.py     filter network, its training, and the exact filter with the same interface
├── fbsde.py              the FBSDE on (X, Â)
├── deep_picard.py        deep Picard iteration with the filter
├── metrics.py            relative L2 error
├── plotting.py           figures of the paper
├── execution/            optimal execution, Section 3 of the paper
│   ├── model.py              parameters, FBSDE and closed form shared by the factors
│   ├── ou_factor.py          Ornstein–Uhlenbeck factor, with the Kalman–Bucy filter
│   ├── markov_factor.py      Markov chain factor, with the Wonham filter
│   └── comparison.py         comparison with the optimal rate
└── portfolio/            portfolio selection, Section 4 of the paper
    ├── model.py              parameters, simulator and FBSDE
    ├── closed_form.py        closed-form solution
    └── comparison.py         comparison with the optimal fractions
```

A new example provides a subclass of `Simulator`, a subclass of `FilteredFBSDE` and, optionally, a
closed form for the comparison. The module docstrings of `simulator`, `fbsde` and `deep_picard`
specify the interface.

## Notebooks

The notebooks run each example with $d = 3$ assets, the parameters of the paper and smaller training
budgets. Each takes about 10 minutes on a laptop CPU.

- `execution.ipynb`: execution with an Ornstein–Uhlenbeck factor
- `markov.ipynb`: execution with a Markov chain factor
- `portfolio.ipynb`: portfolio selection

## Citation

```bibtex
@article{husain2026learning,
  author  = {Husain, Bilal Saleh and Jaimungal, Sebastian},
  title   = {Learning to Filter and Control: A Deep {FBSDE} Approach to Partial Information},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

MIT. See `LICENSE`.
