"""
deep-partial-info: stochastic control with a latent factor by a learned filter and deep Picard iteration.

Modules of the method:

    simulator       simulation of the latent factor A and the observations F
    learned_filter  the learned filter
    fbsde           the FBSDE on the forward state (X, Â)
    deep_picard     deep Picard iteration
    metrics         the relative L2 error
    plotting        the figures of the paper

Examples of the paper:

    execution       optimal execution, with an Ornstein–Uhlenbeck or a Markov chain factor
    portfolio       portfolio selection with an Ornstein–Uhlenbeck factor
"""

from .simulator import Simulator
from .learned_filter import FilterRNN, FilterTrainer, ExactFilter, filter_paths
from .fbsde import FilteredFBSDE
from .deep_picard import FilteredSolver, simulate_forward
from .metrics import relative_l2
from . import execution, portfolio, plotting

__all__ = ["Simulator", "FilterRNN", "FilterTrainer", "ExactFilter", "filter_paths", "FilteredFBSDE",
           "FilteredSolver", "simulate_forward", "relative_l2", "execution", "portfolio", "plotting"]
