"""
Optimal execution of d assets whose price drift is a latent factor.

The factor is an Ornstein–Uhlenbeck process (module `ou_factor`) or a Markov chain (module `markov_factor`).
"""

from .model import Parameters, ExecutionFBSDE, ClosedForm
from .ou_factor import OUParameters, OUSimulator, OUClosedForm
from .markov_factor import MarkovParameters, MarkovSimulator, MarkovClosedForm
from .comparison import ClosedFormComparison, terminal_wealth

__all__ = ["Parameters", "ExecutionFBSDE", "ClosedForm", "OUParameters", "OUSimulator", "OUClosedForm",
           "MarkovParameters", "MarkovSimulator", "MarkovClosedForm", "ClosedFormComparison", "terminal_wealth"]
