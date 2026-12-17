"""
Simulation of the latent factor A and the observations F on the time grid t_i = i Δt, i = 0, ..., N.

Shapes: n is the number of paths requested from `simulate_paths`, B the number of paths of an input
array, N the number of time steps and d the dimension of A and F.

A new example provides a simulator with the interface below. `Simulator` implements all of it except
`_simulate`.

    simulate_paths(n, device=None)      (A, dF), with A [n, N+1, d] on the grid and dF [n, N, d] the
                                        increments ΔF_i = F_{t_{i+1}} − F_{t_i}; numpy arrays with
                                        device None, otherwise float32 tensors on device
    N, dt, T                            number of time steps, time step and horizon
    Ahat0                               [d] initial value Â_0 = E[A_0] of the filter
    innovation_increments(dF, Ahat)     [B, N, d] innovation increments
                                        ΔŴ_i = η_{t_i}⁻¹ (ΔF_i − Â_{t_i} Δt), with Ahat [B, N, d]
                                        the filter at t_0, ..., t_{N-1}

The seed of the random number generators is a required argument of the simulator. `Simulator`
computes the innovation increments from a constant volatility η, `eta`.
"""

import numpy as np
import torch


def innovation_increments(dF: np.ndarray, Ahat: np.ndarray, dt: float, eta: np.ndarray) -> np.ndarray:
    """
    Compute the innovation increments ΔŴ_i = η⁻¹ (ΔF_i − Â_{t_i} Δt) for a constant volatility η.

    Args:
        dF (np.ndarray): [B, N, d] observation increments.
        Ahat (np.ndarray): [B, N, d] filter at t_0, ..., t_{N-1}.
        dt (float): Time step Δt.
        eta (np.ndarray): [d, d] observation volatility η.

    Returns:
        np.ndarray: [B, N, d] innovation increments.
    """
    return (dF - Ahat * dt) @ np.linalg.inv(eta).T


class Sampler:
    """
    Source of random draws and constant tensors for the `_simulate` method of a simulator.

    `Simulator.simulate_paths` creates a sampler and passes it to `_simulate`. The sampler holds the
    random number generator, seeded once per simulator so that a seed gives the same paths, the torch
    device, and the dtype: float64 for the numpy paths and float32 for training. A simulator draws its
    noise with `normal` (the Brownian increments) and `uniform` (the switches of the Markov chain
    factor), and converts its parameters with `tensor`, so that it never handles the generator, the
    device or the dtype itself.
    """

    def __init__(self, dtype: torch.dtype, device: str, generator: torch.Generator):
        """
        Initialize the sampler.

        Args:
            dtype (torch.dtype): Data type of the tensors.
            device (str): Torch device of the tensors.
            generator (torch.Generator): Random number generator on `device`.
        """
        self.dtype, self.device, self.generator = dtype, device, generator

    def normal(self, *shape) -> torch.Tensor:
        """Draw standard normal variables of the given shape."""
        return torch.randn(*shape, dtype=self.dtype, device=self.device, generator=self.generator)

    def uniform(self, *shape) -> torch.Tensor:
        """Draw uniform variables on [0, 1) of the given shape."""
        return torch.rand(*shape, dtype=self.dtype, device=self.device, generator=self.generator)

    def tensor(self, x) -> torch.Tensor:
        """Convert an array or a number to a tensor of the sampler's dtype and device."""
        return torch.tensor(np.asarray(x), dtype=self.dtype, device=self.device)


class Simulator:
    """
    Base class of the simulators of (A, F).

    A subclass sets the attributes

        d       dimension of A
        Ahat0   [d] initial value Â_0 of the filter
        eta     [d, d] observation volatility η

    and defines `_simulate(n, sampler)`, which returns A [n, N+1, d] and ΔF [n, N, d] as tensors.
    """

    def __init__(self, T: float, N: int, seed: int):
        """
        Initialize the time grid and the random number generators.

        Args:
            T (float): Horizon.
            N (int): Number of time steps.
            seed (int): Seed of the random number generators.
        """
        self.T, self.N, self.dt = T, N, T / N
        self.seed = seed
        self._generators = {}

    def simulate_paths(self, n: int, device: str = None):
        """
        Simulate n paths of A on the time grid and the increments ΔF_i = F_{t_{i+1}} − F_{t_i}.

        Args:
            n (int): Number of paths.
            device (str): Torch device ('cuda', 'mps', 'cpu') of float32 tensors, or None for numpy
                arrays simulated in double precision on the CPU. None and each device have their own
                random stream, seeded by `seed`. Default None.

        Returns:
            A (np.ndarray or torch.Tensor): [n, N+1, d] latent factor.
            dF (np.ndarray or torch.Tensor): [n, N, d] observation increments.
        """
        on_device = device is not None
        generator = self._generator(device)
        device = device if on_device else 'cpu'
        dtype = torch.float32 if on_device else torch.float64
        A, dF = self._simulate(n, Sampler(dtype, device, generator))
        return (A, dF) if on_device else (A.numpy(), dF.numpy())

    def innovation_increments(self, dF: np.ndarray, Ahat: np.ndarray) -> np.ndarray:
        """
        Compute the innovation increments ΔŴ_i = η⁻¹ (ΔF_i − Â_{t_i} Δt) with the constant volatility η.

        Args:
            dF (np.ndarray): [B, N, d] observation increments.
            Ahat (np.ndarray): [B, N, d] filter at t_0, ..., t_{N-1}.

        Returns:
            np.ndarray: [B, N, d] innovation increments.
        """
        return innovation_increments(dF, Ahat, self.dt, self.eta)

    def _simulate(self, n: int, sampler: Sampler):
        """Simulate n paths of (A, ΔF) as tensors, with the draws of `sampler`."""
        raise NotImplementedError

    def _generator(self, device: str) -> torch.Generator:
        """Return the random number generator of `device`, or of the numpy paths for None, seeded by `seed`."""
        key = 'numpy' if device is None else str(torch.device(device))
        if key not in self._generators:
            self._generators[key] = torch.Generator(device='cpu' if device is None else device)
            self._generators[key].manual_seed(self.seed)
        return self._generators[key]
