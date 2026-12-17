"""
The FBSDE of the method, on the forward state (X, Â).

On the uniform time grid t_i = i Δt, i = 0, ..., N, with Δt = T/N, the equation is

    dX_t = μ(t, X_t, Â_t, Y_t, Z_t) dt + σ(t, X_t, Â_t, Y_t, Z_t) dŴ_t,   X_0 given,
    −dY_t = f(t, X_t, Â_t, Y_t, Z_t) dt − Z_t dŴ_t,   Y_T = Φ(X_T, Â_T).

Shapes: B is the number of paths in a batch, d the dimension of A, d_X of X and d_Y of Y.

A new example defines a subclass of `FilteredFBSDE`. The subclass passes to `FilteredFBSDE.__init__`

    d                       dimension of A
    d_Y                     dimension of Y
    X0                      [d_X] initial value X_0; None without a controlled state, so that d_X = 0

and defines the methods

    f(t, X, Ahat, Y, Z)                     driver f, [B, d_Y]
    Phi(X, Ahat)                            terminal condition Φ, [B, d_Y]
    mu(t, X, Ahat, Y, Z)                    drift μ of X, [B, d_X]; needed if d_X > 0
    sigma(t, X, Ahat, Y, Z)                 diffusion σ of X, [B, d_X, d], or None; default None
    step(t, X, Ahat, Y, Z, dW_hat, dt)      next value of X, [B, d_X]; default the Euler–Maruyama
                                            step X + μ Δt + σ ΔŴ; an override returns a new tensor

with the arguments

    X       [B, d_X] controlled state
    Ahat    [B, d] filter Â
    Y       [B, d_Y] backward state
    Z       [B, d_Y, d] Z, or None without N_Z
    dW_hat  [B, d] innovation increment ΔŴ
    dt      time step Δt
    t       time, [B, 1] in `mu`, `sigma` and `step`, and a scalar tensor in `f`
"""

import numpy as np
import torch

from dim_fbsde.equations.base import FBSDE


class FilteredFBSDE(FBSDE):
    """
    FBSDE with forward state (X, Â), in the interface of the dim-fbsde solvers.

    A subclass defines f and Φ and, with a controlled state X, μ and σ (see the module docstring).
    `driver`, `terminal_condition`, `drift` and `diffusion` implement the abstract FBSDE of dim-fbsde on
    the packed state x = (X, Â). `driver` and `terminal_condition` evaluate f and Φ. `drift` and
    `diffusion` are not used: the forward paths are not simulated from a drift and a diffusion of x,
    because Â is computed by the filter along simulated observations and ΔŴ from the innovations.
    `FilteredSolver` computes these paths and simulates X along them with `step`. The two methods
    raise NotImplementedError.
    """

    def __init__(self, d: int, d_Y: int, X0=None, device: str = 'cpu'):
        """
        Initialize the equation.

        Args:
            d (int): Dimension of A, F and Ŵ.
            d_Y (int): Dimension of Y.
            X0 (np.ndarray): [d_X] initial value X_0. Default None, for no controlled state (d_X = 0).
            device (str): Torch device. Default 'cpu'.
        """
        X0 = np.zeros(0) if X0 is None else np.asarray(X0, dtype=float)
        self.d, self.d_X, self.d_Y = d, len(X0), d_Y
        super().__init__(dim_x=self.d_X + d, dim_y=d_Y, dim_w=d, x0=list(X0) + [0.0] * d, device=device)
        self.X0 = torch.tensor(X0, dtype=torch.float32, device=device)

    def mu(self, t, X, Ahat, Y, Z):
        """
        Return the drift μ of X.

        Args:
            t (torch.Tensor): [B, 1] time.
            X (torch.Tensor): [B, d_X] controlled state.
            Ahat (torch.Tensor): [B, d] filter Â.
            Y (torch.Tensor): [B, d_Y] backward state.
            Z (torch.Tensor): [B, d_Y, d] Z, or None without N_Z.

        Returns:
            torch.Tensor: [B, d_X] drift.
        """
        raise NotImplementedError

    def sigma(self, t, X, Ahat, Y, Z):
        """
        Return the diffusion σ of X, with the arguments of `mu`.

        Returns:
            torch.Tensor: [B, d_X, d] diffusion, or None for no diffusion. The default returns None.
        """
        return None

    def f(self, t, X, Ahat, Y, Z):
        """
        Return the driver f, with the arguments of `mu` and t a scalar tensor.

        Returns:
            torch.Tensor: [B, d_Y] driver.
        """
        raise NotImplementedError

    def Phi(self, X, Ahat):
        """
        Return the terminal condition Φ.

        Args:
            X (torch.Tensor): [B, d_X] controlled state.
            Ahat (torch.Tensor): [B, d] filter Â.

        Returns:
            torch.Tensor: [B, d_Y] terminal values.
        """
        raise NotImplementedError

    def step(self, t, X, Ahat, Y, Z, dW_hat, dt: float):
        """
        Compute X at the next time by the Euler–Maruyama step X + μ Δt + σ ΔŴ.

        An override returns a new tensor and leaves its arguments unchanged.

        Args:
            t, X, Ahat, Y, Z: As in `mu`.
            dW_hat (torch.Tensor): [B, d] innovation increment ΔŴ.
            dt (float): Time step Δt.

        Returns:
            torch.Tensor: [B, d_X] next value of X.
        """
        X_next = X + self.mu(t, X, Ahat, Y, Z) * dt
        sigma = self.sigma(t, X, Ahat, Y, Z)
        if sigma is not None:
            X_next = X_next + (sigma @ dW_hat.unsqueeze(-1)).squeeze(-1)
        return X_next

    def drift(self, t, x, y, z, **kwargs):
        """Raise NotImplementedError; the forward paths come from the filter and `step`."""
        raise NotImplementedError('the forward paths are simulated by FilteredSolver')

    def diffusion(self, t, x, y, z, **kwargs):
        """Raise NotImplementedError; the forward paths come from the filter and `step`."""
        raise NotImplementedError('the forward paths are simulated by FilteredSolver')

    def driver(self, t, x, y, z, **kwargs):
        """Return f(t, X, Â, Y, Z) at the packed state x = (X, Â)."""
        return self.f(t, x[:, :self.d_X], x[:, self.d_X:], y, z)

    def terminal_condition(self, x, **kwargs):
        """Return Φ(X, Â) at the packed state x = (X, Â)."""
        return self.Phi(x[:, :self.d_X], x[:, self.d_X:])
