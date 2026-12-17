"""
The learned filter.

A recurrent network N_A maps the observed increments ΔF_0, ..., ΔF_{i-1} to an estimate of A_{t_i}.
It is trained by minimizing the mean squared error against simulated A_{t_i}. Over functions of the
observed path, the minimizer is the filter Â_{t_i} = E[A_{t_i} | ΔF_0, ..., ΔF_{i-1}].

Shapes: B is the number of paths in a batch, N the number of time steps and d the dimension of A and F.
"""

import numpy as np
import torch
import torch.nn as nn


class FilterRNN(nn.Module):
    """
    The filter network N_A, a one-layer GRU followed by feedforward SiLU layers and a linear output.

    The input at t_i is (ΔF_{i-1} / √Δt, t_i). The output is the estimate of A_{t_i}, i = 1, ..., N.
    """

    def __init__(self, d: int, N: int = 100, T: float = 1.0, hidden: int = None, head_hidden: tuple = None):
        """
        Initialize the network.

        Args:
            d (int): Dimension of A and F.
            N (int): Number of time steps. Default 100.
            T (float): Horizon. Default 1.0.
            hidden (int): Size of the GRU state. Default max(64, 4d).
            head_hidden (tuple): Widths of the feedforward layers. Default (hidden, hidden).
        """
        super().__init__()
        hidden = max(64, 4 * d) if hidden is None else hidden
        head_hidden = (hidden, hidden) if head_hidden is None else head_hidden
        self.d, self.N, self.T = d, N, T
        self.dt = T / N
        self.rnn = nn.GRU(input_size=d + 1, hidden_size=hidden, batch_first=True)
        head_layers, in_width = [], hidden
        for out_width in head_hidden:
            head_layers += [nn.Linear(in_width, out_width), nn.SiLU()]
            in_width = out_width
        head_layers.append(nn.Linear(in_width, d))
        self.head = nn.Sequential(*head_layers)

    def forward(self, dF: torch.Tensor) -> torch.Tensor:
        """
        Estimate A at t_1, ..., t_N from the observed increments.

        Args:
            dF (torch.Tensor): [B, N, d] observed increments.

        Returns:
            torch.Tensor: [B, N, d] estimates of A at t_1, ..., t_N.
        """
        B = dF.shape[0]
        time_feature = torch.linspace(self.dt, self.T, self.N, device=dF.device).expand(B, self.N).unsqueeze(-1)
        hidden_states, _ = self.rnn(torch.cat([dF / self.dt ** 0.5, time_feature], dim=-1))
        return self.head(hidden_states)


class FilterTrainer:
    """Training of the filter network by Adam, on new simulated paths at every step."""

    def __init__(self, simulator, filter_net: FilterRNN, lr: float = 1e-3, batch: int = 1024,
                 lr_step: int = 16_000, lr_gamma: float = 0.3, device: str = 'cpu'):
        """
        Initialize the optimizer and its learning rate schedule.

        Args:
            simulator: Simulator of (A, F).
            filter_net (FilterRNN): The filter network.
            lr (float): Initial learning rate. Default 1e-3.
            batch (int): Number M_A of paths per step. Default 1024.
            lr_step (int): Number of steps between reductions of the learning rate. Default 16000.
            lr_gamma (float): Factor of each reduction. Default 0.3.
            device (str): Torch device of the training and the simulation. Default 'cpu'.

        Raises:
            ValueError: If the time grids of the simulator and the filter network differ.
        """
        if simulator.N != filter_net.N or not np.isclose(simulator.T, filter_net.T):
            raise ValueError(f'the time grid of the simulator (N = {simulator.N}, T = {simulator.T}) differs '
                             f'from that of filter_net (N = {filter_net.N}, T = {filter_net.T})')
        self.simulator, self.filter_net, self.batch = simulator, filter_net.to(device), batch
        self.device = device
        self.optimizer = torch.optim.Adam(filter_net.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=lr_step, gamma=lr_gamma)

    def train(self, steps: int = 64_000, log_every: int = 500, verbose: bool = True) -> list:
        """
        Run the optimization steps, each on a batch of newly simulated paths.

        Args:
            steps (int): Number K_A of steps. Default 64000.
            log_every (int): Number of steps over which the loss is averaged. Default 500.
            verbose (bool): Print the averaged loss. Default True.

        Returns:
            list: The loss averaged over each block of `log_every` steps.
        """
        self.filter_net.train()
        losses, block_loss = [], 0.0
        for step in range(1, steps + 1):
            A, dF = self.simulator.simulate_paths(self.batch, self.device)
            loss = torch.mean((self.filter_net(dF) - A[:, 1:]) ** 2)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            block_loss += loss.item()
            if step % log_every == 0:
                losses.append(block_loss / log_every)
                block_loss = 0.0
                if verbose:
                    print(f"step {step:5d}  train MSE {losses[-1]:.5f}", flush=True)
        return losses


def filter_paths(filter_net: nn.Module, dF: np.ndarray, Ahat0) -> np.ndarray:
    """
    Run a filter along observed increments and prepend its initial value.

    The filter runs on its own device.

    Args:
        filter_net (nn.Module): The filter network, a trained `FilterRNN` or an `ExactFilter`.
        dF (np.ndarray): [B, N, d] observed increments.
        Ahat0 (np.ndarray): [d] initial value Â_0 of the filter.

    Returns:
        np.ndarray: [B, N+1, d] filter at t_0, ..., t_N.
    """
    filter_net.eval()
    device = next(filter_net.parameters(), torch.empty(0)).device
    with torch.no_grad():
        Ahat = filter_net(torch.tensor(dF, dtype=torch.float32, device=device)).cpu().numpy()
    initial_value = np.broadcast_to(np.asarray(Ahat0, dtype=float), (dF.shape[0], 1, dF.shape[2]))
    return np.concatenate([initial_value, Ahat], axis=1)


class ExactFilter(nn.Module):
    """The exact filter `closed_form.filter` of a closed form, with the interface of `FilterRNN`."""

    def __init__(self, closed_form):
        """
        Initialize the filter.

        Args:
            closed_form: Closed form with attributes `N` and `T` and a method `filter(dF)` that returns
                the filter [B, N+1, d] at t_0, ..., t_N.
        """
        super().__init__()
        self.closed_form = closed_form
        self.N, self.T = closed_form.N, closed_form.T

    def forward(self, dF: torch.Tensor) -> torch.Tensor:
        """
        Compute the exact filter at t_1, ..., t_N, in double precision.

        Args:
            dF (torch.Tensor): [B, N, d] observed increments.

        Returns:
            torch.Tensor: [B, N, d] filter at t_1, ..., t_N, in the dtype and on the device of dF.
        """
        Ahat = self.closed_form.filter(dF.detach().cpu().numpy().astype(float))[:, 1:]
        return torch.tensor(Ahat, dtype=dF.dtype, device=dF.device)
