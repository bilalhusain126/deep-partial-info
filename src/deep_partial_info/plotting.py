"""
Plot style and the figures of the paper, drawn from plain arrays.

In the figures, each sample path takes a colour in `PATHS`. The exact filter and the optimal control
are wide light bands in that colour. The learned filter and control are thin lines in its darker
shade, and the latent factor is a thin faint line.

Shapes: B is the number of sample paths, B_test the number of test paths, N the number of time steps
and d the dimension of A.
"""

import matplotlib as mpl
import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np

LEARNED = "#4C72B0"      # steel blue
PATHS = (LEARNED, "#C0657A")   # one colour per sample path: steel blue, rose


def darker(colour, factor: float = 0.65):
    """
    Scale a colour towards black, for the learned line over the exact band.

    Args:
        colour (str): Matplotlib colour.
        factor (float): Factor applied to each RGB channel. Default 0.65.

    Returns:
        tuple: RGB channels of the darker colour.
    """
    return tuple(factor * channel for channel in mc.to_rgb(colour))


def use_style():
    """Set a serif (STIX) matplotlib style for all subsequent figures."""
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def plot_summary(t, A, Ahat_exact, Ahat_learned, control_exact, control_learned, wealth_exact, wealth_learned,
                 control_label: str, wealth_label: str, error_learned=None, error_exact=None,
                 error_label: str = r'$\varepsilon_u$ (%)', dimension_label: str = '$d$', asset: int = 0,
                 latent_alpha: float = 0.35):
    """
    Draw the summary of one example: filters, controls and the terminal wealth difference.

    The first len(`PATHS`) paths are drawn, in the styles of the module docstring. The panels are

        top left        the latent factor and the exact and learned filters
        top right       the optimal and learned controls
        bottom left     the control error against d, with one standard deviation as error bars
        bottom right    the histogram of the terminal wealth of the learned strategy minus that of
                        the optimal strategy, with its mean (solid) and zero (dashed)

    The figure is 2 × 2 if `error_learned` or `error_exact` is given. Otherwise the filter, control
    and histogram panels form one row.

    Args:
        t (np.ndarray): [N+1] time grid t_0, ..., t_N.
        A (np.ndarray): [B, N+1, d] latent factor.
        Ahat_exact (np.ndarray): [B, N+1, d] exact filter.
        Ahat_learned (np.ndarray): [B, N+1, d] learned filter.
        control_exact (np.ndarray): [B, N, d] optimal control at t_0, ..., t_{N-1}.
        control_learned (np.ndarray): [B, N, d] learned control at t_0, ..., t_{N-1}.
        wealth_exact (np.ndarray): [B_test] terminal wealth of the optimal strategy on each test path.
        wealth_learned (np.ndarray): [B_test] terminal wealth of the learned strategy on the same paths.
        control_label (str): Axis label of the control.
        wealth_label (str): Name of the terminal wealth in the histogram label.
        error_learned (tuple): (dimensions, mean, std) of the control error with the learned filter,
            as fractions, drawn in percent. Default None.
        error_exact (tuple): The same with the exact filter. Default None.
        error_label (str): Axis label of the control error. Default r'$\\varepsilon_u$ (%)'.
        dimension_label (str): Axis label of the dimension in the error panel. Default '$d$'.
        asset (int): Component drawn in the filter and control panels. Default 0.
        latent_alpha (float): Opacity of the latent factor. Default 0.35.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    with_error = error_learned is not None or error_exact is not None
    if with_error:
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.6), layout='constrained')
        (ax_filter, ax_control), (ax_error, ax_wealth) = axes
    else:
        fig, (ax_filter, ax_control, ax_wealth) = plt.subplots(1, 3, figsize=(6.5, 2.2), layout='constrained')
    fig.get_layout_engine().set(hspace=0.08, wspace=0.06)
    latent_line = dict(lw=0.7, alpha=latent_alpha)
    band = dict(lw=2.2, alpha=0.45)
    line = dict(lw=0.6)
    for path in range(min(A.shape[0], len(PATHS))):
        colour = PATHS[path]
        ax_filter.plot(t, A[path, :, asset], color=colour, **latent_line)
        ax_filter.plot(t, Ahat_exact[path, :, asset], color=colour, **band)
        ax_filter.plot(t, Ahat_learned[path, :, asset], color=darker(colour), **line)
        ax_control.plot(t[:-1], control_exact[path, :, asset], color=colour, **band)
        ax_control.plot(t[:-1], control_learned[path, :, asset], color=darker(colour), **line)
    ax_filter.set_ylabel(r'$A_t$, $\widehat{A}_t$'); ax_control.set_ylabel(control_label)
    for ax in (ax_filter, ax_control):
        ax.set_xlabel('$t$')
    if with_error:
        dimensions = set()
        for error, style, label in ((error_learned, dict(color=LEARNED, marker='o'), 'learned filter'),
                                    (error_exact, dict(color='k', ls='--', marker='s', markerfacecolor='none'),
                                     'exact filter')):
            if error is None:
                continue
            at, mean, std = error
            ax_error.errorbar(at, 100 * mean, yerr=100 * std, ms=2.5, capsize=1.5, lw=0.7, label=label, **style)
            dimensions |= set(at)
        dimensions = sorted(dimensions)
        ax_error.set_xscale('log'); ax_error.set_xticks(dimensions); ax_error.set_xticklabels(dimensions)
        ax_error.minorticks_off(); ax_error.set_xlabel(dimension_label); ax_error.set_ylabel(error_label)
        ax_error.legend()
    difference = wealth_learned - wealth_exact
    bins = np.linspace(*np.quantile(difference, [0.002, 0.998]), 70)
    ax_wealth.hist(difference, bins, density=True, color=LEARNED, alpha=0.45)
    ax_wealth.axvline(0.0, color='k', ls='--', lw=0.6)
    ax_wealth.axvline(difference.mean(), color='k', lw=0.6)
    ax_wealth.set_xlabel(f'{wealth_label}, learned $-$ optimal'); ax_wealth.set_ylabel('density')
    handles = [plt.Line2D([], [], color='0.5', **latent_line), plt.Line2D([], [], color='0.5', **band),
               plt.Line2D([], [], color='0.2', **line)] + [plt.Line2D([], [], color=colour, **band) for colour in PATHS]
    fig.legend(handles, ['latent factor', 'exact', 'learned', 'path 1', 'path 2'], loc='outside upper center', ncol=5)
    return fig


def _draw_iterations(ax, t, control_exact, control_by_iteration: dict, control_label: str, asset: int) -> list:
    """
    Draw one component of the control after each given iteration over the optimal control.

    Args:
        ax (matplotlib.axes.Axes): Axes to draw on.
        t (np.ndarray): [N+1] time grid t_0, ..., t_N.
        control_exact (np.ndarray): [N, d] optimal control at t_0, ..., t_{N-1}.
        control_by_iteration (dict): Learned control [N, d] by iteration.
        control_label (str): Axis label of the control.
        asset (int): Component drawn.

    Returns:
        list: The iterations drawn, in increasing order.
    """
    shown = sorted(control_by_iteration)
    shades = plt.colormaps['Blues'](0.35 + 0.65 * np.linspace(0.0, 1.0, len(shown)) ** 0.7)
    ax.plot(t[:-1], control_exact[:, asset], color='0.75', lw=3.5, label='optimal', zorder=1)
    for iteration, colour in zip(shown, shades):
        ax.plot(t[:-1], control_by_iteration[iteration][:, asset], color=colour, lw=0.4, label=str(iteration), zorder=2)
    ax.set_xlabel('$t$'); ax.set_ylabel(control_label)
    return shown


def plot_iterations(t, control_exact, control_by_iteration: dict, control_label: str, iteration_label: str,
                    asset: int = 0, figsize: tuple = (3.2, 2.4)):
    """
    Draw one component of the learned control along one path after each given iteration.

    The learned controls are thin lines from light to dark blue, over the optimal control as a wide
    grey band, with a legend above.

    Args:
        t (np.ndarray): [N+1] time grid t_0, ..., t_N.
        control_exact (np.ndarray): [N, d] optimal control at t_0, ..., t_{N-1}.
        control_by_iteration (dict): Learned control [N, d] by iteration.
        control_label (str): Axis label of the control.
        iteration_label (str): Title of the legend, the name of the iteration.
        asset (int): Component drawn. Default 0.
        figsize (tuple): Width and height of the figure in inches. Default (3.2, 2.4).

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    shown = _draw_iterations(ax, t, control_exact, control_by_iteration, control_label, asset)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], title=iteration_label, loc='outside upper center',
               ncol=len(shown) + 1, fontsize=8, title_fontsize=8, handlelength=1.2, columnspacing=0.8)
    return fig


def plot_iterations_pair(t, control_exact_left, control_by_iteration_left: dict, control_exact_right,
                         control_by_iteration_right: dict, control_label: str, iteration_label: str, asset: int = 0):
    """
    Draw two panels of `plot_iterations` side by side, with one shared legend above them.

    Args:
        t (np.ndarray): [N+1] time grid t_0, ..., t_N.
        control_exact_left (np.ndarray): [N, d] optimal control of the left panel.
        control_by_iteration_left (dict): Learned control [N, d] by iteration, left panel.
        control_exact_right (np.ndarray): [N, d] optimal control of the right panel.
        control_by_iteration_right (dict): Learned control [N, d] by iteration, right panel.
        control_label (str): Axis label of the control.
        iteration_label (str): Title of the legend, the name of the iteration.
        asset (int): Component drawn. Default 0.

    Returns:
        matplotlib.figure.Figure: The figure, sized for the text width.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), layout='constrained')
    for ax, control_exact, control_by_iteration in zip(
            axes, (control_exact_left, control_exact_right), (control_by_iteration_left, control_by_iteration_right)):
        _draw_iterations(ax, t, control_exact, control_by_iteration, control_label, asset)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], title=iteration_label, loc='outside upper center',
               ncol=len(labels))
    return fig


def plot_components(t, control_exact, control_learned, symbol: str):
    """
    Draw all components of the control along the first len(`PATHS`) paths, one panel per component.

    The panels are in two columns. The panel of asset i is labelled with `symbol`, superscript i and
    subscript t. The controls are drawn in the styles of the module docstring.

    Args:
        t (np.ndarray): [N+1] time grid t_0, ..., t_N.
        control_exact (np.ndarray): [B, N, d] optimal control at t_0, ..., t_{N-1}.
        control_learned (np.ndarray): [B, N, d] learned control at t_0, ..., t_{N-1}.
        symbol (str): LaTeX symbol of the control, for example r'\\pi'.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    d = control_learned.shape[-1]
    columns = 2
    rows = (d + 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(6.5, 0.95 * rows + 0.5), layout='constrained', sharex=True)
    fig.get_layout_engine().set(hspace=0.04, wspace=0.04)
    for asset, ax in enumerate(axes.flat):
        if asset >= d:
            ax.set_visible(False)
            continue
        for path in range(min(control_learned.shape[0], len(PATHS))):
            ax.plot(t[:-1], control_exact[path, :, asset], color=PATHS[path], lw=2.2, alpha=0.45)
            ax.plot(t[:-1], control_learned[path, :, asset], color=darker(PATHS[path]), lw=0.6)
        ax.set_ylabel(f'${symbol}^{{{asset + 1}}}_t$', rotation=0, ha='right', va='center')
        if asset >= d - columns:
            ax.set_xlabel('$t$')
    handles = [plt.Line2D([], [], color='0.5', lw=2.2, alpha=0.5), plt.Line2D([], [], color='0.2', lw=0.6)] + \
              [plt.Line2D([], [], color=colour, lw=2.2, alpha=0.5) for colour in PATHS]
    fig.legend(handles, ['optimal', 'learned', 'path 1', 'path 2'], loc='outside upper center', ncol=4)
    return fig


def plot_error_sources(t, filter_rmse: dict, control_rmse: dict, iteration_error: dict, control_label: str,
                       iteration_label: str):
    """
    Draw the errors of one example over time and over the iterations, one curve per d.

    The panels are

        left        the root mean square error per asset of the learned filter at t_1, ..., t_N
        middle      the same for the control at t_0, ..., t_{N-1}
        right       the control error in percent against the iteration, on a logarithmic scale

    Args:
        t (np.ndarray): [N+1] time grid t_0, ..., t_N.
        filter_rmse (dict): [N] error of the filter at t_1, ..., t_N, by d.
        control_rmse (dict): [N] error of the control at t_0, ..., t_{N-1}, by d.
        iteration_error (dict): (iterations, control errors as fractions) by d.
        control_label (str): Symbol of the control in the axis label.
        iteration_label (str): Axis label of the iterations.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    dimensions = sorted(filter_rmse)
    shades = plt.cm.Blues(np.linspace(0.35 if len(dimensions) > 1 else 1.0, 1.0, len(dimensions)))
    fig, (ax_filter, ax_control, ax_iteration) = plt.subplots(1, 3, figsize=(6.5, 2.2), layout='constrained')
    fig.get_layout_engine().set(wspace=0.04)
    for d, colour in zip(dimensions, shades):
        ax_filter.plot(t[1:], filter_rmse[d], color=colour, lw=0.7, label=f'$d = {d}$')
        ax_control.plot(t[:-1], control_rmse[d], color=colour, lw=0.7)
        if d in iteration_error:
            iterations, errors = iteration_error[d]
            ax_iteration.plot(iterations, 100 * np.asarray(errors), color=colour, lw=0.7)
    ax_filter.set_ylabel(r'RMSE of $\widehat{A}_t$'); ax_control.set_ylabel(f'RMSE of {control_label}')
    for ax in (ax_filter, ax_control):
        ax.set_xlabel('$t$')
    errors = np.concatenate([np.asarray(curve[1]) for curve in iteration_error.values()])
    ax_iteration.set_yscale('log'); ax_iteration.minorticks_off()
    ticks = [tick for tick in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
             if 0.7 * 100 * errors.min() <= tick <= 1.5 * 100 * errors.max()]
    ax_iteration.set_yticks(ticks); ax_iteration.set_yticklabels([f'{tick:g}' for tick in ticks])
    ax_iteration.set_xlabel(iteration_label); ax_iteration.set_ylabel(r'$\varepsilon_u$ (%)')
    fig.legend(*ax_filter.get_legend_handles_labels(), loc='outside upper center', ncol=len(dimensions),
               handlelength=1.5, columnspacing=1.2)
    return fig
