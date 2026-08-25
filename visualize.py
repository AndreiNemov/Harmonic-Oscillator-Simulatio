"""
visualize.py
Visualization of the harmonic oscillator simulation results:
- displacement x(t) and velocity v(t) in time
- energy of the system (kinetic, potential, total)
- phase portrait (x, v)

"""

import matplotlib.pyplot as plt

from model import energy
from simulate import SimulationResult, energy_conservation_check


def plot_displacement_velocity(result: SimulationResult, ax=None, show=True):
    """
    Plots the displacement x(t) and velocity v(t) on the same time axis.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(result.t, result.x, color="tab:blue", label="x(t) - displacement")
    ax.set_xlabel("time t, s")
    ax.set_ylabel("Displacement x, m", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")

    ax2 = ax.twinx()
    ax2.plot(result.t, result.v, color="tab:red", alpha=0.7, label="v(t) — Speed")
    ax2.set_ylabel("Speed v, m/s", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax.set_title(f"Displacement and speed ({result.params.regime()}, method={result.method})")
    fig_legend_lines = ax.get_lines() + ax2.get_lines()
    ax.legend(fig_legend_lines, [line.get_label() for line in fig_legend_lines], loc="upper right")

    if show:
        plt.tight_layout()
        plt.show()
    return ax


def plot_energy(result: SimulationResult, ax=None, show=True):
    """
    Plots kinetic, potential, and total energy over time.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4.5))

    E = energy(result.x, result.v, result.params)
    ax.plot(result.t, E["kinetic"], label="Kinetic E_k", color="tab:orange")
    ax.plot(result.t, E["potential"], label="Potential E_p", color="tab:green")
    ax.plot(result.t, E["total"], label="Total E = E_k + E_p", color="black", linewidth=1.5)

    ax.set_xlabel("Time t, s")
    ax.set_ylabel("energy, J")
    ax.set_title(f"Total energy ({result.params.regime()})")
    ax.legend(loc="upper right")

    if show:
        plt.tight_layout()
        plt.show()
    return ax


def plot_phase_space(result: SimulationResult, ax=None, show=True, color_by_time=True):
    """
    Builds a phase portrait of the system: velocity v versus displacement x.

    For a conservative system (c=0), the trajectory is a closed ellipse.
    For a decaying system, it is a spiral converging to the origin.
    For forced fluctuations after the transition process, there is a limit cycle.

    Parameters:
        color_by_time - if True, the color of the trajectory changes over time.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    if color_by_time:
        sc = ax.scatter(result.x, result.v, c=result.t, cmap="viridis", s=4)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Time t, s")
    else:
        ax.plot(result.x, result.v, color="tab:purple", linewidth=1.0)

    ax.set_xlabel("Displacement x, m")
    ax.set_ylabel("Speed v, m/s")
    ax.set_title(f" phase portrait ({result.params.regime()})")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_aspect("equal", adjustable="datalim")

    if show:
        plt.tight_layout()
        plt.show()
    return ax


def plot_summary(result: SimulationResult, save_path: str = None):
    """
    Builds a summary panel of three graphs: displacement/velocity, energy
    parameter:
        save_path - save figure in file
    """
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])

    ax1 = fig.add_subplot(gs[0, 0])
    plot_displacement_velocity(result, ax=ax1, show=False)

    ax2 = fig.add_subplot(gs[1, 0])
    plot_energy(result, ax=ax2, show=False)

    ax3 = fig.add_subplot(gs[:, 1])
    plot_phase_space(result, ax=ax3, show=False)

    fig.suptitle(
        f"Harmonic osc: m={result.params.m}, k={result.params.k}, "
        f"c={result.params.c}, ω₀={result.params.omega0:.3f} rad/s",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved in {save_path}")

    plt.show()
    return fig


def compare_regimes_phase_space(results: dict, save_path: str = None):
    """
    Build phase portraits for different dampness modes

    Parameters:
        results - dict {mode name: SimulationResult}
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        ax.plot(res.x, res.v, linewidth=1.2)
        ax.set_title(name)
        ax.set_xlabel("x, m")
        ax.set_ylabel("v, m/s")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_aspect("equal", adjustable="datalim")

    fig.suptitle("Comparison of phase portraits for different dampness modes", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved in {save_path}")

    plt.show()
    return fig


if __name__ == "__main__":
    from model import OscillatorParams
    from simulate import run_simulation

    params = OscillatorParams(m=1.0, k=4.0, c=0.3)
    result = run_simulation(params, x0=1.0, v0=0.0, t_span=(0, 20))

    plot_summary(result, save_path="output/summary.png")

    regimes = {
        "Undamped (c=0)": run_simulation(OscillatorParams(m=1, k=4, c=0.0), t_span=(0, 15)),
        "Underdamped (c=0.5)": run_simulation(OscillatorParams(m=1, k=4, c=0.5), t_span=(0, 15)),
        "Critically damped (c=4)": run_simulation(OscillatorParams(m=1, k=4, c=4.0), t_span=(0, 15)),
        "Overdamped (c=10)": run_simulation(OscillatorParams(m=1, k=4, c=10.0), t_span=(0, 15)),
    }
    compare_regimes_phase_space(regimes, save_path="output/regimes_comparison.png")
