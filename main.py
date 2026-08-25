"""
main.py
Entry in project "Harmonic Oscillator Simulation".

Launch:
    python main.py
"""

import os

from model import OscillatorParams, harmonic_force
from simulate import run_simulation, accuracy_check_undamped, energy_conservation_check
from visualize import plot_summary, compare_regimes_phase_space


OUTPUT_DIR = "output"


def ensure_output_dir(path: str = OUTPUT_DIR) -> None:
    """Creates a folder for saving graphs if it does not exist."""
    os.makedirs(path, exist_ok=True)


def section(title: str) -> None:
    """Prints the section header for readable output to the console."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def run_undamped_case() -> None:
    "The case without dampness: a test of accuracy and energy conservation."
    section("1. Свободные колебания без затухания (c = 0)")

    params = OscillatorParams(m=1.0, k=4.0, c=0.0)
    x0, v0 = 1.0, 0.0
    result = run_simulation(params, x0=x0, v0=v0, t_span=(0, 20))

    print(f"omega0 = {params.omega0:.4f} рад/с, период T = {2 * 3.14159 / params.omega0:.4f} с")
    print(f"The Integrator method: {result.method}, успех: {result.success}")

    acc = accuracy_check_undamped(result, x0=x0, v0=v0)
    print(f"Maximum error vs Analytics: {acc['max_abs_error']:.3e}")
    print(f"RMSE vs Analytics: {acc['rmse']:.3e}")

    enrg = energy_conservation_check(result)
    print(f"Maximum relative energy drift: {enrg['max_relative_drift']:.3e}")

    plot_summary(result, save_path=os.path.join(OUTPUT_DIR, "01_undamped_summary.png"))


def run_damped_case() -> None:
    """Fading case: mode check and visualization."""
    section("2. Damped oscillations (s = 0.5)")

    params = OscillatorParams(m=1.0, k=4.0, c=0.5)
    result = run_simulation(params, x0=1.0, v0=0.0, t_span=(0, 20))

    print(f"Mode: {params.regime()}")
    print(f"zeta (Damped coefficient) = {params.zeta:.4f}")
    print(f"Final displacement  x(t_end) = {result.x[-1]:.4e}")

    plot_summary(result, save_path=os.path.join(OUTPUT_DIR, "02_damped_summary.png"))


def run_forced_case() -> None:
    """The case of the forcing harmonic force (resonance)."""
    section("3. Forced oscillations (Resonance, omega ~ omega0)")

    params_base = OscillatorParams(m=1.0, k=4.0, c=0.3)
    omega0 = params_base.omega0

    params_resonance = OscillatorParams(
        m=1.0, k=4.0, c=0.3, F=harmonic_force(F0=1.0, omega=omega0)
    )
    result = run_simulation(params_resonance, x0=0.0, v0=0.0, t_span=(0, 40), n_points=4000)

    print(f"omega0 (eigenfrequency) = {omega0:.4f} rad/s")
    print("Driving force frequency matches omega0 -> amplitude growth is expected")
    print(f"Maximum amplitude over the interval: {max(abs(result.x)):.4f} m")

    plot_summary(result, save_path=os.path.join(OUTPUT_DIR, "03_forced_resonance_summary.png"))


def run_regime_comparison() -> None:
    "Comparison of phase portraits for different damping modes."
    section("4. Comparison of damping modes (phase portraits)")

    regimes = {
        "Undamped (c=0)": run_simulation(OscillatorParams(m=1, k=4, c=0.0), t_span=(0, 15)),
        "Underdamped (c=0.5)": run_simulation(OscillatorParams(m=1, k=4, c=0.5), t_span=(0, 15)),
        "Critically damped (c=4)": run_simulation(OscillatorParams(m=1, k=4, c=4.0), t_span=(0, 15)),
        "Overdamped (c=10)": run_simulation(OscillatorParams(m=1, k=4, c=10.0), t_span=(0, 15)),
    }

    for name, res in regimes.items():
        print(f"{name:28s} -> success={res.success}")

    compare_regimes_phase_space(
        regimes, save_path=os.path.join(OUTPUT_DIR, "04_regimes_comparison.png")
    )


def main() -> None:
    ensure_output_dir()
    run_undamped_case()
    run_damped_case()
    run_forced_case()
    run_regime_comparison()
    section("Готово. All graphics were saved in output/.")


if __name__ == "__main__":
    main()