"""
simulate.py
Numerical solution of the harmonic oscillator ODE using SciPy.
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from model import (
    OscillatorParams,
    oscillator_rhs,
    analytical_solution_undamped,
    energy,
)


@dataclass
class SimulationResult:
    "Simulation"
    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    params: OscillatorParams
    method: str
    success: bool
    message: str


def run_simulation(
    params: OscillatorParams,
    x0: float = 1.0,
    v0: float = 0.0,
    t_span: tuple = (0.0, 20.0),
    n_points: int = 2000,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> SimulationResult:
    """
    Numerical integration of ODE

    Parameters:
        params - system parameters (OscillatorParams from model.py )
        x0, v0 - initial conditions: displacement and velocity
        t_span - the integration interval (t_start, t_end)
        n_points - the number of output points on the interval (for t_eval)
        method - the method of the SciPy integrator: 'RK45', 'Radau', 'LSODA', 'DOP853', etc.
        rtol, atol - relative and absolute accuracy of integration

    Returns:
        SimulationResult with arrays of time, offset, velocity
    """
    y0 = [x0, v0]
    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    sol = solve_ivp(
        fun=lambda t, y: oscillator_rhs(t, y, params),
        t_span=t_span,
        y0=y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )

    return SimulationResult(
        t=sol.t,
        x=sol.y[0],
        v=sol.y[1],
        params=params,
        method=method,
        success=sol.success,
        message=sol.message,
    )



def accuracy_check_undamped(result: SimulationResult, x0: float, v0: float) -> dict:
    """
    Compare numerical solution with analitical for case withput force and dampedness(c=0, F=None).

    Returns dict with errors.
    """
    if result.params.c != 0 or result.params.F is not None:
        raise ValueError(
            "Analitical check only for case withput force and dampedness (c=0, F=None)."
        )

    omega0 = result.params.omega0
    x_analytical = analytical_solution_undamped(result.t, x0, v0, omega0)
    error = result.x - x_analytical

    return {
        "x_analytical": x_analytical,
        "max_abs_error": np.max(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2)),
    }


def energy_conservation_check(result: SimulationResult) -> dict:
    """
    Energy conservation check

    Returns dict with energy and relative deviation of the total energy from the initial value.
    """
    E = energy(result.x, result.v, result.params)
    E0 = E["total"][0]
    relative_drift = (E["total"] - E0) / E0 if E0 != 0 else E["total"] - E0

    return {
        "kinetic": E["kinetic"],
        "potential": E["potential"],
        "total": E["total"],
        "relative_drift": relative_drift,
        "max_relative_drift": np.max(np.abs(relative_drift)),
    }


if __name__ == "__main__":
    # An example undamped oscillator ---
    params_undamped = OscillatorParams(m=1.0, k=4.0, c=0.0)
    res_undamped = run_simulation(params_undamped, x0=1.0, v0=0.0, t_span=(0, 20))
    print(f"[Undamped] success={res_undamped.success}, method={res_undamped.method}")

    acc = accuracy_check_undamped(res_undamped, x0=1.0, v0=0.0)
    print(f"[Undamped] max abs error vs analytical = {acc['max_abs_error']:.3e}")
    print(f"[Undamped] RMSE vs analytical = {acc['rmse']:.3e}")

    enrg = energy_conservation_check(res_undamped)
    print(f"[Undamped] max relative energy drift = {enrg['max_relative_drift']:.3e}")

    # An example damped oscillator
    params_damped = OscillatorParams(m=1.0, k=4.0, c=0.5)
    res_damped = run_simulation(params_damped, x0=1.0, v0=0.0, t_span=(0, 20))
    print(f"\\n[Damped] regime = {params_damped.regime()}, zeta = {params_damped.zeta:.4f}")
    print(f"[Damped] success={res_damped.success}, final x = {res_damped.x[-1]:.4e}")

    