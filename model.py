"""
model.py
A physical model of a harmonic oscillator (mass on a spring).

The equation of motion:
    m * x'' + c * x' + k * x = F(t)

firstly we have to reduce to a system of first-order odes:
    dx/dt = v
    dv/dt = (F(t) - c*v - k*x) / m

variables:
    x(t) is the displacement of the mass from the equilibrium position.
    v(t) is the velocity of the mass
    m - mass
    k is the stiffness of the spring
    c is the attenuation coefficient (c=0 is free oscillations without attenuation)
    F(t) - external driving force (absent by default)
"""
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np


@dataclass
class OscillatorParams:
    """Parameters of the system."""
    m: float = 1.0
    k: float = 1.0
    c: float = 0.0
    F: Optional[Callable[[float], float]] = None  # внешняя сила F(t), Н

    @property
    def omega0(self) -> float:
        """Natural (undamped) angular frequency: omega0 = sqrt(k/m)."""
        return np.sqrt(self.k / self.m)

    @property
    def zeta(self) -> float:
        """
        Damping ratio:
            zeta < 1 - underdamped
            zeta = 1 - critical attenuation (critically damped)
            zeta > 1 - overdamped
        """
        c_critical = 2.0 * np.sqrt(self.m * self.k)
        if c_critical == 0:
            return np.inf
        return self.c / c_critical

    def regime(self) -> str:
        z = self.zeta
        if self.c == 0:
            return "undamped"
        elif z < 1:
            return "underdamped"
        elif np.isclose(z, 1.0):
            return "critically damped"
        else:
            return "overdamped"


def no_force(t: float) -> float:
    return 0.0


def harmonic_force(F0: float, omega: float, phase: float = 0.0) -> Callable[[float], float]:
    """
    This function returns harmonic compelling force function:
        F(t) = F0 * cos(omega * t + phase)

    Parameters:
        F0 - is the amplitude of the force, N
        omega - is the angular frequency of the driving force, rad/s
        phase - the initial phase, rad
    """
    def F(t: float) -> float:
        return F0 * np.cos(omega * t + phase)
    return F


def oscillator_rhs(t: float, y: np.ndarray, params: OscillatorParams) -> list:
    """
    Правая часть системы ОДУ первого порядка для solve_ivp.

    Параметры:
        t      - time
        y      - state vectors [x, v]
        params -  Oscillator parameters
    returns - [dx/dt, dv/dt]
    """
    x, v = y
    F_t = params.F(t) if params.F is not None else 0.0
    dxdt = v
    dvdt = (F_t - params.c * v - params.k * x) / params.m
    return [dxdt, dvdt]


def analytical_solution_undamped(t: np.ndarray, x0: float, v0: float,
                                  omega0: float) -> np.ndarray:
    """
    Analytical solution for the case without attenuation and without external force:
    x(t) = A * cos(omega0 * t - phi)
    where A and phi are determined from the initial conditions x0, v0.
    It is used to verify the accuracy of the numerical solution of SciPy.
    """
    A = np.sqrt(x0**2 + (v0 / omega0) ** 2)
    phi = np.arctan2(-v0 / omega0, x0)
    return A * np.cos(omega0 * t + phi)


def energy(x: np.ndarray, v: np.ndarray, params: OscillatorParams) -> dict:
    """
    returns dict:
        'kinetic'   - m*v^2/2
        'potential' - k*x^2/2
        'total'     - total Energie
    """
    kinetic = 0.5 * params.m * v ** 2
    potential = 0.5 * params.k * x ** 2
    total = kinetic + potential
    return {"kinetic": kinetic, "potential": potential, "total": total}


if __name__ == "__main__":
    # fast check
    params = OscillatorParams(m=1.0, k=4.0, c=0.5)
    print(f"omega0 = {params.omega0:.4f} рад/с")
    print(f"zeta   = {params.zeta:.4f}")
    print(f"Mode  = {params.regime()}")

    y0 = [1.0, 0.0]
    dydt = oscillator_rhs(0.0, y0, params)
    print(f"dydt with t=0, y=[1,0]: {dydt}")

        