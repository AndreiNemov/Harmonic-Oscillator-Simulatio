# Harmonic-Oscillator-Simulatio
Hello, this is my main and biggest project, and a lot of time and effort has been invested in it. I ask you to review it and admire it.
Python-based numerical simulation of a mass-spring system using SciPy.

Features
* **ODE Solving**: Simulates motion equations via `scipy.integrate.solve_ivp`.
* **3 Modes**: Undamped, damped, and forced oscillations (resonance).
* **Visualization**: Plots displacement, velocity, energy, and phase portraits ($x, v$).

Physics
The equation of motion m*x'' + c*x' + k*x = F(t) is solved as a system of first-order ODEs:
dx/dt = v
dv/dt = (F(t) - c*v - k*x) / m

## Project Structure
* `model.py` — Physics model, system parameters, and energy calculations.
* `simulate.py` — Numerical integration via SciPy.
* `visualize.py` — Plots for displacement, energy, and phase space.
* `main.py` — Entry point to run all simulation scenarios.
  
```bash
pip install numpy scipy matplotlib
python main.py
```
*Plots are saved to the `output/` directory.
