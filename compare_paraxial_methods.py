"""Repeats the thesis-style comparison of LFCN, Crank-Nicolson, and RK4 on a Gaussian beam with a known exact solution.
The z step scales with dx squared and LFCN takes steps ten times larger, following Mross (2018)."""

import time

import matplotlib.pyplot as plt
import numpy as np

from analytic import gaussian_beam, relative_error
from paraxial_solvers import WAVENUMBER, solve_crank_nicolson, solve_lfcn, solve_rk4
from plot_style import AQUA, BLUE, ORANGE, apply_style, save_figure

WAIST = 1.0                                        # beam waist [wavelengths]
DISTANCE = np.pi * WAIST**2                        # one Rayleigh range [wavelengths]
HALF_WIDTH = 8.0                                   # x domain is -HALF_WIDTH to HALF_WIDTH [wavelengths]
GRID_INTERVALS = np.array([100, 200, 400, 800, 1600])
LFCN_STEP_FACTOR = 10                              # LFCN z step relative to RK4 and CN
TIMING_REPEATS = 3                                 # the fastest of these runs is reported
METHODS = {
    "RK4": (solve_rk4, 1, AQUA, "s"),
    "CN": (solve_crank_nicolson, 1, ORANGE, "^"),
    "LFCN": (solve_lfcn, LFCN_STEP_FACTOR, BLUE, "o"),
}


def run_case(solver, step_factor, intervals):
    """
    Propagate the Gaussian beam with one method and measure its error.

    Parameters:
        solver (callable): Propagation function from paraxial_solvers.
        step_factor (int): z step in units of the RK4 step k dx^2.
        intervals (int): Number of x intervals across the domain.

    Returns:
        tuple[float, float]: Relative L2 error and fastest run time [s].
    """
    x = np.linspace(-HALF_WIDTH, HALF_WIDTH, intervals + 1)
    dx = x[1] - x[0]
    n_steps = int(np.ceil(DISTANCE / (step_factor * WAVENUMBER * dx**2)))
    exact = gaussian_beam(x, DISTANCE, WAIST) * np.exp(-1j * WAVENUMBER * DISTANCE)
    seconds = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        result = solver(gaussian_beam(x, 0, WAIST), dx, DISTANCE, n_steps)
        seconds.append(time.perf_counter() - start)
    return relative_error(result, exact), min(seconds)


def main():
    """
    Run every method and grid, print a table, and save the figure.

    Parameters:
        None

    Returns:
        None
    """
    apply_style()
    fig, (ax_error, ax_cost) = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for name, (solver, step_factor, color, marker) in METHODS.items():
        errors, seconds = np.array([run_case(solver, step_factor, n) for n in GRID_INTERVALS]).T
        orders = np.log2(errors[:-1] / errors[1:])
        print(f"{name:5s} errors " + " ".join(f"{e:.2e}" for e in errors)
              + " | orders " + " ".join(f"{o:.2f}" for o in orders)
              + " | seconds " + " ".join(f"{s:.4f}" for s in seconds))
        ax_error.loglog(GRID_INTERVALS, errors, color=color, marker=marker, label=name)
        ax_cost.loglog(seconds, errors, color=color, marker=marker, label=name)
    ax_error.set(title="Convergence", xlabel="Intervals across $x$", ylabel="Relative error at $z = z_R$")
    ax_cost.set(title="Cost", xlabel="Run time (s)", ylabel="Relative error at $z = z_R$")
    for ax in (ax_error, ax_cost):
        ax.grid(True)
        ax.legend()
    save_figure(fig, "paraxial_methods")


if __name__ == "__main__":
    main()
