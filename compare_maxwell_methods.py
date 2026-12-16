"""Compares forward Euler, leapfrog, and RK4 on 1D vacuum Maxwell's equations: order in time, grid convergence, and energy.
Units are c = eps0 = mu0 = 1 with a wavelength and period of one."""

import time

import matplotlib.pyplot as plt
import numpy as np

from plot_style import AQUA, BLUE, GRAY, ORANGE, apply_style, save_figure

OMEGA = 2 * np.pi
COURANT = 0.9                                  # c dt / dx for the grid tests
MODE_STEPS = np.array([20, 40, 80, 160, 320])  # time steps per period for the single-mode test
GRID_CELLS = np.array([10, 20, 40, 80, 160])   # cells per wavelength for the grid test
GRID_PERIODS = 9                               # run time of the grid test [periods]
ENERGY_CELLS = 10                              # cells per wavelength for the energy test
ENERGY_PERIODS = 450                           # run time of the energy test [periods]
ERROR_CEILING = 10                             # errors above this are treated as blown up and not drawn
CURLS_PER_STEP = {"Euler": 1, "Leapfrog": 1, "RK4": 4}
COLORS = {"Euler": ORANGE, "Leapfrog": BLUE, "RK4": AQUA}
MARKERS = {"Euler": "^", "Leapfrog": "o", "RK4": "s"}


def curl_h(h, dx):
    """
    Compute dH/dx at the E points of a periodic staggered grid, which equals dE/dt.

    Parameters:
        h (ndarray): Magnetic field at x = (i + 1/2) dx.
        dx (float): Grid spacing [wavelengths].

    Returns:
        ndarray: Time derivative of E at x = i dx.
    """
    return (h - np.roll(h, 1)) / dx


def curl_e(e, dx):
    """
    Compute dE/dx at the H points of a periodic staggered grid, which equals dH/dt.

    Parameters:
        e (ndarray): Electric field at x = i dx.
        dx (float): Grid spacing [wavelengths].

    Returns:
        ndarray: Time derivative of H at x = (i + 1/2) dx.
    """
    return (np.roll(e, -1) - e) / dx


def euler_step(e, h, dt, rate_e, rate_h):
    """
    Advance both fields one step using slopes from the start of the step.

    Parameters:
        e (ndarray): Electric field at time n.
        h (ndarray): Magnetic field at time n.
        dt (float): Time step.
        rate_e (callable): Function of h returning dE/dt.
        rate_h (callable): Function of e returning dH/dt.

    Returns:
        tuple[ndarray, ndarray]: E and H at time n + 1.
    """
    return e + dt * rate_e(h), h + dt * rate_h(e)


def leapfrog_step(e, h, dt, rate_e, rate_h):
    """
    Advance E and then H, each using the slope from the middle of its own step.

    Parameters:
        e (ndarray): Electric field at time n.
        h (ndarray): Magnetic field at time n + 1/2.
        dt (float): Time step.
        rate_e (callable): Function of h returning dE/dt.
        rate_h (callable): Function of e returning dH/dt.

    Returns:
        tuple[ndarray, ndarray]: E at time n + 1 and H at time n + 3/2.
    """
    e = e + dt * rate_e(h)
    return e, h + dt * rate_h(e)


def rk4_step(e, h, dt, rate_e, rate_h):
    """
    Advance both fields one step with classical fourth-order Runge-Kutta.

    Parameters:
        e (ndarray): Electric field at time n.
        h (ndarray): Magnetic field at time n.
        dt (float): Time step.
        rate_e (callable): Function of h returning dE/dt.
        rate_h (callable): Function of e returning dH/dt.

    Returns:
        tuple[ndarray, ndarray]: E and H at time n + 1.
    """
    e1, h1 = rate_e(h), rate_h(e)
    e2, h2 = rate_e(h + dt / 2 * h1), rate_h(e + dt / 2 * e1)
    e3, h3 = rate_e(h + dt / 2 * h2), rate_h(e + dt / 2 * e2)
    e4, h4 = rate_e(h + dt * h3), rate_h(e + dt * e3)
    return e + dt / 6 * (e1 + 2 * e2 + 2 * e3 + e4), h + dt / 6 * (h1 + 2 * h2 + 2 * h3 + h4)


STEPPERS = {"Euler": euler_step, "Leapfrog": leapfrog_step, "RK4": rk4_step}


def single_mode_error(method, steps_per_period):
    """
    Measure pure time-stepping error on one Fourier mode, E' = omega H and H' = -omega E, over one period.

    Parameters:
        method (str): Name of the method in STEPPERS.
        steps_per_period (int): Time steps per period.

    Returns:
        float: Absolute error in E after one period, sampled where E = H.
    """
    dt = 1 / steps_per_period
    phase = np.pi / 4
    e = np.sin(phase)
    h = np.cos(phase + (OMEGA * dt / 2 if method == "Leapfrog" else 0))
    for _ in range(steps_per_period):
        e, h = STEPPERS[method](e, h, dt, lambda field: OMEGA * field, lambda field: -OMEGA * field)
    return abs(e - np.sin(phase))


def run_plane_wave(method, cells, periods):
    """
    Propagate a plane wave around a one-wavelength periodic grid.

    Parameters:
        method (str): Name of the method in STEPPERS.
        cells (int): Cells per wavelength.
        periods (float): Run time [periods].

    Returns:
        tuple[float, ndarray, ndarray, float]: Relative L2 error in E at the final time, times [periods],
            relative energy change at those times, and run time [s].
    """
    dx = 1 / cells
    n_steps = round(periods * cells / COURANT)
    dt = periods / n_steps
    x = np.arange(cells) * dx
    e = np.sin(OMEGA * x)
    h = -np.sin(OMEGA * (x + dx / 2 - (dt / 2 if method == "Leapfrog" else 0)))
    energy = np.empty(n_steps)
    start = time.perf_counter()
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(n_steps):
            h_old = h
            e, h = STEPPERS[method](e, h, dt, lambda field: curl_h(field, dx), lambda field: curl_e(field, dx))
            # Leapfrog stores H half a step either side of E, so its conserved energy uses both values.
            energy[n] = np.sum(e**2) + np.sum(h_old * h if method == "Leapfrog" else h**2)
        exact = np.sin(OMEGA * (x - periods))
        error = np.linalg.norm(e - exact) / np.linalg.norm(exact)
        change = np.abs(energy / energy[0] - 1)
    return error, np.arange(1, n_steps + 1) * dt, change, time.perf_counter() - start


def print_errors(title, sizes, errors):
    """
    Print errors and the observed order between successive resolutions.

    Parameters:
        title (str): Heading for the table.
        sizes (ndarray): Number of steps or cells, each double the last.
        errors (dict[str, ndarray]): Error at each size for each method.

    Returns:
        None
    """
    print(f"\n{title}")
    for method, values in errors.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            orders = np.log2(values[:-1] / values[1:])
        print(f"  {method:9s} errors " + " ".join(f"{v:9.2e}" for v in values)
              + " | orders " + " ".join(f"{o:5.2f}" for o in orders))
    print("  sizes    ", sizes)


def plot_results(mode_errors, grid_errors, energy_runs):
    """
    Draw the three-panel method comparison and save it.

    Parameters:
        mode_errors (dict[str, ndarray]): Single-mode errors at MODE_STEPS.
        grid_errors (dict[str, ndarray]): Plane wave errors at GRID_CELLS.
        energy_runs (dict[str, tuple[ndarray, ndarray]]): Times and relative energy changes.

    Returns:
        None
    """
    fig, (ax_mode, ax_grid, ax_energy) = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
    for method, color in COLORS.items():
        style = {"color": color, "marker": MARKERS[method], "label": method}
        ax_mode.loglog(MODE_STEPS, mode_errors[method], **style)
        visible = np.where(grid_errors[method] < ERROR_CEILING, grid_errors[method], np.nan)
        if np.isfinite(visible).any():
            ax_grid.loglog(GRID_CELLS, visible, **style)
        times, change = energy_runs[method]
        # Drop round-off zeros, which a log axis cannot show.
        shown = (change > 0) & (change < ERROR_CEILING)
        ax_energy.loglog(times[shown], change[shown], color=color, label=method)

    for order, anchor in ((1, "Euler"), (2, "Leapfrog"), (4, "RK4")):
        ax_mode.text(MODE_STEPS[-1] * 1.12, mode_errors[anchor][-1], f"order {order}", va="center")
    ax_mode.set(title="Time error, single mode", xlabel="Time steps per period", ylabel="Error after 1 period",
                xlim=(16, 800))
    ax_grid.set(title=f"Full grid, $c\\Delta t/\\Delta x = {COURANT}$", xlabel="Cells per wavelength",
                ylabel=f"Relative error after {GRID_PERIODS} periods")
    ax_grid.text(0.04, 0.05, "Euler is off the chart at every\nresolution (unstable)", transform=ax_grid.transAxes,
                 color=GRAY)
    ax_energy.set(title=f"Energy drift, {ENERGY_CELLS} cells per wavelength", xlabel="Time (periods)",
                  ylabel=r"$|\,\mathcal{E}/\mathcal{E}_0 - 1\,|$")
    for ax in (ax_mode, ax_grid, ax_energy):
        ax.grid(True)
    ax_mode.legend(loc="lower left")
    ax_grid.legend(loc="upper right")
    ax_energy.legend(loc="center right")
    save_figure(fig, "maxwell_methods")


def main():
    """
    Run the three tests, print their tables, and save the figure.

    Parameters:
        None

    Returns:
        None
    """
    apply_style()
    mode_errors = {m: np.array([single_mode_error(m, n) for n in MODE_STEPS]) for m in STEPPERS}
    grid_errors = {m: np.array([run_plane_wave(m, n, GRID_PERIODS)[0] for n in GRID_CELLS]) for m in STEPPERS}
    energy_runs = {}
    print(f"Energy test: {ENERGY_PERIODS} periods at {ENERGY_CELLS} cells per wavelength")
    for method in STEPPERS:
        _, times, change, seconds = run_plane_wave(method, ENERGY_CELLS, ENERGY_PERIODS)
        energy_runs[method] = times, change
        print(f"  {method:9s} final energy change {change[-1]:9.2e}, {CURLS_PER_STEP[method]} curl(s) per step, "
              f"{seconds:.3f} s")
    print_errors("Single-mode time error", MODE_STEPS, mode_errors)
    print_errors("Plane wave on the grid", GRID_CELLS, grid_errors)
    plot_results(mode_errors, grid_errors, energy_runs)


if __name__ == "__main__":
    main()
