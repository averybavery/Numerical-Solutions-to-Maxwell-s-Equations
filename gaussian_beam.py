"""Compares the analytic Gaussian beam and the LFCN paraxial solver with full Maxwell simulations as the waist shrinks.
Every case is measured one Rayleigh range from the waist, and the exact angular spectrum sets the numerical error floor."""

import matplotlib.pyplot as plt
import numpy as np

from analytic import angular_spectrum, gaussian_beam, relative_error
from maxwell_fdtd import solve_maxwell
from paraxial_solvers import solve_lfcn
from plot_style import AQUA, BLUE, GRAY, INTENSITY_CMAP, ORANGE, apply_style, save_figure

WAISTS = [0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]  # beam waists w0 [wavelengths]
SHOWN_WAISTS = [0.5, 1.0, 3.0]                 # waists drawn in the map and profile figures
CELLS_PER_WAVELENGTH = 40
DOMAIN_RAYLEIGH = 1.5                          # domain length [Rayleigh ranges]
DOMAIN_WIDTHS = 2.5                            # domain half width [final beam radii]
MIN_HALF_WIDTH = 5.0                           # smallest domain half width [wavelengths]
LFCN_CELLS_PER_WAIST = 40
LFCN_HALF_WIDTH = 10.0                         # LFCN domain half width [waists]
LFCN_STEPS = 200
PROFILE_RANGE = 3.0                            # x range of the profile plots [waists]


def run_waist(waist):
    """
    Simulate one beam and evaluate every comparison field one Rayleigh range away.

    Parameters:
        waist (float): Beam waist w0 [wavelengths].

    Returns:
        dict: Grids "x" and "z", simulated intensity "map", and intensity profiles "maxwell", "gaussian",
            "exact" and "lfcn" on x at the grid plane nearest z = z_R (position "z_plane").
    """
    rayleigh = np.pi * waist**2
    length = DOMAIN_RAYLEIGH * rayleigh
    half_width = max(MIN_HALF_WIDTH, DOMAIN_WIDTHS * waist * np.hypot(1, DOMAIN_RAYLEIGH))
    x, z, field = solve_maxwell(lambda s: gaussian_beam(s, 0, waist).real, half_width, length, CELLS_PER_WAVELENGTH)
    plane = np.argmin(np.abs(z - rayleigh))

    intervals = round(2 * LFCN_HALF_WIDTH * LFCN_CELLS_PER_WAIST)
    x_lfcn = np.linspace(-LFCN_HALF_WIDTH * waist, LFCN_HALF_WIDTH * waist, intervals + 1)
    envelope = solve_lfcn(gaussian_beam(x_lfcn, 0, waist), x_lfcn[1] - x_lfcn[0], z[plane], LFCN_STEPS)
    return {
        "x": x,
        "z": z,
        "z_plane": z[plane],
        "map": np.abs(field) ** 2,
        "maxwell": np.abs(field[:, plane]) ** 2,
        "gaussian": np.abs(gaussian_beam(x, z[plane], waist)) ** 2,
        "exact": np.abs(angular_spectrum(lambda s: gaussian_beam(s, 0, waist), x, z[plane])) ** 2,
        "lfcn": np.interp(x, x_lfcn, np.abs(envelope) ** 2, left=0, right=0),
    }


def plot_maps(cases):
    """
    Draw simulated intensity maps with the analytic beam radius on top, and save them.

    Parameters:
        cases (dict[float, dict]): Output of run_waist for each waist.

    Returns:
        None
    """
    fig, axes = plt.subplots(1, len(SHOWN_WAISTS), figsize=(13, 4.2), constrained_layout=True)
    for ax, waist in zip(axes, SHOWN_WAISTS):
        case = cases[waist]
        rayleigh = np.pi * waist**2
        z_scaled, x_scaled = case["z"] / rayleigh, case["x"] / waist
        image = ax.imshow(case["map"], origin="lower", aspect="auto", cmap=INTENSITY_CMAP, vmin=0, vmax=1,
                          extent=[0, z_scaled[-1], x_scaled[0], x_scaled[-1]])
        radius = np.hypot(1, z_scaled)
        ax.plot(z_scaled, radius, color=ORANGE, linestyle="--", linewidth=1.6, label=r"Gaussian beam $\pm w(z)$")
        ax.plot(z_scaled, -radius, color=ORANGE, linestyle="--", linewidth=1.6)
        ax.set(title=f"$w_0 = {waist:g}\\lambda$", xlabel="$z / z_R$", ylim=(-4, 4))
    axes[0].set_ylabel("$x / w_0$")
    axes[0].legend(loc="upper left")
    fig.colorbar(image, ax=axes, label="Maxwell intensity $|E_y|^2$")
    save_figure(fig, "gaussian_maps")


def plot_profiles(cases):
    """
    Draw intensity profiles one Rayleigh range from the waist, and save them.

    Parameters:
        cases (dict[float, dict]): Output of run_waist for each waist.

    Returns:
        None
    """
    fig, axes = plt.subplots(1, len(SHOWN_WAISTS), figsize=(13, 4.2), sharey=True, constrained_layout=True)
    for ax, waist in zip(axes, SHOWN_WAISTS):
        case = cases[waist]
        x_scaled = case["x"] / waist
        ax.plot(x_scaled, case["maxwell"], color=BLUE, linewidth=3, label="Maxwell (Yee)")
        ax.plot(x_scaled, case["gaussian"], color=ORANGE, linestyle="--", label="Gaussian beam")
        markers = np.linspace(-PROFILE_RANGE, PROFILE_RANGE, 25)
        ax.plot(markers, np.interp(markers, x_scaled, case["lfcn"]), color=AQUA, marker="o", markersize=5,
                linestyle="none", label="Paraxial (LFCN)")
        ax.set(title=f"$w_0 = {waist:g}\\lambda$", xlabel="$x / w_0$", xlim=(-PROFILE_RANGE, PROFILE_RANGE))
        ax.grid(True)
    axes[0].set_ylabel("Intensity at $z = z_R$")
    axes[0].set_ylim(0, 1.1)
    axes[0].legend(loc="upper center")
    save_figure(fig, "gaussian_profiles")


def plot_errors(angles, errors):
    """
    Draw the paraxial error against beam divergence, and save it.

    Parameters:
        angles (ndarray): Divergence angles lambda / (pi w0) [radians].
        errors (dict[str, ndarray]): Relative intensity errors "gaussian", "lfcn" and "floor".

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    ax.loglog(angles, errors["gaussian"], color=ORANGE, marker="^", label="Gaussian beam vs Maxwell")
    ax.loglog(angles, errors["lfcn"], color=AQUA, marker="o", linestyle="none", markersize=5,
              label="Paraxial (LFCN) vs Maxwell")
    ax.loglog(angles, errors["floor"], color=BLUE, marker="s", label="Maxwell vs exact (numerical floor)")
    guide = errors["gaussian"][-1] * (angles / angles[-1]) ** 2 * 1.5
    ax.loglog(angles, guide, color=GRAY, linestyle="--", linewidth=1.2, label=r"$\propto \theta^2$")
    for angle, error, waist in zip(angles, errors["gaussian"], WAISTS):
        if waist in SHOWN_WAISTS:
            ax.annotate(f"$w_0 = {waist:g}\\lambda$", (angle, error), xytext=(8, -14), textcoords="offset points")
    ax.set(title="Where the Gaussian beam breaks down", xlabel=r"Divergence angle $\theta = \lambda / \pi w_0$ (rad)",
           ylabel="Relative intensity error at $z = z_R$")
    ax.grid(True)
    ax.set_ylim(top=3 * errors["gaussian"].max())
    ax.legend(loc="upper left", fontsize=10)
    save_figure(fig, "gaussian_error")


def main():
    """
    Run every waist, print the errors, and save the figures.

    Parameters:
        None

    Returns:
        None
    """
    apply_style()
    cases, errors = {}, {"gaussian": [], "lfcn": [], "floor": []}
    for waist in WAISTS:
        case = cases[waist] = run_waist(waist)
        errors["gaussian"].append(relative_error(case["gaussian"], case["maxwell"]))
        errors["lfcn"].append(relative_error(case["lfcn"], case["maxwell"]))
        errors["floor"].append(relative_error(case["maxwell"], case["exact"]))
        print(f"w0 = {waist:4g}: Gaussian {errors['gaussian'][-1]:.2e}, LFCN {errors['lfcn'][-1]:.2e}, "
              f"numerical floor {errors['floor'][-1]:.2e}", flush=True)
    plot_maps(cases)
    plot_profiles(cases)
    plot_errors(1 / (np.pi * np.array(WAISTS)), {name: np.array(values) for name, values in errors.items()})


if __name__ == "__main__":
    main()
