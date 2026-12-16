"""Checks the 2D Yee solver against the exact angular spectrum for a Gaussian beam at several grid resolutions."""

import matplotlib.pyplot as plt
import numpy as np

from analytic import angular_spectrum, gaussian_beam, relative_error
from maxwell_fdtd import solve_maxwell
from plot_style import AQUA, BLUE, GRAY, apply_style, save_figure

WAIST = 1.0                                 # beam waist [wavelengths]
HALF_WIDTH = 8.0                            # half width of the domain [wavelengths]
LENGTH = 6.0                                # distance at which errors are measured [wavelengths]
RESOLUTIONS = np.array([10, 20, 30, 40, 60])  # cells per wavelength


def main():
    """
    Run each resolution, print the errors, and save the convergence figure.

    Parameters:
        None

    Returns:
        None
    """
    apply_style()
    field_errors, intensity_errors = [], []
    for cells in RESOLUTIONS:
        x, z, field = solve_maxwell(lambda s: gaussian_beam(s, 0, WAIST).real, HALF_WIDTH, LENGTH, cells)
        exact = angular_spectrum(lambda s: gaussian_beam(s, 0, WAIST), x, z[-1])
        field_errors.append(relative_error(field[:, -1], exact))
        intensity_errors.append(relative_error(np.abs(field[:, -1])**2, np.abs(exact)**2))
        print(f"{cells:3d} cells per wavelength: field error {field_errors[-1]:.2e}, "
              f"intensity error {intensity_errors[-1]:.2e}")

    fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    ax.loglog(RESOLUTIONS, field_errors, color=BLUE, marker="o", label="Field (amplitude and phase)")
    ax.loglog(RESOLUTIONS, intensity_errors, color=AQUA, marker="s", label="Intensity")
    guide = 1.6 * field_errors[0] * (RESOLUTIONS / RESOLUTIONS[0]) ** -2.0
    ax.loglog(RESOLUTIONS, guide, color=GRAY, linestyle="--", linewidth=1.2, label=r"$\propto \Delta x^2$")
    ax.set(title="Yee solver vs exact solution", xlabel="Cells per wavelength",
           ylabel=f"Relative error at $z = {LENGTH:g}\\lambda$")
    ax.grid(True)
    ax.legend()
    save_figure(fig, "fdtd_validation")


if __name__ == "__main__":
    main()
