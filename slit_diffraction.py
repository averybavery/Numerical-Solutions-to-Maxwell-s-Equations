"""Compares the Fresnel and Fraunhofer approximations with a full Maxwell simulation of light leaving a slit.
Errors are tracked against the Fresnel number a^2 / (lambda z), which falls as the observation plane moves away."""

import matplotlib.pyplot as plt
import numpy as np

from analytic import angular_spectrum, fraunhofer_slit, fresnel_slit, relative_error, slit_profile
from maxwell_fdtd import solve_maxwell
from plot_style import AQUA, BLUE, INTENSITY_CMAP, ORANGE, apply_style, save_figure

SLIT_HALF_WIDTH = 2.0                       # half width a of the slit [wavelengths]
LENGTH = 40.0                               # farthest observation plane [wavelengths]
HALF_WIDTH = 20.0                           # domain half width [wavelengths]
CELLS_PER_WAVELENGTH = 30
PROFILE_FRESNEL_NUMBERS = [4.0, 1.0, 0.1]   # Fresnel numbers of the profile plots
PROFILE_RANGES = [5.0, 6.0, 20.0]           # x range of each profile plot [wavelengths]
AXIS_HEADROOM = 1.5                         # profile plot height relative to the Maxwell peak
ERROR_PLANES = np.geomspace(0.5, LENGTH, 25)  # observation distances for the error plot [wavelengths]


def intensity_errors(x, z, field):
    """
    Measure the relative intensity error of each approximation at the planes in ERROR_PLANES.

    Parameters:
        x (ndarray): Transverse grid [wavelengths].
        z (ndarray): Propagation grid [wavelengths].
        field (ndarray): Simulated complex field [x, z].

    Returns:
        tuple[ndarray, dict[str, ndarray]]: Fresnel numbers, and errors "fresnel", "fraunhofer" and "floor".
    """
    planes = np.unique([np.argmin(np.abs(z - target)) for target in ERROR_PLANES])
    errors = {"fresnel": [], "fraunhofer": [], "floor": []}
    for plane in planes:
        maxwell = np.abs(field[:, plane]) ** 2
        exact = np.abs(angular_spectrum(lambda s: slit_profile(s, SLIT_HALF_WIDTH), x, z[plane])) ** 2
        errors["fresnel"].append(relative_error(np.abs(fresnel_slit(x, z[plane], SLIT_HALF_WIDTH)) ** 2, maxwell))
        errors["fraunhofer"].append(
            relative_error(np.abs(fraunhofer_slit(x, z[plane], SLIT_HALF_WIDTH)) ** 2, maxwell))
        errors["floor"].append(relative_error(maxwell, exact))
    return SLIT_HALF_WIDTH**2 / z[planes], {name: np.array(values) for name, values in errors.items()}


def plot_map(x, z, field):
    """
    Draw the simulated intensity behind the slit, and save it.

    Parameters:
        x (ndarray): Transverse grid [wavelengths].
        z (ndarray): Propagation grid [wavelengths].
        field (ndarray): Simulated complex field [x, z].

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    image = ax.imshow(np.abs(field) ** 2, origin="lower", aspect="auto", cmap=INTENSITY_CMAP, vmin=0,
                      extent=[0, z[-1], x[0], x[-1]])
    for i, number in enumerate(PROFILE_FRESNEL_NUMBERS):
        distance = SLIT_HALF_WIDTH**2 / number
        at_edge = distance > 0.9 * z[-1]
        ax.axvline(distance, color=ORANGE, linestyle="--", linewidth=1.2)
        # Stagger the labels so that closely spaced planes stay readable.
        ax.annotate(f"$N_F = {number:g}$", (distance, x[-1]), xytext=(-4 if at_edge else 4, -14 - 16 * i),
                    textcoords="offset points", ha="right" if at_edge else "left", fontsize=9)
    ax.set(title=f"Maxwell simulation of a slit of width {2 * SLIT_HALF_WIDTH:g}$\\lambda$",
           xlabel=r"$z / \lambda$", ylabel=r"$x / \lambda$")
    fig.colorbar(image, ax=ax, label="Intensity $|E_y|^2$")
    save_figure(fig, "slit_map")


def plot_profiles(x, z, field):
    """
    Draw intensity profiles at the planes set by PROFILE_FRESNEL_NUMBERS, and save them.

    Parameters:
        x (ndarray): Transverse grid [wavelengths].
        z (ndarray): Propagation grid [wavelengths].
        field (ndarray): Simulated complex field [x, z].

    Returns:
        None
    """
    fig, axes = plt.subplots(1, len(PROFILE_FRESNEL_NUMBERS), figsize=(14, 4.4), constrained_layout=True)
    for ax, number, x_range in zip(axes, PROFILE_FRESNEL_NUMBERS, PROFILE_RANGES):
        plane = np.argmin(np.abs(z - SLIT_HALF_WIDTH**2 / number))
        maxwell = np.abs(field[:, plane]) ** 2
        fraunhofer = np.abs(fraunhofer_slit(x, z[plane], SLIT_HALF_WIDTH)) ** 2
        ax.plot(x, maxwell, color=BLUE, linewidth=3, label="Maxwell (Yee)")
        ax.plot(x, np.abs(fresnel_slit(x, z[plane], SLIT_HALF_WIDTH)) ** 2, color=ORANGE, linestyle="--",
                label="Fresnel")
        ax.plot(x, fraunhofer, color=AQUA, linestyle=":",
                label="Fraunhofer")
        ax.set(title=f"$N_F = {number:g}$,  $z = {z[plane]:g}\\lambda$", xlabel=r"$x / \lambda$",
               xlim=(-x_range, x_range))
        ax.set_ylim(0, AXIS_HEADROOM * maxwell.max())
        if fraunhofer.max() > AXIS_HEADROOM * maxwell.max():
            ax.text(0.97, 0.95, f"Fraunhofer peak\nis off scale at {fraunhofer.max():.3g}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=10)
        ax.grid(True)
    axes[0].set_ylabel("Intensity")
    axes[-1].legend(loc="upper right", fontsize=10)
    save_figure(fig, "slit_profiles")


def plot_errors(fresnel_numbers, errors):
    """
    Draw the error of each approximation against Fresnel number, and save it.

    Parameters:
        fresnel_numbers (ndarray): a^2 / (lambda z) at each plane.
        errors (dict[str, ndarray]): Output of intensity_errors.

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    ax.loglog(fresnel_numbers, errors["fraunhofer"], color=AQUA, marker="o", label="Fraunhofer vs Maxwell")
    ax.loglog(fresnel_numbers, errors["fresnel"], color=ORANGE, marker="^", label="Fresnel vs Maxwell")
    ax.loglog(fresnel_numbers, errors["floor"], color=BLUE, marker="s", label="Maxwell vs exact (numerical floor)")
    ax.set(title="Validity of the diffraction approximations",
           xlabel=r"Fresnel number $N_F = a^2 / \lambda z$  (far field to the left)", ylabel="Relative intensity error")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_ylim(top=8 * errors["fraunhofer"].max())
    save_figure(fig, "slit_error")


def main():
    """
    Run the slit simulation, print the errors, and save the figures.

    Parameters:
        None

    Returns:
        None
    """
    apply_style()
    x, z, field = solve_maxwell(lambda s: slit_profile(s, SLIT_HALF_WIDTH), HALF_WIDTH, LENGTH, CELLS_PER_WAVELENGTH)
    fresnel_numbers, errors = intensity_errors(x, z, field)
    print("    N_F   z/lambda   Fresnel   Fraunhofer   floor")
    for i, number in enumerate(fresnel_numbers):
        print(f"{number:7.3f} {SLIT_HALF_WIDTH**2 / number:9.2f} {errors['fresnel'][i]:10.2e} "
              f"{errors['fraunhofer'][i]:10.2e} {errors['floor'][i]:10.2e}")
    plot_map(x, z, field)
    plot_profiles(x, z, field)
    plot_errors(fresnel_numbers, errors)


if __name__ == "__main__":
    main()
