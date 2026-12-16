"""Two-dimensional Yee (leapfrog) solver for Maxwell's equations with a prescribed field on the z = 0 plane.
Units are c = eps0 = mu0 = 1 and all lengths are in wavelengths, so one optical period is one time unit."""

import numpy as np

STEPS_PER_CELL = 1.5      # time steps per period / cells per wavelength (Courant number = 1 / 1.5)
PML_THICKNESS = 1.5       # absorbing layer thickness [wavelengths]
PML_REFLECTION = 1e-6     # design reflection of the absorbing layer
PML_ORDER = 3             # polynomial grading of the absorbing layer
RAMP_PERIODS = 5          # smooth turn-on time of the source [periods]
SETTLE_PERIODS = 8        # extra time for transients to leave [periods]


def loss_coefficients(depth, dt, dx):
    """
    Build update coefficients for an absorbing layer, averaging the loss term in time (Crank-Nicolson).

    Parameters:
        depth (ndarray): Distance into the absorbing layer at each grid point, zero outside it [wavelengths].
        dt (float): Time step [periods].
        dx (float): Grid spacing [wavelengths].

    Returns:
        tuple[ndarray, ndarray]: Factors multiplying the old field and the field difference.
    """
    sigma_max = -(PML_ORDER + 1) * np.log(PML_REFLECTION) / (2 * PML_THICKNESS)
    sigma = sigma_max * (np.clip(depth, 0, None) / PML_THICKNESS) ** PML_ORDER
    keep = (1 - sigma * dt / 2) / (1 + sigma * dt / 2)
    drive = dt / dx / (1 + sigma * dt / 2)
    return keep.astype(np.float32), drive.astype(np.float32)


def solve_maxwell(profile, half_width, length, cells_per_wavelength):
    """
    March Maxwell's equations to steady state and return the complex amplitude of E_y.

    Parameters:
        profile (callable): Function of x giving the real E_y amplitude on the z = 0 plane.
        half_width (float): Physical domain covers -half_width <= x <= half_width [wavelengths].
        length (float): Physical domain covers 0 <= z <= length [wavelengths].
        cells_per_wavelength (int): Grid cells per wavelength (an even number).

    Returns:
        tuple[ndarray, ndarray, ndarray]: x, z, and the complex field U[x, z], where E_y = Re(U exp(-i omega t)).
    """
    dx = 1 / cells_per_wavelength
    steps_per_period = round(STEPS_PER_CELL * cells_per_wavelength)
    dt = 1 / steps_per_period
    n_pml = round(PML_THICKNESS * cells_per_wavelength)
    n_half = round(half_width * cells_per_wavelength) + n_pml
    n_z = round(length * cells_per_wavelength) + n_pml
    x = np.arange(-n_half, n_half + 1) * dx
    z = np.arange(n_z + 1) * dx
    x_edge = (n_half - n_pml) * dx
    z_edge = (n_z - n_pml) * dx

    # E_y sits on the nodes; H_x and H_z sit half a cell away in z and x.
    ex_keep, ex_drive = (c[:, None] for c in loss_coefficients(np.abs(x[1:-1]) - x_edge, dt, dx))
    ez_keep, ez_drive = loss_coefficients(z[1:-1] - z_edge, dt, dx)
    hx_keep, hx_drive = loss_coefficients(z[:-1] + dx / 2 - z_edge, dt, dx)
    hz_keep, hz_drive = (c[:, None] for c in loss_coefficients(np.abs(x[:-1] + dx / 2) - x_edge, dt, dx))

    e = np.zeros((x.size, z.size), dtype=np.float32)
    e_from_x = np.zeros((x.size - 2, z.size - 2), dtype=np.float32)
    e_from_z = np.zeros_like(e_from_x)
    h_x = np.zeros((x.size, z.size - 1), dtype=np.float32)
    h_z = np.zeros((x.size - 1, z.size), dtype=np.float32)

    source = profile(x)
    travel_time = np.hypot(z_edge, 2 * x_edge)
    n_steps = int(np.ceil(travel_time + RAMP_PERIODS + SETTLE_PERIODS)) * steps_per_period
    cosine_sum = np.zeros_like(e)
    sine_sum = np.zeros_like(e)

    for n in range(1, n_steps + 1):
        # H jumps from n - 3/2 to n - 1/2 using E at n - 1, which sits exactly in the middle.
        h_x *= hx_keep
        h_x += hx_drive * (e[:, 1:] - e[:, :-1])
        h_z *= hz_keep
        h_z -= hz_drive * (e[1:] - e[:-1])

        # E jumps from n - 1 to n using H at n - 1/2. It is split in two so each part gets its own absorber.
        e_from_z *= ez_keep
        e_from_z += ez_drive * (h_x[1:-1, 1:] - h_x[1:-1, :-1])
        e_from_x *= ex_keep
        e_from_x -= ex_drive * (h_z[1:, 1:-1] - h_z[:-1, 1:-1])
        np.add(e_from_x, e_from_z, out=e[1:-1, 1:-1])

        t = n * dt
        ramp = np.sin(np.pi / 2 * min(t / RAMP_PERIODS, 1)) ** 2
        e[:, 0] = source * ramp * np.cos(2 * np.pi * t)

        # Fourier transform over the final period gives the steady-state amplitude and phase.
        if n > n_steps - steps_per_period:
            cosine_sum += np.float32(np.cos(2 * np.pi * t)) * e
            sine_sum += np.float32(np.sin(2 * np.pi * t)) * e

    field = 2 / steps_per_period * (cosine_sum + 1j * sine_sum)
    return x[n_pml:-n_pml], z[:-n_pml], field[n_pml:-n_pml, :-n_pml]
