"""Solvers for the linear paraxial wave equation u_z = i u_xx / (2k): Leapfrog Crank-Nicolson, Crank-Nicolson, and RK4.
Lengths are in wavelengths, so k = 2 pi, and u = 0 at both ends of the x grid."""

import numpy as np
from scipy.linalg import solve_banded

WAVENUMBER = 2 * np.pi


def second_derivative(u, dx):
    """
    Approximate u_xx with centered differences and u = 0 beyond the grid.

    Parameters:
        u (ndarray): Complex envelope on a uniform grid.
        dx (float): Grid spacing [wavelengths].

    Returns:
        ndarray: Second derivative of u.
    """
    result = -2 * u
    result[1:] += u[:-1]
    result[:-1] += u[1:]
    return result / dx**2


def crank_nicolson_step(u, dx, step):
    """
    Advance u by one step, averaging u_xx between the start and end of the step.

    Parameters:
        u (ndarray): Complex envelope at the start of the step.
        dx (float): Grid spacing [wavelengths].
        step (float): Distance advanced in z [wavelengths].

    Returns:
        ndarray: Complex envelope at the end of the step.
    """
    r = 1j * step / (4 * WAVENUMBER * dx**2)
    bands = np.empty((3, u.size), dtype=complex)
    bands[0] = bands[2] = -r
    bands[1] = 1 + 2 * r
    right_side = u + r * dx**2 * second_derivative(u, dx)
    return solve_banded((1, 1), bands, right_side)


def solve_crank_nicolson(u0, dx, distance, n_steps):
    """
    Propagate an envelope with the Crank-Nicolson method.

    Parameters:
        u0 (ndarray): Envelope at z = 0.
        dx (float): Grid spacing [wavelengths].
        distance (float): Propagation distance [wavelengths].
        n_steps (int): Number of z steps.

    Returns:
        ndarray: Complex envelope at z = distance.
    """
    u = u0.astype(complex)
    for _ in range(n_steps):
        u = crank_nicolson_step(u, dx, distance / n_steps)
    return u


def solve_lfcn(u0, dx, distance, n_steps):
    """
    Propagate an envelope with Leapfrog Crank-Nicolson, which jumps from level n - 1 to n + 1 (Mross 2018, Eq. 3.27).

    Parameters:
        u0 (ndarray): Envelope at z = 0.
        dx (float): Grid spacing [wavelengths].
        distance (float): Propagation distance [wavelengths].
        n_steps (int): Number of z steps.

    Returns:
        ndarray: Complex envelope at z = distance.
    """
    dz = distance / n_steps
    previous = u0.astype(complex)
    current = crank_nicolson_step(previous, dx, dz)
    for _ in range(n_steps - 1):
        # With no Kerr term the middle level drops out, leaving a Crank-Nicolson step of size 2 dz.
        previous, current = current, crank_nicolson_step(previous, dx, 2 * dz)
    return current


def solve_rk4(u0, dx, distance, n_steps):
    """
    Propagate an envelope with the classical fourth-order Runge-Kutta method.

    Parameters:
        u0 (ndarray): Envelope at z = 0.
        dx (float): Grid spacing [wavelengths].
        distance (float): Propagation distance [wavelengths].
        n_steps (int): Number of z steps.

    Returns:
        ndarray: Complex envelope at z = distance.
    """
    dz = distance / n_steps
    factor = 1j / (2 * WAVENUMBER)
    u = u0.astype(complex)
    for _ in range(n_steps):
        k1 = factor * second_derivative(u, dx)
        k2 = factor * second_derivative(u + dz / 2 * k1, dx)
        k3 = factor * second_derivative(u + dz / 2 * k2, dx)
        k4 = factor * second_derivative(u + dz * k3, dx)
        u = u + dz / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u
