"""Reference fields for a 2D beam or slit: Gaussian beam, Fresnel, Fraunhofer, and the exact angular spectrum.
Lengths are in wavelengths and fields follow the exp(-i omega t) convention."""

import numpy as np
from scipy.special import fresnel

WAVENUMBER = 2 * np.pi
SPECTRUM_WIDTH = 2000     # x width of the periodic FFT grid, large enough to avoid wrap-around [wavelengths]


def gaussian_beam(x, z, waist):
    """
    Evaluate the 2D Gaussian beam, the paraxial solution for a Gaussian field at z = 0.

    Parameters:
        x (ndarray): Transverse position [wavelengths].
        z (float): Propagation distance [wavelengths].
        waist (float): Beam waist w0, the 1/e field radius at z = 0 [wavelengths].

    Returns:
        ndarray: Complex field, including the exp(ikz) carrier.
    """
    q = 1 + 1j * z / (np.pi * waist**2)
    return np.exp(1j * WAVENUMBER * z - x**2 / (waist**2 * q)) / np.sqrt(q)


def slit_profile(x, half_width):
    """
    Evaluate a uniformly lit slit, using half weight at grid points that land on an edge.

    Parameters:
        x (ndarray): Transverse position [wavelengths].
        half_width (float): Half width a of the slit [wavelengths].

    Returns:
        ndarray: Field amplitude at z = 0.
    """
    distance = half_width - np.abs(x)
    return np.where(np.abs(distance) < 1e-9, 0.5, (distance > 0).astype(float))


def fresnel_slit(x, z, half_width):
    """
    Evaluate the Fresnel approximation for a uniformly lit slit.

    Parameters:
        x (ndarray): Transverse position [wavelengths].
        z (float): Propagation distance [wavelengths].
        half_width (float): Half width a of the slit [wavelengths].

    Returns:
        ndarray: Complex field.
    """
    scale = np.sqrt(2 / z)
    s_high, c_high = fresnel(scale * (half_width - x))
    s_low, c_low = fresnel(scale * (-half_width - x))
    return np.exp(1j * WAVENUMBER * z) / np.sqrt(2j) * ((c_high - c_low) + 1j * (s_high - s_low))


def fraunhofer_slit(x, z, half_width):
    """
    Evaluate the Fraunhofer approximation for a uniformly lit slit.

    Parameters:
        x (ndarray): Transverse position [wavelengths].
        z (float): Propagation distance [wavelengths].
        half_width (float): Half width a of the slit [wavelengths].

    Returns:
        ndarray: Complex field.
    """
    phase = np.exp(1j * (WAVENUMBER * z + np.pi * x**2 / z))
    return phase / np.sqrt(1j * z) * 2 * half_width * np.sinc(2 * half_width * x / z)


def angular_spectrum(profile, x, z):
    """
    Propagate a field exactly (no paraxial approximation) by summing plane waves.

    Parameters:
        profile (callable): Function of x giving the field at z = 0.
        x (ndarray): Uniform output grid that contains x = 0 [wavelengths].
        z (float): Propagation distance [wavelengths].

    Returns:
        ndarray: Complex field on the grid x.
    """
    dx = x[1] - x[0]
    n = round(SPECTRUM_WIDTH / dx)
    x_wide = np.fft.fftfreq(n, 1 / (n * dx))
    k_x = 2 * np.pi * np.fft.fftfreq(n, dx)
    k_z = np.sqrt((WAVENUMBER**2 - k_x**2).astype(complex))
    field = np.fft.ifft(np.fft.fft(profile(x_wide)) * np.exp(1j * k_z * z))
    return field[np.round(x / dx).astype(int)]


def relative_error(test, reference):
    """
    Measure the root-mean-square difference between two arrays relative to the reference.

    Parameters:
        test (ndarray): Values being checked.
        reference (ndarray): Values treated as correct.

    Returns:
        float: Relative L2 error.
    """
    return np.linalg.norm(test - reference) / np.linalg.norm(reference)
