# Numerical-Solutions-to-Maxwell-s-Equations
This repository contains all code and work related to my final project in Physics 625 - Applied Optics. In this project, we code up a numerical solver of Maxwell's equations and compare to famous results in optics like the Gaussian Beam solution and Fresnel/Fraunhoffer approximations.


## Files
| File | Purpose |
|---|---|
| `maxwell_fdtd.py` | 2D Yee (leapfrog) solver for Maxwell's equations with absorbing boundaries |
| `paraxial_solvers.py` | Leapfrog Crank-Nicolson (LFCN), Crank-Nicolson, and RK4 for the paraxial wave equation |
| `analytic.py` | Gaussian beam, Fresnel, Fraunhofer, and exact angular spectrum fields |
| `plot_style.py` | Shared figure style |
| `validate_fdtd.py` | Convergence of the 2D Yee solver to the exact solution |
| `compare_maxwell_methods.py` | Euler vs leapfrog vs RK4 on Maxwell's equations |
| `compare_paraxial_methods.py` | LFCN vs Crank-Nicolson vs RK4 on the paraxial equation |
| `gaussian_beam.py` | Gaussian beam vs Maxwell as the waist shrinks |
| `slit_diffraction.py` | Fresnel and Fraunhofer vs Maxwell for a slit |

## Running
Requires Python 3 with NumPy, SciPy, and Matplotlib. Run any of the last five scripts directly, for example
`python slit_diffraction.py`. Settings are global variables at the top of each file, and figures are saved to `figures/`.
All lengths are in wavelengths and c = 1.

## Reference
C. Mross, *Numerical Solutions to Paraxial Wave Equations*, M.S. thesis, Delaware State University (2018).
