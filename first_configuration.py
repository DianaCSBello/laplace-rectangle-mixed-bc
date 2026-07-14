# -*- coding: utf-8 -*-
"""
Numerical support for "Eigenfunction matching for Laplace eigenvalues
in rectangles with mixed boundary conditions on the same side"
====================================================================

This module implements the eigenfunction matching (mode‑matching) method
for the first configuration (Case I) described in Section 2 of the paper.
It solves the transcendental equation det(D(λ)) = 0 derived from the
continuity conditions at the interface x = L, and returns the first few
eigenvalues λ for a given truncation size N.

The problem parameters are:
    L    : length of subdomain R_I = (0,L) × (0,l)
    M    : length of subdomain R_II = (L, L+M) × (0,l)
    l    : height of the rectangle (y‑direction)

Boundary conditions (Case I):
    u(x,0) = 0,   x ∈ (0, L+M)
    u_y(x,l)= 0,  x ∈ (0, L)
    u(x,l) = 0,   x ∈ (L, L+M)
    u(0,y) = u(L+M,y) = 0,   y ∈ (0,l)

The infinite system (Eqs. (3.13)–(3.14) in the paper) is truncated to N
transverse modes in each subdomain.  The resulting N×N matrix F(λ) has entries
    F_{nm} = C_{nm} [ X'_{I,m}(L) X_{II,n}(L) − X_{I,m}(L) X'_{II,n}(L) ],
where C_{nm} are the coupling coefficients, and the functions X are
piecewise trigonometric/hyperbolic depending on whether λ is larger or
smaller than the corresponding transverse eigenvalue.

To avoid overflow when λ < γ and the argument of sinh is large, the
hyperbolic functions are scaled by exp(−κL) (and similarly for M) –
this is equivalent to working with (1 − exp(−2κL))/2 instead of
sinh(κL)exp(−κL).  The determinant is unaffected by the scaling because
each row receives the same factor.

Root finding:
    1. Evaluate det F(λ) on a uniform grid in [lam_min, lam_max].
    2. Locate intervals where the determinant changes sign.
    3. Refine each root using Brent’s method (scipy.optimize.brentq).

Usage:
    python eigenvalues_CaseI.py
    The script prints the eigenvalues for N = 10, 100, 1000.

Dependencies: numpy, scipy
"""

import numpy as np
from scipy.optimize import brentq

# --- Geometric parameters (fixed) ---
L = np.pi          # length of subdomain R_I in the x‑direction
l = np.pi          # total height (y‑direction)
M = 3 * np.pi      # length of subdomain R_II in the x‑direction

def compute_eigenvalues(N, lam_min, lam_max, npoints=1000):
    """
    Compute the first few eigenvalues using a truncation of N modes.

    Parameters
    ----------
    N : int
        Number of transverse modes retained in each subdomain.
    lam_min, lam_max : float
        Search interval for the eigenvalues.
    npoints : int, optional
        Number of grid points for the initial sign‑change scan.

    Returns
    -------
    roots : list of float
        Sorted list of eigenvalues (λ) found in the interval.
    """
    # ---------- Precompute coupling coefficients C_{n,m} (independent of λ) ----------
    C = np.zeros((N, N))
    for n in range(N):
        n1 = n + 1                     # physical index n = 1,2,...
        for m in range(N):
            m1 = m + 1                  # physical index m = 1,2,...
            # Analytic formula: C_{n,m} = (-1)^{n+m} * 2n / [π (n² - (m-1/2)²)]
            C[n, m] = ((-1) ** (n1 + m1) * (2 * n1)) / (np.pi * (n1**2 - (m1 - 0.5)**2))

    # Transverse eigenvalues γ
    # R_I :  γ_{I,k} = ((k-1/2)π/l)²   (Neumann at y=l, Dirichlet at y=0)
    gamma_I = ((np.arange(1, N + 1) - 0.5) * np.pi / l) ** 2
    # R_II:  γ_{II,n} = (nπ/l)²        (Dirichlet at y=0 and y=l)
    gamma_II = (np.arange(1, N + 1) * np.pi / l) ** 2

    def det_func(lam):
        """Evaluate the determinant of the scaled matrix F(λ)."""
        # ---- R_I quantities (columns) ----
        X_I_scaled = np.zeros(N)
        X_I_prime_scaled = np.zeros(N)
        for m in range(N):
            g = gamma_I[m]
            if lam > g + 1e-12:                     # sine regime
                kappa = np.sqrt(lam - g)
                X_I_scaled[m] = np.sin(kappa * L)
                X_I_prime_scaled[m] = kappa * np.cos(kappa * L)
            elif lam < g - 1e-12:                   # hyperbolic, scaled
                kappa = np.sqrt(g - lam)
                u = kappa * L
                # scaling factor exp(-u) already applied:
                # sinh(u) ≈ exp(u)/2  =>  scaled_sinh = (1 - exp(-2u))/2
                if u > 30:                           # exp(-2u) negligible
                    expm2u = 0.0
                else:
                    expm2u = np.exp(-2 * u)
                X_I_scaled[m] = (1 - expm2u) / 2
                X_I_prime_scaled[m] = kappa * (1 + expm2u) / 2
            else:                                   # linear case (λ = γ)
                X_I_scaled[m] = L
                X_I_prime_scaled[m] = 1.0

        # ---- R_II quantities (rows) ----
        X_II_scaled = np.zeros(N)
        X_II_prime_scaled = np.zeros(N)
        for n in range(N):
            g = gamma_II[n]
            if lam > g + 1e-12:
                kappa = np.sqrt(lam - g)
                # Dirichlet at x=L+M: X_II ~ sin(κ (x - (L+M)))
                # at x=L this gives -sin(κ M)
                X_II_scaled[n] = -np.sin(kappa * M)
                X_II_prime_scaled[n] = kappa * np.cos(kappa * M)
            elif lam < g - 1e-12:
                kappa = np.sqrt(g - lam)
                u = kappa * M
                if u > 30:
                    expm2u = 0.0
                else:
                    expm2u = np.exp(-2 * u)
                X_II_scaled[n] = - (1 - expm2u) / 2
                X_II_prime_scaled[n] = kappa * (1 + expm2u) / 2
            else:
                X_II_scaled[n] = -M
                X_II_prime_scaled[n] = 1.0

        # ---- Assemble matrix F (N×N) ----
        F = np.zeros((N, N))
        for n in range(N):
            for m in range(N):
                # F_{nm} = C_{nm} [ X_I' * X_II - X_I * X_II' ]
                F[n, m] = C[n, m] * (X_I_prime_scaled[m] * X_II_scaled[n] -
                                      X_I_scaled[m] * X_II_prime_scaled[n])
        return np.linalg.det(F)

    # ---- Root bracketing and refinement ----
    lam_vals = np.linspace(lam_min, lam_max, npoints)
    det_vals = np.array([det_func(lam) for lam in lam_vals])

    roots = []
    for i in range(len(lam_vals) - 1):
        if det_vals[i] * det_vals[i + 1] < 0:   # sign change -> root inside
            try:
                root = brentq(det_func, lam_vals[i], lam_vals[i + 1])
                roots.append(root)
            except ValueError:
                pass   # may fail if the function is too steep or not continuous

    # Remove duplicates (rounding errors) and sort
    roots = sorted(set(np.round(roots, decimals=8)))
    return roots


if __name__ == "__main__":
    # Example: compare truncations N = 10, 100, 1000
    for N in [10, 100, 1000]:
        print(f"\nN = {N}")
        evals = compute_eigenvalues(N, lam_min=0.1, lam_max=5.0, npoints=1000)
        print("Eigenvalues:", np.array_str(np.array(evals), precision=5, suppress_small=True))