# -*- coding: utf-8 -*-
"""
Numerical support for "Eigenfunction matching for Laplace eigenvalues
in rectangles with mixed boundary conditions on the same side"
====================================================================

This module implements the eigenfunction matching (mode‑matching) method
for the second configuration with  M > L  (Section 3.3, Figure 4(c) in the paper).
The domain is split into three subdomains:

    R_I   = (0, L) × (0, l)      –  Dirichlet at y=0, Neumann at y=l
    R_II  = (L, M) × (0, l)      –  Dirichlet at y=0, Dirichlet at y=l
    R_III = (M, L+M) × (0, l)    –  Neumann at y=0, Dirichlet at y=l

The lateral sides x=0 and x=L+M are Dirichlet.

The problem is truncated to N transverse modes in each subdomain.
Continuity of u and ∂u/∂x at the two interfaces x = L and x = M yields a
homogeneous linear system of size 4N × 4N for the coefficients
(A_k, E_n, F_n, G_m).  The eigenvalue condition is det D(λ) = 0.

Because the determinant can vary over many orders of magnitude, the code
uses  np.linalg.slogdet  to obtain only the sign of the determinant, and
root‑finding is performed by a custom bisection algorithm on the sign
changes.  This completely avoids overflow / underflow problems.

The geometric parameters are fixed as:
    L = π,  l = π,  M = 3π   (so the middle subdomain has width d = 2π).

Root‑finding procedure:
    1. Evaluate sign(det D(λ)) on a uniform grid in [lam_min, lam_max].
    2. For each subinterval where the sign changes, refine the root by
       bisection.
    3. Remove duplicates and sort the eigenvalues.

Usage:
    python eigenvalues_CaseII_MgreaterL.py
    The script prints the eigenvalues for N = 10, 100, 1000.
    (Note: for N=1000 the grid is coarser to keep the computation
     time reasonable – adjust npoints as needed.)

Dependencies: numpy, scipy (only numpy used here).
"""

import numpy as np

def compute_eigenvalues_M_greater_L(N, lam_min, lam_max, npoints=1000, tol=1e-12):
    """
    Compute eigenvalues for the second configuration (M > L).

    Parameters
    ----------
    N : int
        Number of transverse modes in each subdomain (R_I, R_II, R_III).
    lam_min, lam_max : float
        Search interval for the eigenvalues.
    npoints : int, optional
        Number of grid points for the initial sign scan.
    tol : float, optional
        Convergence tolerance for the bisection.

    Returns
    -------
    roots : list of float
        Sorted eigenvalues found in the interval.
    """
    # Geometric parameters (matching the paper’s default)
    L = np.pi
    l = np.pi
    M = 3 * np.pi
    d = M - L               # length of the middle subdomain R_II

    # =================  Coupling matrices (independent of λ)  =================
    # C1: between R_I (sine basis) and R_II (Dirichlet–Dirichlet sine basis)
    # Formula: C1[n,k] = (2n/π) * (-1)^(n+k) / (n^2 - (k-1/2)^2)
    C1 = np.zeros((N, N))
    for n in range(1, N+1):
        for k in range(1, N+1):
            C1[n-1, k-1] = (2*n / np.pi) * ((-1)**(n+k)) / (n**2 - (k-0.5)**2)

    # C2: between R_II (Dirichlet–Dirichlet) and R_III (cosine basis)
    # Formula: C2[m,q] = 2q / (π (q^2 - (m-1/2)^2))
    C2 = np.zeros((N, N))
    for m in range(1, N+1):
        for n in range(1, N+1):
            C2[m-1, n-1] = (2*n / np.pi) / (n**2 - (m-0.5)**2)

    # Transverse eigenvalues γ
    gamma_I   = ((np.arange(1, N+1) - 0.5) * np.pi / l) ** 2   # sine basis
    gamma_II  = (np.arange(1, N+1) * np.pi / l) ** 2            # sine basis (DD)
    gamma_III = ((np.arange(1, N+1) - 0.5) * np.pi / l) ** 2   # cosine basis

    # =========================  Determinant sign function  =====================
    def det_sign(lam):
        """Return the sign of det D(λ) using np.linalg.slogdet."""

        # ---- Region I (R_I) evaluated at x = L (left interface) ----
        X_I = np.zeros(N)
        Xp_I = np.zeros(N)
        for k in range(1, N+1):
            g = gamma_I[k-1]
            if lam > g + 1e-12:               # oscillatory regime
                κ = np.sqrt(lam - g)
                X_I[k-1] = np.sin(κ * L)
                Xp_I[k-1] = κ * np.cos(κ * L)
            elif lam < g - 1e-12:             # exponential regime, scaled
                κ = np.sqrt(g - lam)
                u = κ * L
                # use scaled hyperbolic functions to avoid overflow
                if u > 700:
                    expm2u = 0.0
                else:
                    expm2u = np.exp(-2*u)
                X_I[k-1] = (1 - expm2u) / 2
                Xp_I[k-1] = κ * (1 + expm2u) / 2
            else:                              # linear case (λ = γ)
                X_I[k-1] = L
                Xp_I[k-1] = 1.0

        # ---- Region III (R_III) evaluated at x = M (right interface) ----
        # Note: X_III(x) satisfies Dirichlet at x = L+M, so
        #       X_III(x) ∼ sin(κ (x - (L+M))).
        #       At x = M this becomes sin(κ (M - (L+M))) = sin(-κ L) = - sin(κ L).
        X_III = np.zeros(N)
        Xp_III = np.zeros(N)
        for m in range(1, N+1):
            g = gamma_III[m-1]
            if lam > g + 1e-12:
                κ = np.sqrt(lam - g)
                X_III[m-1] = -np.sin(κ * L)
                Xp_III[m-1] = κ * np.cos(κ * L)
            elif lam < g - 1e-12:
                κ = np.sqrt(g - lam)
                u = κ * L
                if u > 700:
                    expm2u = 0.0
                else:
                    expm2u = np.exp(-2*u)
                X_III[m-1] = -(1 - expm2u) / 2
                Xp_III[m-1] = κ * (1 + expm2u) / 2
            else:
                X_III[m-1] = -L
                Xp_III[m-1] = 1.0

        # ---- Region II (R_II) – functions f_n, g_n evaluated at x = M ----
        # f_n and g_n are fundamental solutions satisfying:
        #   f_n(L)=1, f_n'(L)=0;   g_n(L)=0, g_n'(L)=1.
        # Here they are evaluated at the right endpoint x = M.
        f = np.zeros(N)
        fp = np.zeros(N)
        g = np.zeros(N)
        gp = np.zeros(N)
        for n in range(1, N+1):
            gamm = gamma_II[n-1]
            if lam > gamm + 1e-12:
                κ = np.sqrt(lam - gamm)
                f[n-1] = np.cos(κ * d)
                fp[n-1] = -κ * np.sin(κ * d)
                g[n-1] = np.sin(κ * d) / κ
                gp[n-1] = np.cos(κ * d)
            elif lam < gamm - 1e-12:
                κ = np.sqrt(gamm - lam)
                u = κ * d
                if u > 700:
                    expm2u = 0.0
                else:
                    expm2u = np.exp(-2*u)
                f[n-1] = (1 + expm2u) / 2
                fp[n-1] = κ * (1 - expm2u) / 2
                g[n-1] = (1 - expm2u) / (2*κ)
                gp[n-1] = (1 + expm2u) / 2
            else:                              # linear case
                f[n-1] = 1.0
                fp[n-1] = 0.0
                g[n-1] = d
                gp[n-1] = 1.0

        # ======================  Assemble matrix D (4N × 4N) ===================
        total = 4 * N
        D = np.zeros((total, total))
        # Block ordering: A (0..N-1), E (N..2N-1), F (2N..3N-1), G (3N..4N-1)
        offA = 0
        offE = N
        offF = 2 * N
        offG = 3 * N

        # 1. Continuity of u at x = L
        for p in range(N):
            D[offA + p, offA + p] = X_I[p]
            for n in range(N):
                D[offA + p, offE + n] = -C1[n, p]

        # 2. Continuity of u_x at x = L
        for p in range(N):
            D[offE + p, offA + p] = Xp_I[p]
            for n in range(N):
                D[offE + p, offF + n] = -C1[n, p]

        # 3. Continuity of u at x = M
        for q in range(N):
            D[offF + q, offE + q] = -f[q]
            D[offF + q, offF + q] = -g[q]
            for m in range(N):
                D[offF + q, offG + m] = C2[m, q] * X_III[m]

        # 4. Continuity of u_x at x = M
        for q in range(N):
            D[offG + q, offE + q] = -fp[q]
            D[offG + q, offF + q] = -gp[q]
            for m in range(N):
                D[offG + q, offG + m] = C2[m, q] * Xp_III[m]

        # Return only the sign of the determinant (0 if singular)
        sign, _ = np.linalg.slogdet(D)
        return sign

    # ========================  Root bracketing and refinement  =================
    lam_vals = np.linspace(lam_min, lam_max, npoints)
    det_vals = [det_sign(lam) for lam in lam_vals]

    # Bisection on the sign function
    def bisect(f, a, b, fa, fb, tol, maxiter=200):
        for _ in range(maxiter):
            c = (a + b) / 2
            fc = f(c)
            if fc == 0 or (b - a) / 2 < tol:
                return c
            if fa * fc < 0:
                b, fb = c, fc
            else:
                a, fa = c, fc
        return (a + b) / 2

    roots = []
    for i in range(len(lam_vals)-1):
        if det_vals[i] * det_vals[i+1] < 0:
            try:
                root = bisect(det_sign, lam_vals[i], lam_vals[i+1],
                              det_vals[i], det_vals[i+1], tol)
                roots.append(root)
            except Exception:
                pass  # skip if bisection fails (should not happen)

    # Remove duplicates and sort
    roots = sorted(set(np.round(roots, decimals=8)))
    return roots


# =============================  Main execution  ================================
if __name__ == "__main__":
    for N in [10, 100, 1000]:
        # Adjust scan points depending on N to keep run time reasonable
        if N == 10:
            npoints = 1000
        elif N == 100:
            npoints = 500
        else:  # N == 1000
            npoints = 200

        print(f"\nN = {N}, npoints = {npoints}, M = 3π")
        evals = compute_eigenvalues_M_greater_L(N, lam_min=0.1, lam_max=5.0, npoints=npoints)
        print("Eigenvalues:", np.array_str(np.array(evals), precision=5, suppress_small=True))
