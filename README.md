# laplace-rectangle-mixed-bc
Numerical codes for eigenfunction matching applied to Laplace eigenvalues in rectangles with mixed boundary conditions.
# Eigenfunction matching for Laplace eigenvalues in rectangles with mixed boundary conditions on the same side

This repository contains the numerical codes and figure‑generating scripts used in the paper:

> **Eigenfunction matching for Laplace eigenvalues in rectangles with mixed boundary conditions on the same side**

The work studies the Laplace eigenvalue problem on a rectangular domain where mixed Dirichlet–Neumann boundary conditions are imposed along the same side. Two configurations are considered: one with a single change point, and another with two distinct change points. The eigenvalue problem is solved by an eigenfunction matching (mode‑matching) method, and the results are validated against finite element simulations (FreeFem++).

All codes are fully documented; brief instructions are given below.

## Repository contents

| File | Description |
|------|-------------|
| first_configuration.py | Python implementation of the mode‑matching method for **Configuration 1** (single change point). Computes eigenvalues for a given truncation size N. |
| second_configuration.py | Python implementation for **Configuration 2** (M > L case). Solves the three‑subdomain problem using a block matrix formulation. |
| first_conf_freefem.edp | FreeFem++ script for Configuration 1 with M = 3π. Solves the eigenvalue problem using P2 finite elements and exports eigenfunctions to .vtk files (for ParaView). |
| second_conf_freefem.edp | FreeFem++ script for Configuration 2 with M = 3π. Analogous to the first, but with boundary condition changes at two points. |
| comparative_conf_freefem.edp | FreeFem++ script for **Case III** of Configuration 1 (mixed conditions on both top and bottom) with M = 12π. Used in the comparative spectral analysis of Section 4.3. Exports eigenfunctions as .vtu files and a CSV summary. |
| RMSE_first_conf.tex | Standalone LaTeX file to produce the log‑log convergence plot (RMSE vs. truncation N) for Configuration 1. |
| RMSE_second_conf.tex | Standalone LaTeX file for the convergence plot of Configuration 2. |

## Dependencies

### Python scripts
- Python 3.x
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)

No additional packages are needed beyond the standard scientific Python stack.

### FreeFem++ scripts
- [FreeFem++](https://freefem.org/) (version 4.9 or later recommended)
- The `iovtk` plugin (loaded in the scripts) must be available.

### LaTeX figures
- A modern LaTeX distribution (TeX Live, MiKTeX, etc.)
- Required packages: `standalone`, `fouriernc`, `amsmath`, `pgfplots` (with libraries `fillbetween`, `patterns`, `patterns.meta`)

## Usage

### 1. Compute eigenvalues with the eigenfunction matching method

**Configuration 1:**
bash
python first_configuration.py

The script prints the first eigenvalues for truncation sizes N = 10, 100, 1000 in the interval λ ∈ (0.1, 5.0).
The default geometric parameters are L = π, l = π, M = 3π.

Configuration 2:

bash
python second_configuration.py

Analogous to the first, but for the three‑subdomain problem. The output also shows eigenvalues for N = 10, 100, 1000.

Inside each script, the functions compute_eigenvalues() and compute_eigenvalues_M_greater_L() can be called with custom parameters if desired.

2. Finite element validation and eigenfunction export
Run the FreeFem++ scripts from the command line (or within the FreeFem++ IDE):

bash
FreeFem++ first_conf_freefem.edp
FreeFem++ second_conf_freefem.edp
FreeFem++ comparative_conf_freefem.edp

The first two scripts create subdirectories (e.g., eigenfunctions/) and write .vtk files of the eigenfunctions. These can be opened directly in ParaView to generate contour plots (like Figures 5, 7, and 8 in the paper).

The comparative script (comparative_conf_freefem.edp) creates a directory 41_mix/ with .vtu files and a CSV file (eigeninfo.csv) that lists the eigenvalues and L² norms.

Note: The directory‑creation command is currently a Windows exec instruction. On Linux/macOS, replace the line
exec("if not exist eigenfunctions mkdir eigenfunctions");
with
system("mkdir -p eigenfunctions");
(or the equivalent for the comparative_conf_freefem.edp script).

3. Compile the convergence plots
Each .tex file is a standalone figure. Compile with:

bash
pdflatex RMSE_first_conf.tex
pdflatex RMSE_second_conf.tex
This will produce RMSE_first_conf.pdf and RMSE_second_conf.pdf, ready for inclusion in the article.

Mesh details for the paper’s figures
The captions of the contour plots mention specific mesh sizes. These were obtained by running the FreeFem++ scripts with the resolution parameter npoints set to 128 (or higher, in the large‑M case). The reported numbers of triangles and vertices correspond to those meshes. If you need to reproduce the exact meshes, do not modify the npoints value.

Reference
If you use these codes in your own work, please cite the original paper. The bibliographic data will be added once published.

License
This project is licensed under the MIT License – see the LICENSE file for details.
