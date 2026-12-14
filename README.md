# Parallel Cyclic Reduction for the 1D Diffusion Equation

C++ and OpenMP code that solves the 1D diffusion equation with an implicit method, and compares four ways to solve the
tridiagonal system that appears in every time step.

| File | Solver | Work per time step |
|---|---|---|
| `serial_gausseli.cpp` | Gaussian elimination on the full matrix | O(N³) |
| `serial_thomas.cpp` | Thomas algorithm | O(N) |
| `parallel_thomas.cpp` | Thomas algorithm, OpenMP only for the right-hand side | O(N) |
| `cyclic_reduction.cpp` | Parallel cyclic reduction (PCR) with OpenMP | O(N log N) |

## Problem

$$\frac{\partial v}{\partial t} = \frac{\partial}{\partial x}\left(D(x)\frac{\partial v}{\partial x}\right) + S(x,t), \qquad x \in [0,1]$$

with zero-flux (Neumann) boundaries, D(x) = 1 + 0.5x, S(x,t) = sin(πx) exp(-t) and v(x,0) = sin(πx).

- Time: backward Euler
- Space: finite differences in flux form, with D evaluated between the grid points
- The matrix is strictly diagonally dominant, so no pivoting is needed

## Why PCR?

The Thomas algorithm is fast, but every row needs the result of the row before it, so one system cannot be solved in parallel.
PCR removes the neighbours at distance 1, 2, 4, 8 and so on. Within one of these sweeps, all rows are independent and can be
computed in parallel. The price is more work: for N = 100,000, PCR needs 17 sweeps over all rows.

## Build and run

```bash
g++ -O3 serial_gausseli.cpp -o serial_gausseli
g++ -O3 serial_thomas.cpp -o serial_thomas
g++ -O3 -fopenmp parallel_thomas.cpp -o parallel_thomas
g++ -O3 -fopenmp cyclic_reduction.cpp -o cyclic_reduction

# arguments: N  T  tau  threads
./cyclic_reduction 100000 0.1 0.001 8 --no-output
./parallel_thomas  100000 0.1 0.001 8 --no-output

# check against the exact solution
./cyclic_reduction 100 0.1 0.001 4 --validate --no-output
```

`serial_gausseli` and `serial_thomas` have no arguments and use N = 20.

## Checks

**Exact solution.** With D = 1, S = 0 and v(x,0) = cos(πx), the exact solution is cos(πx) exp(-π²t). For N = 100, τ = 0.001 and
T = 0.1, the largest error is 1.10 × 10⁻².

**Convergence.** The error halves when h or τ is halved, so the method is first order in both. It is first order in h because the
boundary points are treated like full cells, although they are half cells.

| N (τ = 10⁻⁵) | Largest error | | τ (N = 4000) | Largest error |
|---|---|---|---|---|
| 50 | 1.83 × 10⁻² | | 0.01 | 1.77 × 10⁻² |
| 100 | 9.20 × 10⁻³ | | 0.005 | 9.12 × 10⁻³ |
| 200 | 4.62 × 10⁻³ | | 0.0025 | 4.72 × 10⁻³ |
| 400 | 2.32 × 10⁻³ | | | |

**Solver comparison.** For N = 20, all four solvers print the same solution (six decimals). For N = 2000, PCR and Thomas do too.

## Strong scaling of PCR

N = 100,000, 100 time steps.

**Desktop PC** (Intel Core i5-12600KF, 16 threads, GCC 13.3, median of five runs):

| Threads | Time (s) | Speed-up |
|---|---|---|
| 1 | 0.697 | 1.00 |
| 2 | 0.459 | 1.52 |
| 4 | 0.346 | 2.01 |
| 8 | 0.372 | 1.87 |
| 16 | 0.315 | 2.21 |

**Cluster node** (University of Wuppertal):

| Threads | Time (s) | Speed-up |
|---|---|---|
| 1 | 5.937 | 1.00 |
| 2 | 3.516 | 1.69 |
| 4 | 2.471 | 2.40 |
| 8 | 1.833 | 3.24 |
| 12 | 1.613 | 3.68 |
| 16 | 1.590 | 3.73 |
| 20 | 1.579 | 3.76 |
| 24 | 1.599 | 3.71 |

The speed-up grows slowly and then stops. A likely reason is the memory bandwidth, because every sweep reads and writes eight large arrays.

## Result

On the desktop PC, the Thomas algorithm on one thread needs 0.175 s for the same problem. That is 1.8 times faster than PCR on
16 threads. For a single tridiagonal system on a CPU, the simple serial algorithm wins, because PCR does much more work.

## Authors

Abhishek Badampudi and Arun Dinesh Jana, Bergische Universität Wuppertal. Term project for the course "Numerical Methods in
Classical Field Theory and Quantum Mechanics"; the exercise was set by Dr. Tomasz Korzec.
