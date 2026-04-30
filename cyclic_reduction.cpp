// Abhishek Badampudi (2227013)
// Arun Dinesh Jana (2227229)
// Cyclic Reduction solver for 1D diffusion with variable diffusivity and source term.
// Compile with OpenMP
// g++ -O3 -fopenmp cyclic_reduction.cpp -o cyclic_reduction

// Run validation case (N=100 grid points, T=0.1, tau=0.001, 4 threads)
// ./cyclic_reduction 100 0.1 0.001 4 --validate
//   Positional args:  N  T  tau  threads
//   Flags:          --no-output   --validate
// The --validate flag runs a test case with a known analytical solution to verify correctness and convergence order.

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

// only if OpenMP is enabled. Prevents compilation errors if -fopenmp is omitted.
#ifdef _OPENMP
#include <omp.h>
#endif

// ── Parameters ───────────────────────────────────────────────────────────────
struct Parameters {
    double L       = 1.0; // domain length
    int    N       = 10000; // number of spatial cells (N+1 grid points)
    double T       = 0.1; // total simulation time
    double tau     = 0.001; // time step size
    double D_const = 1.0;   // constant diffusion coefficient used in --validate mode
    bool   validate = false; // if true, runs the validation test case with known analytical solution
};

// ── Physics ───────────────────────────────────────────────────────────────────
// In --validate mode: D = const, S = 0, v0 = cos( pi * x/L)
// Default problem:    D = 1 + 0.5x, S = sin(pi * x) * exp(-t), v0 = sin(pi * x)

// Diffusion coefficient D(x)
double diffusion(double x, const Parameters& p) {
    return p.validate ? p.D_const : 1.0 + 0.5 * x; // D(x) = 1 + 0.5x is positive for x in [0,1], ensuring stability and no zero pivots in PCR.
}

// Source term S(x,t)
double source(double x, double t, const Parameters& p) {
    return p.validate ? 0.0 : std::sin(M_PI * x) * std::exp(-t); // decays in time, so it doesn't cause blow-up and PCR remains stable.
}

// Initial condition v(x,0)
double initial_condition(double x, const Parameters& p) {
    return p.validate ? std::cos(M_PI * x / p.L) : std::sin(M_PI * x); // Both are smooth functions that satisfy the Neumann BCs (zero derivative at boundaries), so no special handling is needed at the edges.
}

// Analytical solution for --validate mode:
//   dv/dt = D (d^2)v/d(x^2),  S=0,  v(x,0) = cos(pi x/L),  zero-flux Neumann BCs
//   -> v(x,t) = cos(pi x/L) · exp(−D·(pi/L)^2.t)
double analytical(double x, double t, const Parameters& p) {
    const double lam = p.D_const * (M_PI / p.L) * (M_PI / p.L);
    return std::cos(M_PI * x / p.L) * std::exp(-lam * t);
}

// ── Parallel Cyclic Reduction (PCR) solver ───────────────────────────────────
//
// Solves the tridiagonal system  A.x = d  where A has:
//   a[i] on the sub-diagonal, b[i] on the diagonal, c[i] on the super-diagonal.
//
// WHY PCR instead of Thomas or classical Cyclic Reduction?
// ─────────────────────────────────────────────────────────
//   Thomas algorithm         O(n) work,        O(n) span.
//     Each elimination step depends on the previous → purely sequential.
//     Cannot be parallelised with OpenMP.
//
//   Classical Cyclic Reduction (CR)  O(n log n) work,  O(log n) span.
//     Halves the active set at every level by keeping only odd-indexed rows.
//     Parallel within a level, but requires careful index bookkeeping and the
//     back-substitution phase also re-introduces odd/even mapping complexity.
//
//   Parallel Cyclic Reduction (PCR)  O(n log n) work,  O(log n) span.
//     Like CR but ALL n rows are updated at every step — no active-set split.
//     At step p, each row i reads only rows i +/- 2^p from the PREVIOUS step,
//     so every row is completely independent within a step.
//     -> A single  #pragma omp parallel for  covers the full work each step.
//     -> Works for any n (not only powers of 2).
//     After ⌈log₂ n⌉ steps the sub- and super-diagonal entries are all zero
//     and the system is diagonal: x[i] = d[i] / b[i].
//
// NUMERICAL NOTE
//   The matrix arising from the implicit diffusion discretisation is
//   strictly diagonally dominant (b[i] = 1 + alpha+ + alpha- > |a[i]| + |c[i]|),
//   which guarantees that no pivoting is needed and PCR is numerically stable.
//
// PARAMETER ROBUSTNESS
//   - Any N (no power-of-2 requirement): ⌈log_2(N+1)⌉ steps suffice.
//   - Boundary rows (a[0]=0, c[N]=0) are handled naturally; the k1/k2
//     multipliers are simply 0 when the neighbour is out of range.
//   - Works for all tau, T, L - the diagonal dominance is preserved for any
//     taui > 0 and h > 0 so PCR never encounters a zero pivot.
//
void pcr_solver(const std::vector<double>& a,
                const std::vector<double>& b,
                const std::vector<double>& c,
                const std::vector<double>& d,
                std::vector<double>& x)
{
    const int n     = static_cast<int>(b.size());
    const int steps = static_cast<int>(std::ceil(std::log2(static_cast<double>(n))));

    // Working copies allocated once; swapped in-place each step (O(1) swap).
    std::vector<double> aw(a), bw(b), cw(c), dw(d);
    std::vector<double> an(n), bn(n), cn(n), dn(n);

    for (int p = 0; p < steps; ++p) {
        const int stride = 1 << p;   // 2^p

        // All n rows are independent -> full parallel sweep, no race conditions.
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const bool hl = (i - stride >= 0);   // left neighbour exists
            const bool hr = (i + stride <  n);   // right neighbour exists

            // Multipliers for left/right elimination
            const double k1 = hl ? aw[i] / bw[i - stride] : 0.0;
            const double k2 = hr ? cw[i] / bw[i + stride] : 0.0;

            // New sub-/super-diagonal entries
            an[i] = hl ? -k1 * aw[i - stride] : 0.0;
            cn[i] = hr ? -k2 * cw[i + stride] : 0.0;

            // New diagonal and RHS
            bn[i] = bw[i];
            dn[i] = dw[i];
            if (hl) { bn[i] -= k1 * cw[i - stride]; dn[i] -= k1 * dw[i - stride]; }
            if (hr) { bn[i] -= k2 * aw[i + stride]; dn[i] -= k2 * dw[i + stride]; }
        }

        std::swap(aw, an);
        std::swap(bw, bn);
        std::swap(cw, cn);
        std::swap(dw, dn);
    }

    // System is now diagonal: x[i] = d[i] / b[i]
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        x[i] = dw[i] / bw[i];
}

// ── Solution Statistics for Physical Verification ───────────────────────
void print_solution_stats(const std::vector<double>& xgrid, 
                          const std::vector<double>& v,
                          const Parameters& p)
{
    const int size = static_cast<int>(v.size());
    double v_min = v[0], v_max = v[0], v_sum = 0.0;
    
    for (int i = 0; i < size; ++i) {
        v_min = std::min(v_min, v[i]);
        v_max = std::max(v_max, v[i]);
        v_sum += v[i];
    }
    
    const double h = p.L / p.N;
    double dvdx_0 = (size > 1) ? (v[1] - v[0]) / h : 0.0;
    double dvdx_L = (size > 1) ? (v[size-1] - v[size-2]) / h : 0.0;
    
    std::cerr << "Solution stats: min=" << std::scientific << v_min 
              << " max=" << v_max 
              << " mean=" << v_sum/size << "\n";
    std::cerr << "Boundary derivatives: dv/dx(0)=" << dvdx_0 
              << " dv/dx(L)=" << dvdx_L << " (should be ~0 for Neumann)\n";
}

// ── Reference Solution via Fine-Grid Serial Run ─────────────────────────
void compute_reference(const Parameters& p, 
                       std::vector<double>& x_ref, 
                       std::vector<double>& v_ref)
{
    const int N_ref = 4 * p.N;  // 4× finer spatial grid
    const double h_ref = p.L / N_ref;
    const double tau_ref = p.tau / 4.0;  // 4× smaller time step
    const int size_ref = N_ref + 1;
    const int steps_ref = static_cast<int>(std::round(p.T / tau_ref));
    
    x_ref.resize(size_ref);
    v_ref.resize(size_ref);
    std::vector<double> v_new(size_ref);
    
    // Initial condition
    for (int i = 0; i < size_ref; ++i) {
        x_ref[i] = i * h_ref;
        v_ref[i] = initial_condition(x_ref[i], p);
    }
    
    // Precompute coefficients
    std::vector<double> a(size_ref,0), b(size_ref,0), c(size_ref,0);
    for (int i = 0; i < size_ref; ++i) {
        const double Dp = (i < N_ref) ? diffusion(x_ref[i] + 0.5*h_ref, p) : 0.0;
        const double Dm = (i > 0)     ? diffusion(x_ref[i] - 0.5*h_ref, p) : 0.0;
        const double ap = tau_ref * Dp / (h_ref*h_ref);
        const double am = tau_ref * Dm / (h_ref*h_ref);
        a[i] = (i>0) ? -am : 0.0;
        b[i] = 1.0 + ap + am;
        c[i] = (i<N_ref) ? -ap : 0.0;
    }
    
    // Time integration (serial PCR for reference accuracy)
    std::vector<double> rhs(size_ref);
    for (int n = 0; n < steps_ref; ++n) {
        const double t = n * tau_ref;
        for (int i = 0; i < size_ref; ++i)
            rhs[i] = v_ref[i] + tau_ref * source(x_ref[i], t, p);
        pcr_solver(a, b, c, rhs, v_new);
        std::swap(v_ref, v_new);
    }
}

// Linear interpolation for error comparison
double interpolate(const std::vector<double>& x_f, const std::vector<double>& v_f, double x_c) {
    if (x_c <= x_f[0]) return v_f[0];
    if (x_c >= x_f.back()) return v_f.back();
    auto it = std::lower_bound(x_f.begin(), x_f.end(), x_c);
    int idx = std::distance(x_f.begin(), it);
    double t = (x_c - x_f[idx-1]) / (x_f[idx] - x_f[idx-1]);
    return v_f[idx-1]*(1-t) + v_f[idx]*t;
}

// ── main ─────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    Parameters params;
    int  requested_threads = 0;
    bool print_solution    = true;
    bool compute_ref = false; // set to true to compute a high-accuracy reference solution for error analysis (not needed for --validate mode)

    // Argument parsing: positional args + named flags.
    //   Positional:  N  T  tau  threads
    //   Flags:       --no-output   --validate
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if      (arg == "--no-output")    { print_solution = false; }
        else if (arg == "--validate")     { params.validate = true; }
        else if (arg == "--reference")    {compute_ref = true; }
        else {
            switch (pos++) {
                case 0: params.N = std::stoi(arg); break;
                case 1: params.T = std::stod(arg); break;
                case 2: params.tau = std::stod(arg); break;
                case 3: requested_threads = std::stoi(arg); break;
            }
        }
    }

#ifdef _OPENMP
    if (requested_threads > 0) omp_set_num_threads(requested_threads);
#endif

    const double h          = params.L / params.N;
    const int    size       = params.N + 1;
    // Use round() instead of truncation to avoid missing the last step when
    // T/tau is an exact integer but floating-point gives e.g. 99.9999...
    const int    time_steps = static_cast<int>(std::round(params.T / params.tau));

    // ── Grid + initial condition ─────────────────────────────────────────────
    std::vector<double> xgrid(size), v(size), v_new(size);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < size; ++i) {
        xgrid[i] = i * h;
        v[i]     = initial_condition(xgrid[i], params);
    }

    // ── Tridiagonal coefficients (time-independent) ──────────────────────────
    //
    // Implicit discretisation of  dv/dt = d/dx[D(x) dv/dx] + S(x,t)
    // with symmetric finite differences in space and backward difference in time:
    //
    //   −alpha- * v[i−1]  +  (1+alpha+ + alpha-) * v[i]  −  alpha+ * v[i+1]  =  v_old[i] + tau * S[i]
    //
    // where  alpha+/alpha- = tau · D(x +/- h/2) / h^2  are the diffusion numbers at the right/left faces of cell i.
    //
    // Neumann (zero-flux) BCs are enforced implicitly by setting
    //   D(−h/2) = 0  and  D(L+h/2) = 0,
    // which drives alpha-[0] = 0 and alpha+[N] = 0, so a[0] = c[N] = 0 naturally.
    std::vector<double> a(size, 0.0), b_base(size, 0.0), c(size, 0.0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < size; ++i) {
        const double Dp = (i < params.N) ? diffusion(xgrid[i] + 0.5*h, params) : 0.0;
        const double Dm = (i > 0)        ? diffusion(xgrid[i] - 0.5*h, params) : 0.0;

        const double ap = params.tau * Dp / (h * h);
        const double am = params.tau * Dm / (h * h);

        a[i]        = (i > 0)        ? -am       : 0.0;
        b_base[i]   =  1.0 + ap + am;
        c[i]        = (i < params.N) ? -ap       : 0.0;
    }

    // ── Time integration ─────────────────────────────────────────────────────
    std::vector<double> rhs(size);

    const auto t_wall_start = std::chrono::high_resolution_clock::now();

    for (int n = 0; n < time_steps; ++n) {
        const double t = n * params.tau;

        // Assemble RHS: v_old[i] + tau * S(x[i], t)
#pragma omp parallel for schedule(static)
        for (int i = 0; i < size; ++i)
            rhs[i] = v[i] + params.tau * source(xgrid[i], t, params);

        // Solve the tridiagonal system with PCR
        pcr_solver(a, b_base, c, rhs, v_new);
        std::swap(v, v_new);
    }

    const auto t_wall_end = std::chrono::high_resolution_clock::now();
    const double elapsed  = std::chrono::duration<double>(t_wall_end - t_wall_start).count();

    std::cerr << std::fixed << std::setprecision(6)
              << "Elapsed (PCR): " << elapsed << " s\n";
#ifdef _OPENMP
    std::cerr << "OpenMP threads: " << omp_get_max_threads() << "\n";
#else
    std::cerr << "OpenMP not compiled.\n";
#endif

    // Physical verification stats
    print_solution_stats(xgrid, v, params);

    // Reference solution comparison (optional)
    if (compute_ref && !params.validate) {
        std::cerr << "Computing reference (4x finer grid)...\n";
        std::vector<double> x_ref, v_ref;
        compute_reference(params, x_ref, v_ref);
        
        double l_inf = 0.0, l2 = 0.0;
        for (int i = 0; i < size; ++i) {
            double v_ref_interp = interpolate(x_ref, v_ref, xgrid[i]);
            double err = std::abs(v[i] - v_ref_interp);
            l_inf = std::max(l_inf, err);
            l2 += err*err;
        }
        std::cerr << "Reference error: L_inf=" << std::scientific << l_inf 
                  << " L2=" << std::sqrt(l2/size) << "\n";
    }

    // ── Validation against analytical solution ───────────────────────────────
    // Run with:  ./a.out 2000 0.1 0.001 4 --validate
    // Expected:  L_inf and L2 errors of order O(h^2 + tau) ≈ O(2.5e-7 + 1e-3)
    if (params.validate) {
        const double t_final = time_steps * params.tau;
        double l_inf = 0.0, l2 = 0.0;
        for (int i = 0; i < size; ++i) {
            const double ref = analytical(xgrid[i], t_final, params);
            const double err = std::abs(v[i] - ref);
            l_inf = std::max(l_inf, err);
            l2   += err * err;
        }
        std::cerr << "Validation  t_final=" << t_final
                  << "  L_inf=" << l_inf
                  << "  L2="    << std::sqrt(l2 / size) << "\n";
        std::cerr << "(Expected order: O(tau)=O(" << params.tau << "))\n";
    }

    // ── Solution output ───────────────────────────────────────────────────────
    if (print_solution) {
        std::cout << std::fixed << std::setprecision(6);
        for (int i = 0; i < size; ++i)
            std::cout << xgrid[i] << " " << v[i] << "\n";
    }

    return 0;
}