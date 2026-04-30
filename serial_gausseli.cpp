// Serial Gauss Elimination

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>

// ==========================================================
// =================== PARAMETERS ===========================
// ==========================================================

struct Parameters {
    double L = 1.0;        // domain length
    int N = 20;            // number of intervals (N+1 grid points)
    double T = 0.1;        // final time
    double tau = 0.001;    // time step
};

// ==========================================================
// =================== USER FUNCTIONS =======================
// ==========================================================

// Diffusion coefficient D(x)
double diffusion(double x) {
    return 1.0 + 0.5 * x;   // changeable
}

// Source term S(x,t)
double source(double x, double t) {
    return std::sin(M_PI * x) * std::exp(-t); // changeable
}

// Initial condition
double initial_condition(double x) {
    return std::sin(M_PI * x);
}

// ==========================================================
// ================= GAUSS ELIMINATION ======================
// ==========================================================

void gauss_elimination(std::vector<std::vector<double>>& A,
                       std::vector<double>& b,
                       std::vector<double>& x)
{
    int n = b.size();

    // Forward elimination
    for (int k = 0; k < n - 1; ++k) {
        for (int i = k + 1; i < n; ++i) {
            double factor = A[i][k] / A[k][k];
            for (int j = k; j < n; ++j) {
                A[i][j] -= factor * A[k][j];
            }
            b[i] -= factor * b[k];
        }
    }

    // Back substitution
    for (int i = n - 1; i >= 0; --i) {
        x[i] = b[i];
        for (int j = i + 1; j < n; ++j) {
            x[i] -= A[i][j] * x[j];
        }
        x[i] /= A[i][i];
    }
}

// ==========================================================
// ====================== MAIN ==============================
// ==========================================================

int main() {

    Parameters params;

    int N = params.N;
    double L = params.L;
    double tau = params.tau;
    double T = params.T;

    double h = L / N;
    int size = N + 1;
    int time_steps = static_cast<int>(T / tau);

    std::vector<double> xgrid(size);
    std::vector<double> v(size);
    std::vector<double> v_new(size);

    // Create grid
    for (int i = 0; i < size; ++i) {
        xgrid[i] = i * h;
        v[i] = initial_condition(xgrid[i]);
    }

    // Time loop
    for (int n = 0; n < time_steps; ++n) {

        double t = n * tau;

        std::vector<std::vector<double>> A(size, std::vector<double>(size, 0.0));
        std::vector<double> rhs(size, 0.0);

        for (int i = 0; i < size; ++i) {

            double D_plus = 0.0;
            double D_minus = 0.0;

            if (i < N)
                D_plus = diffusion(xgrid[i] + h / 2.0);
            if (i > 0)
                D_minus = diffusion(xgrid[i] - h / 2.0);

            double alpha_plus = tau * D_plus / (h * h);
            double alpha_minus = tau * D_minus / (h * h);

            // Diagonal
            A[i][i] = 1.0 + alpha_plus + alpha_minus;

            // Left neighbor
            if (i > 0)
                A[i][i - 1] = -alpha_minus;

            // Right neighbor
            if (i < N)
                A[i][i + 1] = -alpha_plus;

            rhs[i] = v[i] + tau * source(xgrid[i], t);
        }

        // Solve system
        gauss_elimination(A, rhs, v_new);

        // Update
        v = v_new;
    }

    // Output result
    std::cout << std::fixed << std::setprecision(6);
    for (int i = 0; i < size; ++i) {
        std::cout << xgrid[i] << " " << v[i] << std::endl;
    }

    return 0;
}