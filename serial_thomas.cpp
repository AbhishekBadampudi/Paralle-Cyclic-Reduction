// Serial Thomas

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

double diffusion(double x) {
    return 1.0 + 0.5 * x;   // Change anytime
}

double source(double x, double t) {
    return std::sin(M_PI * x) * std::exp(-t);
}

double initial_condition(double x) {
    return std::sin(M_PI * x);
}

// ==========================================================
// =================== THOMAS SOLVER ========================
// ==========================================================

void thomas_solver(std::vector<double>& a,
                   std::vector<double>& b,
                   std::vector<double>& c,
                   std::vector<double>& d,
                   std::vector<double>& x)
{
    int n = b.size();

    // Forward elimination
    for (int i = 1; i < n; ++i) {
        double m = a[i] / b[i - 1];
        b[i] = b[i] - m * c[i - 1];
        d[i] = d[i] - m * d[i - 1];
    }

    // Back substitution
    x[n - 1] = d[n - 1] / b[n - 1];

    for (int i = n - 2; i >= 0; --i) {
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i];
    }
}

// ==========================================================
// ========================== MAIN ==========================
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

        std::vector<double> a(size, 0.0); // lower diagonal
        std::vector<double> b(size, 0.0); // main diagonal
        std::vector<double> c(size, 0.0); // upper diagonal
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

            b[i] = 1.0 + alpha_plus + alpha_minus;

            if (i > 0)
                a[i] = -alpha_minus;

            if (i < N)
                c[i] = -alpha_plus;

            rhs[i] = v[i] + tau * source(xgrid[i], t);
        }

        thomas_solver(a, b, c, rhs, v_new);

        v = v_new;
    }

    // Output
    std::cout << std::fixed << std::setprecision(6);
    for (int i = 0; i < size; ++i) {
        std::cout << xgrid[i] << " " << v[i] << std::endl;
    }

    return 0;
}
