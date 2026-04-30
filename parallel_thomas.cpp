// Parallel Thomas
// This implementation uses the Thomas algorithm for solving the tridiagonal system at each time step.
// The Thomas algorithm is inherently sequential, so we parallelize only the time-stepping loop with OpenMP.
// This approach is straightforward but does not scale well with the number of threads due to the sequential nature of the Thomas algorithm.
// For better parallel performance, consider implementing the Parallel Cyclic Reduction (
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct Parameters {
	double L = 1.0;
	int N = 2000;
	double T = 0.1;
	double tau = 0.001;
};

double diffusion(double x) {
	return 1.0 + 0.5 * x;
}

double source(double x, double t) {
	return std::sin(M_PI * x) * std::exp(-t);
}

double initial_condition(double x) {
	return std::sin(M_PI * x);
}

void thomas_solver(const std::vector<double>& a,
				   std::vector<double>& b,
				   const std::vector<double>& c,
				   std::vector<double>& d,
				   std::vector<double>& x)
{
	const int n = static_cast<int>(b.size());

	for (int i = 1; i < n; ++i) {
		const double m = a[i] / b[i - 1];
		b[i] -= m * c[i - 1];
		d[i] -= m * d[i - 1];
	}

	x[n - 1] = d[n - 1] / b[n - 1];
	for (int i = n - 2; i >= 0; --i) {
		x[i] = (d[i] - c[i] * x[i + 1]) / b[i];
	}
}

int main(int argc, char* argv[]) {
	Parameters params;
	int requested_threads = 0;
	bool print_solution = true;

	if (argc >= 2) {
		params.N = std::stoi(argv[1]);
	}
	if (argc >= 3) {
		params.T = std::stod(argv[2]);
	}
	if (argc >= 4) {
		params.tau = std::stod(argv[3]);
	}
	if (argc >= 5) {
		requested_threads = std::stoi(argv[4]);
	}
	if (argc >= 6 && std::string(argv[5]) == "--no-output") {
		print_solution = false;
	}

#ifdef _OPENMP
	if (requested_threads > 0) {
		omp_set_num_threads(requested_threads);
	}
#endif

	const int N = params.N;
	const double L = params.L;
	const double tau = params.tau;
	const double T = params.T;

	const double h = L / N;
	const int size = N + 1;
	const int time_steps = static_cast<int>(T / tau);

	std::vector<double> xgrid(size);
	std::vector<double> v(size);
	std::vector<double> v_new(size);

#pragma omp parallel for schedule(static)
	for (int i = 0; i < size; ++i) {
		xgrid[i] = i * h;
		v[i] = initial_condition(xgrid[i]);
	}

	std::vector<double> a(size, 0.0);
	std::vector<double> b_base(size, 0.0);
	std::vector<double> b_work(size, 0.0);
	std::vector<double> c(size, 0.0);
	std::vector<double> rhs(size, 0.0);

#pragma omp parallel for schedule(static)
	for (int i = 0; i < size; ++i) {
		double D_plus = 0.0;
		double D_minus = 0.0;

		if (i < N) {
			D_plus = diffusion(xgrid[i] + h / 2.0);
		}
		if (i > 0) {
			D_minus = diffusion(xgrid[i] - h / 2.0);
		}

		const double alpha_plus = tau * D_plus / (h * h);
		const double alpha_minus = tau * D_minus / (h * h);

		b_base[i] = 1.0 + alpha_plus + alpha_minus;

		if (i > 0) {
			a[i] = -alpha_minus;
		}
		if (i < N) {
			c[i] = -alpha_plus;
		}
	}

	auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel
	{
		for (int n = 0; n < time_steps; ++n) {
			const double t = n * tau;

#pragma omp for schedule(static)
			for (int i = 0; i < size; ++i) {
				rhs[i] = v[i] + tau * source(xgrid[i], t);
				b_work[i] = b_base[i];
			}

#pragma omp single
			{
				thomas_solver(a, b_work, c, rhs, v_new);
				std::swap(v, v_new);
			}

#pragma omp barrier
		}
	}

	auto end = std::chrono::high_resolution_clock::now();
	const double elapsed = std::chrono::duration<double>(end - start).count();

	std::cerr << std::fixed << std::setprecision(6)
			  << "Elapsed seconds (parallel version): " << elapsed << "\n";

#ifdef _OPENMP
	std::cerr << "OpenMP max threads: " << omp_get_max_threads() << "\n";
#else
	std::cerr << "OpenMP not enabled at compile time.\n";
#endif

	if (print_solution) {
		std::cout << std::fixed << std::setprecision(6);
		for (int i = 0; i < size; ++i) {
			std::cout << xgrid[i] << " " << v[i] << "\n";
		}
	}

	return 0;
}
