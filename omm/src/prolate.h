// The prolate spheroidal wave function psi_0^c on [-1,1], and what ESP builds from it. Host C++, double precision.
//
// psi_0^c is the eigenfunction of smallest eigenvalue of  L = -d/dx (1-x^2) d/dx + c^2 x^2, which in the normalised
// Legendre basis Pb_n = sqrt(n+1/2) P_n is symmetric tridiagonal over even n alone:
//   L[n][n]   = n(n+1) + c^2 (2n^2+2n-1) / ((2n+3)(2n-1))
//   L[n][n+2] = c^2 (n+1)(n+2) / ((2n+3) sqrt((2n+1)(2n+5)))
// solved by inverse iteration (L is positive definite; the gap to the next even eigenvalue is ~3x, so it converges
// in a few dozen steps). The kernels never see the Legendre series: they evaluate psi as a polynomial in u = x^2
// (Horner), fitted here by Chebyshev interpolation in u - as omm/ref/prolate.py does in numpy.
#pragma once
#include <cmath>
#include <vector>
#include <stdexcept>

namespace omm {

struct Prolate {
    double c = 0;
    std::vector<double> b;      // psi = sum_k b[k] Pb_{2k}(x)
    double mass = 0;            // int_{-1}^{1} psi
    std::vector<double> a;      // psi(x) ~= sum_j a[j] x^(2j), |x| <= 1
    std::vector<double> gx, gw; // Gauss-Legendre nodes and weights on [-1,1], for chihat

    explicit Prolate(double c_, int terms = 48, int degree = 14) : c(c_) {
        if (!std::isfinite(c_)) throw std::invalid_argument("Prolate: c must be finite");
        if (terms <= 0) throw std::invalid_argument("Prolate: terms must be positive");
        if (degree < 0) throw std::invalid_argument("Prolate: degree must be non-negative");
        const int M = terms;
        if (c == 0.0) {
            // For c = 0, L[0][0] = 0 and the ground-state eigenfunction is the constant Legendre mode Pb_0.
            b.assign(M, 0.0);
            b[0] = 1.0;
        } else {
            std::vector<double> d(M), e(M, 0.0);   // diagonal, superdiagonal (n = 2k)
            for (int k = 0; k < M; k++) {
                double n = 2.0 * k;
                d[k] = n * (n + 1) + c * c * (2 * n * n + 2 * n - 1) / ((2 * n + 3) * (2 * n - 1));
                if (k + 1 < M) e[k] = c * c * (n + 1) * (n + 2) / ((2 * n + 3) * std::sqrt((2 * n + 1) * (2 * n + 5)));
            }
            b.assign(M, 1.0);
            for (int it = 0; it < 200; it++) {            // inverse iteration: solve L y = b (Thomas), normalise
                std::vector<double> cp(M), dp(M);
                cp[0] = e[0] / d[0]; dp[0] = b[0] / d[0];
                for (int k = 1; k < M; k++) {
                    double m = d[k] - e[k - 1] * cp[k - 1];
                    cp[k] = e[k] / m; dp[k] = (b[k] - e[k - 1] * dp[k - 1]) / m;
                }
                std::vector<double> y(M);
                y[M - 1] = dp[M - 1];
                for (int k = M - 2; k >= 0; k--) y[k] = dp[k] - cp[k] * y[k + 1];
                double nrm = 0; for (double v : y) nrm += v * v;
                nrm = std::sqrt(nrm);
                double change = 0;
                for (int k = 0; k < M; k++) { double v = y[k] / nrm; change += std::fabs(v - b[k]); b[k] = v; }
                if (change < 1e-15) break;
            }
        }
        if (eval_series(0.0) < 0) for (double& v : b) v = -v;
        mass = std::sqrt(2.0) * b[0];                 // only Pb_0 integrates to nonzero: sqrt(1/2) * 2
        // Chebyshev interpolation of psi(sqrt(u)) on u in [0,1] at degree+1 nodes, then to monomials in u
        const int D = degree, K = D + 1;
        std::vector<double> f(K), ch(K, 0.0);
        for (int j = 0; j < K; j++) {
            double t = std::cos(M_PI * (j + 0.5) / K);           // node in [-1,1]; u = (t+1)/2
            f[j] = eval_series(std::sqrt(0.5 * (t + 1)));
        }
        for (int m = 0; m < K; m++) {
            double s = 0;
            for (int j = 0; j < K; j++) s += f[j] * std::cos(M_PI * m * (j + 0.5) / K);
            ch[m] = s * (m == 0 ? 1.0 : 2.0) / K;
        }
        // sum_m ch[m] T_m(2u-1) -> monomials in u: build T_m(2u-1) coefficient vectors by the recurrence
        a.assign(K, 0.0);
        std::vector<double> T0(K, 0.0), T1(K, 0.0), T2(K);
        T0[0] = 1; T1[0] = -1; if (K > 1) T1[1] = 2;
        for (int j = 0; j < K; j++) a[j] += ch[0] * T0[j] + (K > 1 ? ch[1] * T1[j] : 0);
        for (int m = 2; m < K; m++) {
            // T_m = 2 (2u-1) T_{m-1} - T_{m-2}
            for (int j = 0; j < K; j++) T2[j] = -2 * T1[j] - T0[j] + (j ? 4 * T1[j - 1] : 0);
            for (int j = 0; j < K; j++) a[j] += ch[m] * T2[j];
            T0 = T1; T1 = T2;
        }
        // Gauss-Legendre, 160 points
        const int Q = 160; gx.resize(Q); gw.resize(Q);
        for (int i = 0; i < Q; i++) {
            double x = std::cos(M_PI * (i + 0.75) / (Q + 0.5)), dp = 0;
            for (int it = 0; it < 100; it++) {
                double p0 = 1, p1 = x;
                for (int n = 2; n <= Q; n++) { double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2; }
                dp = Q * (x * p1 - p0) / (x * x - 1);
                double dx = p1 / dp; x -= dx;
                if (std::fabs(dx) < 1e-16) break;
            }
            gx[i] = x; gw[i] = 2 / ((1 - x * x) * dp * dp);
        }
    }
    // psi from the Legendre series (the reference the fit is checked against)
    double eval_series(double x) const {
        double p0 = 1, p1 = x, s = b[0] * std::sqrt(0.5);
        for (int n = 2; n < 2 * (int)b.size(); n++) {
            double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2;
            if (n % 2 == 0) s += b[n / 2] * std::sqrt(n + 0.5) * p1;
        }
        return s;
    }
    double psi(double x) const {                    // the fit, as a kernel evaluates it; 0 outside [-1,1]
        double u = x * x; if (u >= 1) return 0;
        double s = 0; for (int j = (int)a.size() - 1; j >= 0; j--) s = s * u + a[j];
        return s;
    }
    double chi(double x) const { return psi(x) / mass; }
    // g(s) = int_{-s}^{s} chi = s * Pg(s^2), Pg's coefficients 2 a_j / ((2j+1) mass); 1 for s >= 1
    std::vector<double> pg() const { std::vector<double> p(a.size()); for (size_t j = 0; j < a.size(); j++) p[j] = 2 * a[j] / ((2 * j + 1) * mass); return p; }
    double g(double s) const {
        s = std::fabs(s); if (s >= 1) return 1;
        auto p = pg(); double u = s * s, v = 0; for (int j = (int)p.size() - 1; j >= 0; j--) v = v * u + p[j];
        return s * v;
    }
    double chihat(double k) const {                 // int chi(x) e^{-ikx} dx
        double s = 0; for (size_t i = 0; i < gx.size(); i++) s += gw[i] * psi(gx[i]) * std::cos(k * gx[i]);
        return s / mass;
    }
    double x2() const { double s = 0; for (size_t i = 0; i < gx.size(); i++) s += gw[i] * psi(gx[i]) * gx[i] * gx[i]; return s / mass; }
};

}  // namespace omm
