/*
 * =============================================================================
 * KS Lyapunov Audit v2 -- Spectrally Truncated Tangent Propagation (ETDRK4)
 * =============================================================================
 * Author:  Andres Sebastian Pirolo (2026) | ORCID: 0009-0004-3899-1222
 * Concept DOI: https://doi.org/10.5281/zenodo.18884351
 *
 * Required Notice: Copyright (c) 2026 Andres Sebastian Pirolo
 *
 * Licensed under the PolyForm Noncommercial License 1.0.0
 * https://polyformproject.org/licenses/noncommercial/1.0.0
 *
 * Commercial licensing inquiries: lctrnc1@gmail.com / andrespirolo@gmail.com
 * See LICENSE_PolyForm_NC_1.0.0.txt for full license and prior art terms.
 *
 * Compilation (ARM64 / Android Cxxdroid / Termux / Linux):
 *   g++ -std=c++17 -O3 -march=native -ffast-math -fno-finite-math-only \
 *       ks_lyapunov_audit_v2.cpp -o ks_lyapunov_audit_v2 -lm
 * =============================================================================
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define USE_NEON 1
#else
#define USE_NEON 0
#endif

static constexpr double PI = 3.141592653589793238462643383279502884;

// Flush subnormal numbers to zero to prevent performance cliffs / NaN underflow
static inline double flush_subnormal(double x) {
    return (std::abs(x) < 1e-300) ? 0.0 : x;
}

// =============================================================================
// Minimal Radix-2 Cooley-Tukey Complex FFT (in-place, bit-reversal)
// =============================================================================
struct FFT {
    int N;
    std::vector<int> bitrev;
    std::vector<double> cos_fwd, sin_fwd;
    std::vector<double> cos_inv, sin_inv;

    explicit FFT(int n) : N(n), bitrev(n) {
        int bits = 0;
        while ((1 << bits) < N) ++bits;
        for (int i = 0; i < N; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) {
                if (i & (1 << b)) r |= (1 << (bits - 1 - b));
            }
            bitrev[i] = r;
        }
        cos_fwd.resize(N / 2);
        sin_fwd.resize(N / 2);
        cos_inv.resize(N / 2);
        sin_inv.resize(N / 2);
        for (int k = 0; k < N / 2; ++k) {
            double ang = -2.0 * PI * k / N;
            cos_fwd[k] = std::cos(ang);
            sin_fwd[k] = std::sin(ang);
            cos_inv[k] = cos_fwd[k];
            sin_inv[k] = -sin_fwd[k];
        }
    }

    void transform(double* __restrict__ re, double* __restrict__ im, bool inverse) const {
        for (int i = 0; i < N; ++i) {
            int j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        const double* ctab = inverse ? cos_inv.data() : cos_fwd.data();
        const double* stab = inverse ? sin_inv.data() : sin_fwd.data();

        for (int len = 2; len <= N; len <<= 1) {
            int half = len >> 1;
            int step = N / len;
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; ++j) {
                    int idx = j * step;
                    double wr = ctab[idx];
                    double wi = stab[idx];
                    int u = i + j;
                    int v = u + half;
                    double tr = wr * re[v] - wi * im[v];
                    double ti = wr * im[v] + wi * re[v];
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
            }
        }
        if (inverse) {
            const double invN = 1.0 / static_cast<double>(N);
            for (int i = 0; i < N; ++i) {
                re[i] *= invN;
                im[i] *= invN;
            }
        }
    }
};

// =============================================================================
// Spectral Inner Product & AXPY via Parseval's Theorem (ARM NEON SIMD)
// Real field u(x) has conjugate symmetry; we store modes k = 1 .. Ks.
// Parseval: (1/L) \int_0^L v(x) w(x) dx = (2 / N^2) \sum_{k=1}^{Ks} Re(v_k * conj(w_k))
// Constant factor (2 / N^2) cancels in orthonormalization; we use raw sum of
// Re(v_k)*Re(w_k) + Im(v_k)*Im(w_k) over k = 1 .. Ks.
// =============================================================================
static inline double spectral_dot(const double* __restrict__ vr,
                                  const double* __restrict__ vi,
                                  const double* __restrict__ wr,
                                  const double* __restrict__ wi,
                                  int Ks) {
    double sum = 0.0;
    int k = 1;
#if USE_NEON && defined(__aarch64__)
    float64x2_t acc = vdupq_n_f64(0.0);
    for (; k + 1 <= Ks; k += 2) {
        float64x2_t a_r = vld1q_f64(vr + k);
        float64x2_t a_i = vld1q_f64(vi + k);
        float64x2_t b_r = vld1q_f64(wr + k);
        float64x2_t b_i = vld1q_f64(wi + k);
        acc = vfmaq_f64(acc, a_r, b_r);
        acc = vfmaq_f64(acc, a_i, b_i);
    }
    sum = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
#endif
    for (; k <= Ks; ++k) {
        sum += vr[k] * wr[k] + vi[k] * wi[k];
    }
    return sum;
}

static inline void spectral_axpy(double* __restrict__ vr,
                                 double* __restrict__ vi,
                                 const double* __restrict__ wr,
                                 const double* __restrict__ wi,
                                 double alpha,
                                 int Ks) {
    int k = 1;
#if USE_NEON && defined(__aarch64__)
    float64x2_t va = vdupq_n_f64(alpha);
    for (; k + 1 <= Ks; k += 2) {
        float64x2_t a_r = vld1q_f64(vr + k);
        float64x2_t a_i = vld1q_f64(vi + k);
        float64x2_t b_r = vld1q_f64(wr + k);
        float64x2_t b_i = vld1q_f64(wi + k);
        a_r = vfmaq_f64(a_r, va, b_r);
        a_i = vfmaq_f64(a_i, va, b_i);
        vst1q_f64(vr + k, a_r);
        vst1q_f64(vi + k, a_i);
    }
#endif
    for (; k <= Ks; ++k) {
        vr[k] += alpha * wr[k];
        vi[k] += alpha * wi[k];
    }
}

static inline void spectral_scale(double* __restrict__ vr,
                                  double* __restrict__ vi,
                                  double scale,
                                  int Ks) {
    int k = 1;
#if USE_NEON && defined(__aarch64__)
    float64x2_t vs = vdupq_n_f64(scale);
    for (; k + 1 <= Ks; k += 2) {
        float64x2_t a_r = vld1q_f64(vr + k);
        float64x2_t a_i = vld1q_f64(vi + k);
        vst1q_f64(vr + k, vmulq_f64(a_r, vs));
        vst1q_f64(vi + k, vmulq_f64(a_i, vs));
    }
#endif
    for (; k <= Ks; ++k) {
        vr[k] *= scale;
        vi[k] *= scale;
    }
}

// =============================================================================
// ETDRK4 Coefficients (Kassam & Trefethen 2005 contour integral)
// Linear operator: L_k = k^2 - k^4, with k = 2*pi*m / L
// Note: f2 includes the exact factor of 2 in the ETDRK4 update:
//   u_{n+1} = E*u_n + f1*N(u_n) + 2*f2*(N(a)+N(b)) + f3*N(c)
// =============================================================================
struct ETDRK4Coeffs {
    int Kmax;
    std::vector<double> k_val;
    std::vector<double> E, E2, Q, f1, f2, f3;

    ETDRK4Coeffs(int N, double L, double dt, int kmax)
        : Kmax(kmax), k_val(kmax + 1, 0.0),
          E(kmax + 1, 1.0), E2(kmax + 1, 1.0), Q(kmax + 1, 0.0),
          f1(kmax + 1, 0.0), f2(kmax + 1, 0.0), f3(kmax + 1, 0.0) {
        const int M = 32; // Contour quadrature points on unit circle
        std::vector<std::complex<double>> r(M);
        for (int j = 0; j < M; ++j) {
            double theta = PI * (static_cast<double>(j) + 0.5) / static_cast<double>(M);
            r[j] = std::exp(std::complex<double>(0.0, theta));
        }

        for (int m = 1; m <= Kmax; ++m) {
            double km = 2.0 * PI * static_cast<double>(m) / L;
            k_val[m] = km;
            double Lm = km * km - km * km * km * km;
            double hL = dt * Lm;

            E[m]  = flush_subnormal(std::exp(hL));
            E2[m] = flush_subnormal(std::exp(0.5 * hL));

            std::complex<double> sumQ(0.0, 0.0);
            std::complex<double> sumF1(0.0, 0.0);
            std::complex<double> sumF2(0.0, 0.0);
            std::complex<double> sumF3(0.0, 0.0);

            for (int j = 0; j < M; ++j) {
                std::complex<double> z = hL + r[j];
                std::complex<double> ez = std::exp(z);
                std::complex<double> ez2 = std::exp(0.5 * z);
                std::complex<double> z2 = z * z;
                std::complex<double> z3 = z2 * z;

                sumQ  += (ez2 - 1.0) / z;
                sumF1 += (-4.0 - z + ez * (4.0 - 3.0 * z + z2)) / z3;
                sumF2 += (2.0 + z + ez * (-2.0 + z)) / z3;
                sumF3 += (-4.0 - 3.0 * z - z2 + ez * (4.0 - z)) / z3;
            }

            Q[m]  = dt * std::real(sumQ  / static_cast<double>(M));
            f1[m] = dt * std::real(sumF1 / static_cast<double>(M));
            f2[m] = dt * std::real(sumF2 / static_cast<double>(M));
            f3[m] = dt * std::real(sumF3 / static_cast<double>(M));
        }
    }
};

// =============================================================================
// Simulation Parameters & Result Struct
// =============================================================================
struct RunConfig {
    double L;
    int N;
    int Ks;
    std::string label; // "[N/3]", "[N/4]", "[N/6]"
    int nv;
    double dt = 0.05;
    double T_trans = 200.0;
    double T_warm  = 100.0;
    double T_total = 1000.0;
    int n_blocks   = 5;
    int mgs_steps  = 4; // Orthonormalize every 4 steps (tau = 0.20)
};

struct RunResult {
    double l1_mean, l1_err;
    int N_pos;
    double z0_a, z0_b;
    double D_KY, D_KY_over_L, D_KY_over_L_err;
    double elapsed_sec;
    std::vector<double> spectrum;
};

static double compute_kaplan_yorke(const std::vector<double>& lam) {
    double s = 0.0;
    int j = 0;
    const int n = static_cast<int>(lam.size());
    while (j < n && s + lam[j] > 0.0) {
        s += lam[j];
        ++j;
    }
    if (j == 0) return 0.0;
    if (j >= n) return static_cast<double>(n);
    return static_cast<double>(j) + s / std::abs(lam[j]);
}

// =============================================================================
// Nonlinear Operators in Fourier Space
// Base KS:    N(u)  = -0.5 * i * k * FFT(u^2)
// Tangent KS: DN(v) = -i * k * FFT(u * v)
// =============================================================================
static void unpack_symmetric(const std::vector<double>& ur,
                             const std::vector<double>& ui,
                             std::vector<double>& full_r,
                             std::vector<double>& full_i,
                             int N, int Kmax) {
    std::fill(full_r.begin(), full_r.end(), 0.0);
    std::fill(full_i.begin(), full_i.end(), 0.0);
    for (int k = 1; k <= Kmax; ++k) {
        full_r[k]     =  ur[k];
        full_i[k]     =  ui[k];
        full_r[N - k] =  ur[k];
        full_i[N - k] = -ui[k];
    }
}

static void nonlinear_base(const FFT& fft,
                           const std::vector<double>& ur,
                           const std::vector<double>& ui,
                           const std::vector<double>& k_val,
                           int N, int Kbase,
                           std::vector<double>& full_r,
                           std::vector<double>& full_i,
                           std::vector<double>& u_phys,
                           std::vector<double>& Nr,
                           std::vector<double>& Ni) {
    unpack_symmetric(ur, ui, full_r, full_i, N, Kbase);
    fft.transform(full_r.data(), full_i.data(), true);
    for (int i = 0; i < N; ++i) {
        double u = full_r[i];
        u_phys[i] = u;
        full_r[i] = u * u;
        full_i[i] = 0.0;
    }
    fft.transform(full_r.data(), full_i.data(), false);
    Nr[0] = 0.0;
    Ni[0] = 0.0;
    for (int k = 1; k <= Kbase; ++k) {
        // -0.5 * i * k * (re + i*im) = +0.5*k*im - i*0.5*k*re
        double c = 0.5 * k_val[k];
        Nr[k] =  c * full_i[k];
        Ni[k] = -c * full_r[k];
    }
}

static void nonlinear_tangent(const FFT& fft,
                              const std::vector<double>& u_phys,
                              const std::vector<double>& vr,
                              const std::vector<double>& vi,
                              const std::vector<double>& k_val,
                              int N, int Ks,
                              std::vector<double>& full_r,
                              std::vector<double>& full_i,
                              std::vector<double>& DNr,
                              std::vector<double>& DNi) {
    unpack_symmetric(vr, vi, full_r, full_i, N, Ks);
    fft.transform(full_r.data(), full_i.data(), true);
    for (int i = 0; i < N; ++i) {
        full_r[i] *= u_phys[i];
        full_i[i] = 0.0;
    }
    fft.transform(full_r.data(), full_i.data(), false);
    DNr[0] = 0.0;
    DNi[0] = 0.0;
    for (int k = 1; k <= Ks; ++k) {
        // -i * k * (re + i*im) = +k*im - i*k*re
        double c = k_val[k];
        DNr[k] =  c * full_i[k];
        DNi[k] = -c * full_r[k];
    }
}

// =============================================================================
// Spectral Modified Gram-Schmidt (Parseval + NEON SIMD)
// =============================================================================
static void spectral_mgs(std::vector<std::vector<double>>& Vr,
                         std::vector<std::vector<double>>& Vi,
                         int nv, int Ks,
                         std::vector<double>& log_norms) {
    for (int j = 0; j < nv; ++j) {
        for (int i = 0; i < j; ++i) {
            double proj = spectral_dot(Vr[j].data(), Vi[j].data(),
                                       Vr[i].data(), Vi[i].data(), Ks);
            spectral_axpy(Vr[j].data(), Vi[j].data(),
                          Vr[i].data(), Vi[i].data(), -proj, Ks);
        }
        double norm2 = spectral_dot(Vr[j].data(), Vi[j].data(),
                                    Vr[j].data(), Vi[j].data(), Ks);
        double norm = std::sqrt(std::max(norm2, 1e-300));
        log_norms[j] = std::log(norm);
        spectral_scale(Vr[j].data(), Vi[j].data(), 1.0 / norm, Ks);
    }
}

// =============================================================================
// Full Audit Run for a Single Configuration
// =============================================================================
static RunResult run_experiment(const RunConfig& cfg, bool save_csv = true) {
    auto t0 = std::chrono::steady_clock::now();

    const int N = cfg.N;
    const int Kbase = N / 3; // 2/3 dealiasing rule for base trajectory
    const int Ks = cfg.Ks;
    const int nv = cfg.nv;
    const double dt = cfg.dt;

    FFT fft(N);
    ETDRK4Coeffs etd(N, cfg.L, dt, std::max(Kbase, Ks));

    // Base state in Fourier space (modes 0..Kbase)
    std::vector<double> ur(Kbase + 1, 0.0), ui(Kbase + 1, 0.0);
    std::vector<double> ar(Kbase + 1, 0.0), ai(Kbase + 1, 0.0);
    std::vector<double> br(Kbase + 1, 0.0), bi(Kbase + 1, 0.0);
    std::vector<double> cr(Kbase + 1, 0.0), ci(Kbase + 1, 0.0);
    std::vector<double> N0r(Kbase + 1, 0.0), N0i(Kbase + 1, 0.0);
    std::vector<double> Nar(Kbase + 1, 0.0), Nai(Kbase + 1, 0.0);
    std::vector<double> Nbr(Kbase + 1, 0.0), Nbi(Kbase + 1, 0.0);
    std::vector<double> Ncr(Kbase + 1, 0.0), Nci(Kbase + 1, 0.0);

    std::vector<double> full_r(N, 0.0), full_i(N, 0.0);
    std::vector<double> u_phys0(N, 0.0), u_physA(N, 0.0), u_physB(N, 0.0), u_physC(N, 0.0);

    // Deterministic initial condition on base trajectory
    for (int i = 0; i < N; ++i) {
        double x = cfg.L * static_cast<double>(i) / static_cast<double>(N);
        full_r[i] = std::cos(2.0 * PI * x / cfg.L)
                  + 0.1 * std::sin(4.0 * PI * x / cfg.L)
                  + 0.05 * std::cos(6.0 * PI * x / cfg.L);
        full_i[i] = 0.0;
    }
    fft.transform(full_r.data(), full_i.data(), false);
    for (int k = 1; k <= Kbase; ++k) {
        ur[k] = full_r[k];
        ui[k] = full_i[k];
    }

    auto step_base = [&](bool store_stages) {
        nonlinear_base(fft, ur, ui, etd.k_val, N, Kbase, full_r, full_i, u_phys0, N0r, N0i);
        for (int k = 1; k <= Kbase; ++k) {
            ar[k] = etd.E2[k] * ur[k] + etd.Q[k] * N0r[k];
            ai[k] = etd.E2[k] * ui[k] + etd.Q[k] * N0i[k];
        }
        nonlinear_base(fft, ar, ai, etd.k_val, N, Kbase, full_r, full_i,
                       store_stages ? u_physA : u_phys0, Nar, Nai);
        for (int k = 1; k <= Kbase; ++k) {
            br[k] = etd.E2[k] * ur[k] + etd.Q[k] * Nar[k];
            bi[k] = etd.E2[k] * ui[k] + etd.Q[k] * Nai[k];
        }
        nonlinear_base(fft, br, bi, etd.k_val, N, Kbase, full_r, full_i,
                       store_stages ? u_physB : u_phys0, Nbr, Nbi);
        for (int k = 1; k <= Kbase; ++k) {
            cr[k] = etd.E2[k] * ar[k] + etd.Q[k] * (2.0 * Nbr[k] - N0r[k]);
            ci[k] = etd.E2[k] * ai[k] + etd.Q[k] * (2.0 * Nbi[k] - N0i[k]);
        }
        nonlinear_base(fft, cr, ci, etd.k_val, N, Kbase, full_r, full_i,
                       store_stages ? u_physC : u_phys0, Ncr, Nci);
        for (int k = 1; k <= Kbase; ++k) {
            ur[k] = flush_subnormal(etd.E[k] * ur[k]
                                    + etd.f1[k] * N0r[k]
                                    + 2.0 * etd.f2[k] * (Nar[k] + Nbr[k])
                                    + etd.f3[k] * Ncr[k]);
            ui[k] = flush_subnormal(etd.E[k] * ui[k]
                                    + etd.f1[k] * N0i[k]
                                    + 2.0 * etd.f2[k] * (Nai[k] + Nbi[k])
                                    + etd.f3[k] * Nci[k]);
        }
    };

    // 1) Base trajectory transient
    int steps_trans = static_cast<int>(std::round(cfg.T_trans / dt));
    for (int s = 0; s < steps_trans; ++s) {
        step_base(false);
    }

    // 2) Initialize nv orthonormal tangent vectors in truncated spectral space [1..Ks]
    std::vector<std::vector<double>> Vr(nv, std::vector<double>(Ks + 1, 0.0));
    std::vector<std::vector<double>> Vi(nv, std::vector<double>(Ks + 1, 0.0));
    std::mt19937_64 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (int j = 0; j < nv; ++j) {
        for (int k = 1; k <= Ks; ++k) {
            Vr[j][k] = dist(rng);
            Vi[j][k] = dist(rng);
        }
    }
    std::vector<double> log_norms(nv, 0.0);
    spectral_mgs(Vr, Vi, nv, Ks, log_norms);

    // Scratch buffers for tangent ETDRK4 stages
    std::vector<double> tar(Ks + 1), tai(Ks + 1);
    std::vector<double> tbr(Ks + 1), tbi(Ks + 1);
    std::vector<double> tcr(Ks + 1), tci(Ks + 1);
    std::vector<double> dN0r(Ks + 1), dN0i(Ks + 1);
    std::vector<double> dNar(Ks + 1), dNai(Ks + 1);
    std::vector<double> dNbr(Ks + 1), dNbi(Ks + 1);
    std::vector<double> dNcr(Ks + 1), dNci(Ks + 1);

    auto step_coupled = [&]() {
        step_base(true);
        for (int j = 0; j < nv; ++j) {
            auto& vr = Vr[j];
            auto& vi = Vi[j];
            nonlinear_tangent(fft, u_phys0, vr, vi, etd.k_val, N, Ks, full_r, full_i, dN0r, dN0i);
            for (int k = 1; k <= Ks; ++k) {
                tar[k] = etd.E2[k] * vr[k] + etd.Q[k] * dN0r[k];
                tai[k] = etd.E2[k] * vi[k] + etd.Q[k] * dN0i[k];
            }
            nonlinear_tangent(fft, u_physA, tar, tai, etd.k_val, N, Ks, full_r, full_i, dNar, dNai);
            for (int k = 1; k <= Ks; ++k) {
                tbr[k] = etd.E2[k] * vr[k] + etd.Q[k] * dNar[k];
                tbi[k] = etd.E2[k] * vi[k] + etd.Q[k] * dNai[k];
            }
            nonlinear_tangent(fft, u_physB, tbr, tbi, etd.k_val, N, Ks, full_r, full_i, dNbr, dNbi);
            for (int k = 1; k <= Ks; ++k) {
                tcr[k] = etd.E2[k] * tar[k] + etd.Q[k] * (2.0 * dNbr[k] - dN0r[k]);
                tci[k] = etd.E2[k] * tai[k] + etd.Q[k] * (2.0 * dNbi[k] - dN0i[k]);
            }
            nonlinear_tangent(fft, u_physC, tcr, tci, etd.k_val, N, Ks, full_r, full_i, dNcr, dNci);
            for (int k = 1; k <= Ks; ++k) {
                vr[k] = flush_subnormal(etd.E[k] * vr[k]
                                        + etd.f1[k] * dN0r[k]
                                        + 2.0 * etd.f2[k] * (dNar[k] + dNbr[k])
                                        + etd.f3[k] * dNcr[k]);
                vi[k] = flush_subnormal(etd.E[k] * vi[k]
                                        + etd.f1[k] * dN0i[k]
                                        + 2.0 * etd.f2[k] * (dNai[k] + dNbi[k])
                                        + etd.f3[k] * dNci[k]);
            }
        }
    };

    // 3) Tangent warm-up (aligns tangent basis with Oseledets subspaces)
    int steps_warm = static_cast<int>(std::round(cfg.T_warm / dt));
    for (int s = 1; s <= steps_warm; ++s) {
        step_coupled();
        if (s % cfg.mgs_steps == 0) {
            spectral_mgs(Vr, Vi, nv, Ks, log_norms);
        }
    }

    // 4) Production run split into n_blocks for block-averaged error bars
    int total_steps = static_cast<int>(std::round(cfg.T_total / dt));
    int block_steps = total_steps / cfg.n_blocks;
    double T_block = block_steps * dt;

    std::vector<double> cum_sum(nv, 0.0);
    std::vector<double> blk_sum(nv, 0.0);
    std::vector<double> blk_l1(cfg.n_blocks, 0.0);
    std::vector<double> blk_dky_L(cfg.n_blocks, 0.0);

    for (int b = 0; b < cfg.n_blocks; ++b) {
        std::fill(blk_sum.begin(), blk_sum.end(), 0.0);
        for (int s = 1; s <= block_steps; ++s) {
            step_coupled();
            if (s % cfg.mgs_steps == 0) {
                spectral_mgs(Vr, Vi, nv, Ks, log_norms);
                for (int j = 0; j < nv; ++j) {
                    blk_sum[j] += log_norms[j];
                    cum_sum[j] += log_norms[j];
                }
            }
        }
        double T_elapsed = static_cast<double>((b + 1) * block_steps) * dt;
        std::vector<double> lam_cum(nv), lam_blk(nv);
        for (int j = 0; j < nv; ++j) {
            lam_cum[j] = cum_sum[j] / T_elapsed;
            lam_blk[j] = blk_sum[j] / T_block;
        }
        blk_l1[b] = lam_blk[0];
        blk_dky_L[b] = compute_kaplan_yorke(lam_blk) / cfg.L;

        double dky_cum_L = compute_kaplan_yorke(lam_cum) / cfg.L;
        std::printf("  [bloque %d/%d] L=%3.0f %s | T=%4.0f | l1=%.4f | D_KY/L=%.4f\n",
                    b + 1, cfg.n_blocks, cfg.L, cfg.label.c_str(),
                    T_elapsed, lam_cum[0], dky_cum_L);
        std::fflush(stdout);
    }

    // Final statistics
    std::vector<double> lam(nv);
    for (int j = 0; j < nv; ++j) {
        lam[j] = cum_sum[j] / cfg.T_total;
    }

    auto stderr_mean = [](const std::vector<double>& v) {
        double m = 0.0;
        for (double x : v) m += x;
        m /= static_cast<double>(v.size());
        double var = 0.0;
        for (double x : v) var += (x - m) * (x - m);
        var /= static_cast<double>(v.size() * (v.size() - 1));
        return std::sqrt(var);
    };

    // Identify the two symmetry zero modes (closest to 0)
    int z_idx = 0;
    double best_abs = 1e9;
    for (int j = 0; j < nv - 1; ++j) {
        double score = std::abs(lam[j]) + std::abs(lam[j + 1]);
        if (score < best_abs) {
            best_abs = score;
            z_idx = j;
        }
    }
    int n_pos = z_idx; // Exponents strictly above the two zero modes

    double dky = compute_kaplan_yorke(lam);
    double dky_L = dky / cfg.L;
    double l1_err = stderr_mean(blk_l1);
    double dky_L_err = stderr_mean(blk_dky_L);

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::printf("=> FINAL L=%3.0f N=%4d %s (Ks=%3d, nv=%3d) | l1=%.4f+/-%.4f | N+=%2d | z0=(%+.4f,%+.4f) | D_KY=%.2f | D_KY/L=%.4f+/-%.4f | %.1fs\n\n",
                cfg.L, N, cfg.label.c_str(), Ks, nv,
                lam[0], l1_err, n_pos, lam[z_idx], lam[z_idx + 1],
                dky, dky_L, dky_L_err, elapsed);
    std::fflush(stdout);

    if (save_csv) {
        std::string tag = cfg.label.substr(1, cfg.label.size() - 2);
        std::replace(tag.begin(), tag.end(), '/', '_');
        std::string fname = "ks_spectrum_L" + std::to_string(static_cast<int>(cfg.L)) + "_" + tag + ".csv";
        std::ofstream ofs(fname);
        ofs << "index,j_over_L,lambda\n";
        ofs << std::fixed << std::setprecision(6);
        for (int j = 0; j < nv; ++j) {
            ofs << (j + 1) << "," << (static_cast<double>(j + 1) / cfg.L) << "," << lam[j] << "\n";
        }
    }

    return {lam[0], l1_err, n_pos, lam[z_idx], lam[z_idx + 1], dky, dky_L, dky_L_err, elapsed, lam};
}

int main() {
    std::printf("=== KS Lyapunov Audit v2 (NEON=%d) ===\n\n", USE_NEON);

    std::vector<RunConfig> suite = {
        { 50.0,  256,  85, "[N/3]",  35},
        { 50.0,  256,  64, "[N/4]",  35},
        { 50.0,  256,  42, "[N/6]",  35},
        {100.0,  512, 170, "[N/3]",  57},
        {100.0,  512, 128, "[N/4]",  57},
        {100.0,  512,  85, "[N/6]",  57},
        {150.0,  512, 128, "[N/4]",  80},
        {200.0, 1024, 256, "[N/4]", 102},
    };

    for (const auto& cfg : suite) {
        run_experiment(cfg, true);
    }

    return 0;
}
