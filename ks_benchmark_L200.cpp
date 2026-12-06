/*
 * =============================================================================
 * KS Lyapunov C++17 SOTA Benchmark -- L=200 (N=1024, nv=102, T=200)
 * Standard Physical-Space MGS (2*nv FFTs) vs. v2 Spectral Parseval + NEON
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
 * =============================================================================
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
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

static inline double flush_subnormal(double x) {
    return (std::abs(x) < 1e-300) ? 0.0 : x;
}

struct FFT {
    int N;
    std::vector<int> bitrev;
    std::vector<double> cos_fwd, sin_fwd, cos_inv, sin_inv;

    explicit FFT(int n) : N(n), bitrev(n), cos_fwd(n/2), sin_fwd(n/2), cos_inv(n/2), sin_inv(n/2) {
        int bits = 0;
        while ((1 << bits) < N) ++bits;
        for (int i = 0; i < N; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b)
                if (i & (1 << b)) r |= (1 << (bits - 1 - b));
            bitrev[i] = r;
        }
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
            if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
        }
        const double* ctab = inverse ? cos_inv.data() : cos_fwd.data();
        const double* stab = inverse ? sin_inv.data() : sin_fwd.data();
        for (int len = 2; len <= N; len <<= 1) {
            int half = len >> 1;
            int step = N / len;
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; ++j) {
                    int idx = j * step;
                    double wr = ctab[idx], wi = stab[idx];
                    int u = i + j, v = u + half;
                    double tr = wr * re[v] - wi * im[v];
                    double ti = wr * im[v] + wi * re[v];
                    re[v] = re[u] - tr; im[v] = im[u] - ti;
                    re[u] += tr;        im[u] += ti;
                }
            }
        }
        if (inverse) {
            const double invN = 1.0 / static_cast<double>(N);
            for (int i = 0; i < N; ++i) { re[i] *= invN; im[i] *= invN; }
        }
    }
};

static inline double spectral_dot_neon(const double* __restrict__ vr, const double* __restrict__ vi,
                                       const double* __restrict__ wr, const double* __restrict__ wi,
                                       int Ks) {
    double sum = 0.0;
    int k = 1;
#if USE_NEON && defined(__aarch64__)
    float64x2_t acc = vdupq_n_f64(0.0);
    for (; k + 1 <= Ks; k += 2) {
        acc = vfmaq_f64(acc, vld1q_f64(vr + k), vld1q_f64(wr + k));
        acc = vfmaq_f64(acc, vld1q_f64(vi + k), vld1q_f64(wi + k));
    }
    sum = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
#endif
    for (; k <= Ks; ++k) sum += vr[k] * wr[k] + vi[k] * wi[k];
    return sum;
}

static inline void spectral_axpy_neon(double* __restrict__ vr, double* __restrict__ vi,
                                      const double* __restrict__ wr, const double* __restrict__ wi,
                                      double alpha, int Ks) {
    int k = 1;
#if USE_NEON && defined(__aarch64__)
    float64x2_t va = vdupq_n_f64(alpha);
    for (; k + 1 <= Ks; k += 2) {
        vst1q_f64(vr + k, vfmaq_f64(vld1q_f64(vr + k), va, vld1q_f64(wr + k)));
        vst1q_f64(vi + k, vfmaq_f64(vld1q_f64(vi + k), va, vld1q_f64(wi + k)));
    }
#endif
    for (; k <= Ks; ++k) { vr[k] += alpha * wr[k]; vi[k] += alpha * wi[k]; }
}

static inline void spectral_scale_neon(double* __restrict__ vr, double* __restrict__ vi,
                                       double scale, int Ks) {
    int k = 1;
#if USE_NEON && defined(__aarch64__)
    float64x2_t vs = vdupq_n_f64(scale);
    for (; k + 1 <= Ks; k += 2) {
        vst1q_f64(vr + k, vmulq_f64(vld1q_f64(vr + k), vs));
        vst1q_f64(vi + k, vmulq_f64(vld1q_f64(vi + k), vs));
    }
#endif
    for (; k <= Ks; ++k) { vr[k] *= scale; vi[k] *= scale; }
}

struct ETDRK4Coeffs {
    std::vector<double> k_val, E, E2, Q, f1, f2, f3;
    ETDRK4Coeffs(double L, double dt, int Kmax)
        : k_val(Kmax+1, 0.0), E(Kmax+1, 1.0), E2(Kmax+1, 1.0),
          Q(Kmax+1, 0.0), f1(Kmax+1, 0.0), f2(Kmax+1, 0.0), f3(Kmax+1, 0.0) {
        const int M = 32;
        std::vector<std::complex<double>> r(M);
        for (int j = 0; j < M; ++j)
            r[j] = std::exp(std::complex<double>(0.0, PI * (j + 0.5) / M));
        for (int m = 1; m <= Kmax; ++m) {
            double km = 2.0 * PI * m / L;
            k_val[m] = km;
            double hL = dt * (km * km - km * km * km * km);
            E[m]  = flush_subnormal(std::exp(hL));
            E2[m] = flush_subnormal(std::exp(0.5 * hL));
            std::complex<double> sQ(0), s1(0), s2(0), s3(0);
            for (int j = 0; j < M; ++j) {
                auto z = hL + r[j];
                auto ez = std::exp(z), ez2 = std::exp(0.5 * z);
                auto z2 = z * z, z3 = z2 * z;
                sQ += (ez2 - 1.0) / z;
                s1 += (-4.0 - z + ez * (4.0 - 3.0 * z + z2)) / z3;
                s2 += (2.0 + z + ez * (-2.0 + z)) / z3;
                s3 += (-4.0 - 3.0 * z - z2 + ez * (4.0 - z)) / z3;
            }
            Q[m]  = dt * std::real(sQ / double(M));
            f1[m] = dt * std::real(s1 / double(M));
            f2[m] = dt * std::real(s2 / double(M));
            f3[m] = dt * std::real(s3 / double(M));
        }
    }
};

static void unpack_symmetric(const std::vector<double>& ur, const std::vector<double>& ui,
                             std::vector<double>& fr, std::vector<double>& fi, int N, int Kmax) {
    std::fill(fr.begin(), fr.end(), 0.0);
    std::fill(fi.begin(), fi.end(), 0.0);
    for (int k = 1; k <= Kmax; ++k) {
        fr[k] = ur[k]; fi[k] = ui[k];
        fr[N - k] = ur[k]; fi[N - k] = -ui[k];
    }
}

static void nonlinear_base(const FFT& fft, const std::vector<double>& ur, const std::vector<double>& ui,
                           const std::vector<double>& k_val, int N, int Kbase,
                           std::vector<double>& fr, std::vector<double>& fi,
                           std::vector<double>& u_phys, std::vector<double>& Nr, std::vector<double>& Ni) {
    unpack_symmetric(ur, ui, fr, fi, N, Kbase);
    fft.transform(fr.data(), fi.data(), true);
    for (int i = 0; i < N; ++i) { u_phys[i] = fr[i]; fr[i] = fr[i] * fr[i]; fi[i] = 0.0; }
    fft.transform(fr.data(), fi.data(), false);
    for (int k = 1; k <= Kbase; ++k) {
        double c = 0.5 * k_val[k];
        Nr[k] = c * fi[k]; Ni[k] = -c * fr[k];
    }
}

static void nonlinear_tangent(const FFT& fft, const std::vector<double>& u_phys,
                              const std::vector<double>& vr, const std::vector<double>& vi,
                              const std::vector<double>& k_val, int N, int Ks,
                              std::vector<double>& fr, std::vector<double>& fi,
                              std::vector<double>& DNr, std::vector<double>& DNi) {
    unpack_symmetric(vr, vi, fr, fi, N, Ks);
    fft.transform(fr.data(), fi.data(), true);
    for (int i = 0; i < N; ++i) { fr[i] *= u_phys[i]; fi[i] = 0.0; }
    fft.transform(fr.data(), fi.data(), false);
    for (int k = 1; k <= Ks; ++k) {
        double c = k_val[k];
        DNr[k] = c * fi[k]; DNi[k] = -c * fr[k];
    }
}

static void mgs_physical_standard(const FFT& fft,
                                  std::vector<std::vector<double>>& Vr,
                                  std::vector<std::vector<double>>& Vi,
                                  std::vector<std::vector<double>>& Vphys,
                                  std::vector<double>& fr, std::vector<double>& fi,
                                  int N, int nv, int Ks,
                                  std::vector<double>& log_norms) {
    for (int j = 0; j < nv; ++j) {
        unpack_symmetric(Vr[j], Vi[j], fr, fi, N, Ks);
        fft.transform(fr.data(), fi.data(), true);
        std::copy(fr.begin(), fr.end(), Vphys[j].begin());
    }
    for (int j = 0; j < nv; ++j) {
        for (int i = 0; i < j; ++i) {
            double proj = 0.0;
            for (int x = 0; x < N; ++x) proj += Vphys[j][x] * Vphys[i][x];
            for (int x = 0; x < N; ++x) Vphys[j][x] -= proj * Vphys[i][x];
        }
        double norm2 = 0.0;
        for (int x = 0; x < N; ++x) norm2 += Vphys[j][x] * Vphys[j][x];
        double norm = std::sqrt(std::max(norm2, 1e-300));
        log_norms[j] = std::log(norm);
        double inv = 1.0 / norm;
        for (int x = 0; x < N; ++x) Vphys[j][x] *= inv;
    }
    for (int j = 0; j < nv; ++j) {
        std::copy(Vphys[j].begin(), Vphys[j].end(), fr.begin());
        std::fill(fi.begin(), fi.end(), 0.0);
        fft.transform(fr.data(), fi.data(), false);
        for (int k = 1; k <= Ks; ++k) {
            Vr[j][k] = fr[k];
            Vi[j][k] = fi[k];
        }
    }
}

static void mgs_spectral_neon(std::vector<std::vector<double>>& Vr,
                              std::vector<std::vector<double>>& Vi,
                              int nv, int Ks,
                              std::vector<double>& log_norms) {
    for (int j = 0; j < nv; ++j) {
        for (int i = 0; i < j; ++i) {
            double proj = spectral_dot_neon(Vr[j].data(), Vi[j].data(),
                                            Vr[i].data(), Vi[i].data(), Ks);
            spectral_axpy_neon(Vr[j].data(), Vi[j].data(),
                               Vr[i].data(), Vi[i].data(), -proj, Ks);
        }
        double norm2 = spectral_dot_neon(Vr[j].data(), Vi[j].data(),
                                         Vr[j].data(), Vi[j].data(), Ks);
        double norm = std::sqrt(std::max(norm2, 1e-300));
        log_norms[j] = std::log(norm);
        spectral_scale_neon(Vr[j].data(), Vi[j].data(), 1.0 / norm, Ks);
    }
}

static double compute_dky(const std::vector<double>& lam) {
    double s = 0.0;
    int j = 0, n = static_cast<int>(lam.size());
    while (j < n && s + lam[j] > 0.0) { s += lam[j]; ++j; }
    if (j == 0) return 0.0;
    if (j >= n) return double(n);
    return double(j) + s / std::abs(lam[j]);
}

struct BenchResult {
    std::string name;
    double total_sec;
    double mgs_sec;
    double l1;
    double dky_L;
    std::vector<double> spectrum;
};

static BenchResult run_bench(const std::string& name, bool use_spectral_mgs, int Ks,
                             double L = 200.0, int N = 1024, int nv = 102,
                             double T_trans = 200.0, double T_warm = 50.0, double T_total = 200.0) {
    std::printf(">>> Running %s ...\n", name.c_str());
    std::fflush(stdout);

    auto t_start = std::chrono::steady_clock::now();
    const double dt = 0.05;
    const int Kbase = N / 3;
    const int mgs_steps = 4;

    FFT fft(N);
    ETDRK4Coeffs etd(L, dt, std::max(Kbase, Ks));

    std::vector<double> ur(Kbase+1,0), ui(Kbase+1,0), ar(Kbase+1,0), ai(Kbase+1,0),
                        br(Kbase+1,0), bi(Kbase+1,0), cr(Kbase+1,0), ci(Kbase+1,0),
                        N0r(Kbase+1,0), N0i(Kbase+1,0), Nar(Kbase+1,0), Nai(Kbase+1,0),
                        Nbr(Kbase+1,0), Nbi(Kbase+1,0), Ncr(Kbase+1,0), Nci(Kbase+1,0);
    std::vector<double> fr(N,0), fi(N,0), u0(N,0), uA(N,0), uB(N,0), uC(N,0);

    for (int i = 0; i < N; ++i) {
        double x = L * i / N;
        fr[i] = std::cos(2*PI*x/L) + 0.1*std::sin(4*PI*x/L) + 0.05*std::cos(6*PI*x/L);
        fi[i] = 0.0;
    }
    fft.transform(fr.data(), fi.data(), false);
    for (int k = 1; k <= Kbase; ++k) { ur[k] = fr[k]; ui[k] = fi[k]; }

    auto step_base = [&](bool save) {
        nonlinear_base(fft, ur, ui, etd.k_val, N, Kbase, fr, fi, u0, N0r, N0i);
        for (int k = 1; k <= Kbase; ++k) { ar[k] = etd.E2[k]*ur[k] + etd.Q[k]*N0r[k]; ai[k] = etd.E2[k]*ui[k] + etd.Q[k]*N0i[k]; }
        nonlinear_base(fft, ar, ai, etd.k_val, N, Kbase, fr, fi, save ? uA : u0, Nar, Nai);
        for (int k = 1; k <= Kbase; ++k) { br[k] = etd.E2[k]*ur[k] + etd.Q[k]*Nar[k]; bi[k] = etd.E2[k]*ui[k] + etd.Q[k]*Nai[k]; }
        nonlinear_base(fft, br, bi, etd.k_val, N, Kbase, fr, fi, save ? uB : u0, Nbr, Nbi);
        for (int k = 1; k <= Kbase; ++k) { cr[k] = etd.E2[k]*ar[k] + etd.Q[k]*(2*Nbr[k]-N0r[k]); ci[k] = etd.E2[k]*ai[k] + etd.Q[k]*(2*Nbi[k]-N0i[k]); }
        nonlinear_base(fft, cr, ci, etd.k_val, N, Kbase, fr, fi, save ? uC : u0, Ncr, Nci);
        for (int k = 1; k <= Kbase; ++k) {
            ur[k] = flush_subnormal(etd.E[k]*ur[k] + etd.f1[k]*N0r[k] + 2*etd.f2[k]*(Nar[k]+Nbr[k]) + etd.f3[k]*Ncr[k]);
            ui[k] = flush_subnormal(etd.E[k]*ui[k] + etd.f1[k]*N0i[k] + 2*etd.f2[k]*(Nai[k]+Nbi[k]) + etd.f3[k]*Nci[k]);
        }
    };

    for (int s = 0; s < int(std::round(T_trans / dt)); ++s) step_base(false);

    std::vector<std::vector<double>> Vr(nv, std::vector<double>(Ks+1, 0.0)),
                                     Vi(nv, std::vector<double>(Ks+1, 0.0)),
                                     Vphys(nv, std::vector<double>(N, 0.0));
    std::mt19937_64 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (int j = 0; j < nv; ++j)
        for (int k = 1; k <= Ks; ++k) { Vr[j][k] = dist(rng); Vi[j][k] = dist(rng); }

    std::vector<double> log_norms(nv, 0.0);
    if (use_spectral_mgs) mgs_spectral_neon(Vr, Vi, nv, Ks, log_norms);
    else mgs_physical_standard(fft, Vr, Vi, Vphys, fr, fi, N, nv, Ks, log_norms);

    std::vector<double> tar(Ks+1), tai(Ks+1), tbr(Ks+1), tbi(Ks+1), tcr(Ks+1), tci(Ks+1);
    std::vector<double> dN0r(Ks+1), dN0i(Ks+1), dNar(Ks+1), dNai(Ks+1), dNbr(Ks+1), dNbi(Ks+1), dNcr(Ks+1), dNci(Ks+1);

    auto step_coupled = [&]() {
        step_base(true);
        for (int j = 0; j < nv; ++j) {
            auto& vr = Vr[j]; auto& vi = Vi[j];
            nonlinear_tangent(fft, u0, vr, vi, etd.k_val, N, Ks, fr, fi, dN0r, dN0i);
            for (int k = 1; k <= Ks; ++k) { tar[k] = etd.E2[k]*vr[k] + etd.Q[k]*dN0r[k]; tai[k] = etd.E2[k]*vi[k] + etd.Q[k]*dN0i[k]; }
            nonlinear_tangent(fft, uA, tar, tai, etd.k_val, N, Ks, fr, fi, dNar, dNai);
            for (int k = 1; k <= Ks; ++k) { tbr[k] = etd.E2[k]*vr[k] + etd.Q[k]*dNar[k]; tbi[k] = etd.E2[k]*vi[k] + etd.Q[k]*dNai[k]; }
            nonlinear_tangent(fft, uB, tbr, tbi, etd.k_val, N, Ks, fr, fi, dNbr, dNbi);
            for (int k = 1; k <= Ks; ++k) { tcr[k] = etd.E2[k]*tar[k] + etd.Q[k]*(2*dNbr[k]-dN0r[k]); tci[k] = etd.E2[k]*tai[k] + etd.Q[k]*(2*dNbi[k]-dN0i[k]); }
            nonlinear_tangent(fft, uC, tcr, tci, etd.k_val, N, Ks, fr, fi, dNcr, dNci);
            for (int k = 1; k <= Ks; ++k) {
                vr[k] = flush_subnormal(etd.E[k]*vr[k] + etd.f1[k]*dN0r[k] + 2*etd.f2[k]*(dNar[k]+dNbr[k]) + etd.f3[k]*dNcr[k]);
                vi[k] = flush_subnormal(etd.E[k]*vi[k] + etd.f1[k]*dN0i[k] + 2*etd.f2[k]*(dNai[k]+dNbi[k]) + etd.f3[k]*dNci[k]);
            }
        }
    };

    double mgs_sec = 0.0;
    auto do_mgs = [&]() {
        auto tm0 = std::chrono::steady_clock::now();
        if (use_spectral_mgs) mgs_spectral_neon(Vr, Vi, nv, Ks, log_norms);
        else mgs_physical_standard(fft, Vr, Vi, Vphys, fr, fi, N, nv, Ks, log_norms);
        auto tm1 = std::chrono::steady_clock::now();
        mgs_sec += std::chrono::duration<double>(tm1 - tm0).count();
    };

    for (int s = 1; s <= int(std::round(T_warm / dt)); ++s) {
        step_coupled();
        if (s % mgs_steps == 0) do_mgs();
    }
    std::printf("  [warm-up done] starting T=%.0f...\n", T_total);
    std::fflush(stdout);

    std::vector<double> cum_sum(nv, 0.0);
    int prod_steps = int(std::round(T_total / dt));
    int report_every = prod_steps / 5;
    for (int s = 1; s <= prod_steps; ++s) {
        step_coupled();
        if (s % mgs_steps == 0) {
            do_mgs();
            for (int j = 0; j < nv; ++j) cum_sum[j] += log_norms[j];
        }
        if (s % report_every == 0) {
            double pct = 100.0 * s / prod_steps;
            double dt_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::printf("  [%3.0f%%] elapsed=%.1fs (MGS=%.1fs)\n", pct, dt_now, mgs_sec);
            std::fflush(stdout);
        }
    }

    std::vector<double> lam(nv);
    for (int j = 0; j < nv; ++j) lam[j] = cum_sum[j] / T_total;

    auto t_end = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();
    double dky_L = compute_dky(lam) / L;

    std::printf("=> %-30s | Total: %6.2fs | MGS: %6.2fs | l1=%.4f | D_KY/L=%.4f\n\n",
                name.c_str(), total_sec, mgs_sec, lam[0], dky_L);
    std::fflush(stdout);

    return {name, total_sec, mgs_sec, lam[0], dky_L, lam};
}

int main() {
    std::printf("=== Fair C++17 SOTA Benchmark (L=200, N=1024, nv=102, T=200, NEON=%d) ===\n\n", USE_NEON);
    std::fflush(stdout);

    auto r_base  = run_bench("[1] Standard Phys-MGS (N/3)", false, 341);
    auto r_v2_n3 = run_bench("[2] v2 Parseval+NEON  (N/3)", true,  341);
    auto r_v2_n6 = run_bench("[3] v2 Parseval+NEON  (N/6)", true,  170);

    double max_diff_n3 = 0.0, max_diff_n6 = 0.0;
    for (size_t j = 0; j < r_base.spectrum.size(); ++j) {
        max_diff_n3 = std::max(max_diff_n3, std::abs(r_base.spectrum[j] - r_v2_n3.spectrum[j]));
        max_diff_n6 = std::max(max_diff_n6, std::abs(r_base.spectrum[j] - r_v2_n6.spectrum[j]));
    }

    std::printf("--- Summary Speedups vs. Standard Physical-Space Baseline (L=200) ---\n");
    std::printf("v2 (N/3) End-to-End Speedup : %.2fx  (MGS-only Speedup: %.2fx) | max|d_lam|=%.2e\n",
                r_base.total_sec / r_v2_n3.total_sec,
                r_base.mgs_sec / r_v2_n3.mgs_sec,
                max_diff_n3);
    std::printf("v2 (N/6) End-to-End Speedup : %.2fx  (MGS-only Speedup: %.2fx) | max|d_lam|=%.2e\n",
                r_base.total_sec / r_v2_n6.total_sec,
                r_base.mgs_sec / r_v2_n6.mgs_sec,
                max_diff_n6);
    return 0;
}
