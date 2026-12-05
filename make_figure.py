"""
Regenerate defect_figure.pdf / .png (Figure 1 of the manuscript).

Panel (a): exact squared-magnitude defect Delta(kappa) for Kyber
           (q=7681, eta=4, d=11, N=2048) over all output frequencies
           kappa, inside the two-sided bracket
           2||gamma_{!=0}||_2 <= Delta <= 2||gamma_{!=0}||_1 of
           Theorem thm:bounds.  Nyquist kappa=N/2 is marked (the
           maximiser).
Panel (b): worst-case defect for triangular band-limited noise of
           half-width B, shrinking to 0 at the degenerate single-
           frequency (uniform) limit B=1 (Remark rem:complementary(a)).

Conventions match compute_spectra.py exactly:
  g(mu) = q * ifft(c),   c_k = Khat_kappa(k) * cos^{2eta}(pi k/q),
  Delta = max_mu |g|^2 - min_mu |g|^2.

Run:  python3 make_figure.py      # writes defect_figure.{pdf,png}
Deps: numpy, matplotlib.
"""
import numpy as np
from math import pi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def compress(q, N):
    x = np.arange(q)
    return np.floor(N * x / q + 0.5).astype(np.int64) % N

def phi_vec(q, eta):
    k = np.arange(q)
    return np.cos(pi * k / q) ** (2 * eta)

def delta_bounds(q, eta, d, kappa):
    N = 1 << d
    phi = phi_vec(q, eta); C = compress(q, N)
    Kk = np.exp(2j * pi * kappa * C / N); Khat = np.fft.fft(Kk) / q
    c = Khat * phi
    g = q * np.fft.ifft(c); m2 = np.abs(g) ** 2
    Delta = m2.max() - m2.min()
    gamma = np.fft.fft(np.abs(np.fft.fft(c)) ** 2) / q
    g0 = gamma.copy(); g0[0] = 0
    l2 = 2 * np.sqrt((np.abs(g0) ** 2).sum())
    l1 = 2 * np.abs(g0).sum()
    return Delta, l2, l1

def bandlimited_defect(q, d, B):
    N = 1 << d
    B = max(1, int(B))
    k = np.arange(q); kk = np.minimum(k, q - k)
    phi_bl = np.maximum(0.0, 1 - kk / B)
    C = compress(q, N)
    worst = 0.0
    for kappa in range(1, N, max(1, N // 128)):
        Kk = np.exp(2j * pi * kappa * C / N)
        Khat = np.fft.fft(Kk) / q
        c = Khat * phi_bl
        Pt = q * np.fft.ifft(c)
        worst = max(worst, np.abs(Pt).max() ** 2 - np.abs(Pt).min() ** 2)
    return worst, B

def main():
    q, eta, d = 7681, 4, 11
    N = 1 << d
    kap = np.arange(N)
    D = np.empty(N); L = np.empty(N); U = np.empty(N)
    for i, k in enumerate(kap):
        D[i], L[i], U[i] = delta_bounds(q, eta, d, int(k))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.7))

    ax1.fill_between(kap, L, U, color="0.85", label=r"bracket $[2\|\gamma_{\neq0}\|_2,\,2\|\gamma_{\neq0}\|_1]$")
    ax1.plot(kap, D, color="C0", lw=0.8, label=r"$\Delta(\kappa)$ (exact)")
    ax1.axvline(N // 2, color="C3", ls="--", lw=1, label=r"Nyquist $\kappa=N/2$")
    ax1.set_xlabel(r"output frequency $\kappa$")
    ax1.set_ylabel(r"squared-magnitude defect $\Delta(\kappa)$")
    ax1.set_title(r"(a) Kyber $q=7681,\ \eta=4,\ d=11$")
    ax1.set_xlim(0, N); ax1.legend(fontsize=7, loc="upper center")

    Bvals = np.unique(np.round(np.geomspace(1, N // 2, 40)).astype(int))
    wd = np.array([bandlimited_defect(q, d, int(B))[0] for B in Bvals])
    wd_plot = np.maximum(wd, 1e-18)   # show the B=1 machine-zero point on a log axis
    ax2.plot(Bvals, wd_plot, "o-", color="C2", ms=3, lw=0.9)
    ax2.set_xlabel(r"noise half-bandwidth $B$")
    ax2.set_ylabel(r"worst-case defect $\max_\kappa\Delta$")
    ax2.set_title(r"(b) band-limited noise $\to$ uniform limit ($B=1$)")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.annotate(r"$B=1$: $\Delta\approx0$", xy=(1, wd_plot[0]),
                 xytext=(2, 1e-13), fontsize=7,
                 arrowprops=dict(arrowstyle="->", lw=0.6))

    fig.tight_layout()
    fig.savefig("defect_figure.pdf")
    fig.savefig("defect_figure.png", dpi=140)
    print(f"wrote defect_figure.pdf / .png  (Delta max at kappa=N/2: {D[N//2]:.4f}; "
          f"global max {D.max():.4f} at kappa={int(kap[D.argmax()])})")

if __name__ == "__main__":
    main()
