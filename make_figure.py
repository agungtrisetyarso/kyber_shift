#!/usr/bin/env python3
"""
make_figure.py  --  regenerates defect_figure.pdf for
"Magnitude invariance of quantized lattice samples".

Panel (a): squared-magnitude defect Delta(kappa) for Kyber-2017
           (q=7681, eta=4, d=11, N=2^11), with the autocorrelation
           bracket  2||gamma_{!=0}||_2  <=  Delta  <=  min(2||gamma||_1, 1).
Panel (b): peak defect  max_kappa Delta  versus bandwidth B for a family
           of band-limited noise laws (normalized Fejer kernels); the
           defect is 0 only at the uniform member B=1.

Run:  python3 -I make_figure.py      (writes defect_figure.pdf)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import comb

def compress(x, q, N):
    return ((2 * N * x + q) // (2 * q)) % N

def centered_binomial(eta, q):
    nu = np.zeros(q)
    for v in range(-eta, eta + 1):
        nu[v % q] += comb(2 * eta, eta + v) / 2.0 ** (2 * eta)
    return nu

def defect_and_bracket(q, eta, d):
    """Exact-in-double Delta(kappa) and l2/l1 autocorrelation bounds."""
    N = 2 ** d
    mus = np.arange(q)
    binw = {v: comb(2 * eta, eta + v) / 2.0 ** (2 * eta) for v in range(-eta, eta + 1)}
    # bin index of (mu+v) for each mu, each v
    Delta = np.zeros(N)
    l2 = np.zeros(N); l1 = np.zeros(N)
    # precompute compressed values C[v][mu] = Compress(mu+v)
    C = {v: np.array([compress((mu + v) % q, q, N) for mu in mus]) for v in binw}
    for kappa in range(1, N):
        g = np.zeros(q, dtype=complex)
        for v, w in binw.items():
            g += w * np.exp(2j * np.pi * kappa * C[v] / N)
        a2 = np.abs(g) ** 2
        Delta[kappa] = a2.max() - a2.min()
        # |g(mu)|^2 = sum_t gamma_t omega^{t mu};  gamma_t = DFT of |g|^2 / q
        gamma = np.fft.fft(a2) / q            # gamma[t], t=0 is the mean
        off = gamma.copy(); off[0] = 0.0      # off-diagonal gamma_{t!=0}
        l2[kappa] = 2 * np.sqrt(np.sum(np.abs(off) ** 2))
        l1[kappa] = min(2 * np.sum(np.abs(off)), 1.0)
    return Delta, l2, l1

def fejer_noise(B, q):
    """Band-limited law: normalized Fejer kernel, spectrum supported on |k|<B.
       B=1 gives the uniform law (spectrum {0})."""
    x = np.arange(q)
    num = np.sin(np.pi * B * x / q)
    den = np.sin(np.pi * x / q)
    f = np.ones(q)
    nz = den != 0
    f[nz] = (num[nz] / den[nz]) ** 2 / B
    f[~nz] = B  # limit at x=0
    return f / f.sum()

def peak_defect_bandlimited(q, d, B):
    N = 2 ** d
    nu = fejer_noise(B, q)
    mus = np.arange(q)
    # Compress(mu + e): build via shifting
    Cbin = np.array([compress(x, q, N) for x in range(q)])
    best = 0.0
    for kappa in range(1, N):
        phase = np.exp(2j * np.pi * kappa * Cbin / N)          # per residue
        # g(mu) = sum_e nu(e) phase(mu+e) = circular correlation
        g = np.fft.ifft(np.fft.fft(phase) * np.conj(np.fft.fft(np.roll(nu[::-1], 1))))
        a2 = np.abs(g) ** 2
        best = max(best, a2.max() - a2.min())
    return best

if __name__ == "__main__":
    q, eta, d = 7681, 4, 11
    Delta, l2, l1 = defect_and_bracket(q, eta, d)
    N = 2 ** d
    k = np.arange(1, N)

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 3.6))

    axa.fill_between(k, l2[1:], l1[1:], color="0.85", label=r"bracket $[2\|\gamma\|_2,\ \min(2\|\gamma\|_1,1)]$")
    axa.plot(k, Delta[1:], lw=0.8, color="C0", label=r"$\Delta(\kappa)$")
    axa.axvline(N // 2, ls="--", lw=0.8, color="C3", label=r"Nyquist $\kappa=N/2$")
    axa.set_xlabel(r"output frequency $\kappa$")
    axa.set_ylabel(r"squared-magnitude defect $\Delta(\kappa)$")
    axa.set_title(r"(a) Kyber-2017: $q=7681,\ \eta=4,\ d=11$")
    axa.legend(fontsize=7, loc="upper center")
    axa.set_xlim(0, N)

    Bs = [1, 2, 3, 5, 8, 13, 21, 34, 55]
    peaks = [peak_defect_bandlimited(q, d, B) for B in Bs]
    peaks = [max(p, 1e-18) for p in peaks]
    axb.loglog(Bs, peaks, "o-", ms=4, color="C2")
    axb.set_xlabel(r"bandwidth parameter $B$")
    axb.set_ylabel(r"peak defect $\max_\kappa \Delta$")
    axb.set_title(r"(b) band-limited noise: $0$ only at uniform $B{=}1$")
    axb.grid(True, which="both", ls=":", lw=0.4)

    fig.tight_layout()
    fig.savefig("defect_figure.pdf")
    print("wrote defect_figure.pdf")
    print(f"Delta(N/2) = {Delta[N//2]:.6f}; max_kappa Delta = {Delta.max():.6f} at kappa={Delta.argmax()}")
    print(f"band-limited peaks: {[f'{p:.2e}' for p in peaks]}")
