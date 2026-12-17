#!/usr/bin/env python3
"""
compute_spectra.py  --  exact spectral certificates (Table 1).

For each Kyber/ML-KEM scalar component computes, in EXACT arithmetic:
  * range_mu CP        collision-probability range (exact rational)
  * Delta(N/2)         Nyquist squared-magnitude defect (exact rational)
  * Delta(N/4)         for ML-KEM-1024 u (exact, via Gaussian integers)
Run:  python3 -I compute_spectra.py
"""
from fractions import Fraction
from math import comb

def compress(x, q, N):
    return ((2 * N * x + q) // (2 * q)) % N

def binom(eta):
    t = 2 ** (2 * eta)
    return {v: Fraction(comb(2 * eta, eta + v), t) for v in range(-eta, eta + 1)}

def cp_range(q, eta, d):
    N = 2 ** d
    nu = binom(eta)
    cps = []
    for mu in range(q):
        w = {}
        for v, p in nu.items():
            y = compress((mu + v) % q, q, N)
            w[y] = w.get(y, Fraction(0)) + p
        cps.append(sum(p * p for p in w.values()))
    return max(cps) - min(cps)

def delta_nyquist(q, eta, d):
    """Delta(N/2): g(mu)=E[(-1)^Compress(mu+e)] in 2^{-2eta} Z; exact rational."""
    N = 2 ** d
    nu = binom(eta)
    a2 = []
    for mu in range(q):
        g = Fraction(0)
        for v, p in nu.items():
            g += p * (1 if compress((mu + v) % q, q, N) % 2 == 0 else -1)
        a2.append(g * g)
    return max(a2) - min(a2)

def delta_quarter_gaussint(q, eta, d):
    """Delta(N/4) via Gaussian integers: omega_N^{(N/4)y} = i^y."""
    N = 2 ** d
    nu = binom(eta)
    scale = 2 ** (2 * eta)
    vals = []  # |16 g|^2 as integers (here scale=16 for eta=2)
    for mu in range(q):
        re = im = 0
        for v, p in nu.items():
            w = p.numerator * (scale // p.denominator)
            y = compress((mu + v) % q, q, N) % 4
            if y == 0:   re += w
            elif y == 1: im += w
            elif y == 2: re -= w
            else:        im -= w
        vals.append(re * re + im * im)      # = |scale*g|^2, integer
    return Fraction(max(vals) - min(vals), scale * scale)

COMPONENTS = [
    ("Kyber-2017 pk/u",       7681, 4, 11),
    ("Kyber-2017 ct v",       7681, 4, 3),
    ("ML-KEM-512/768 ct u",   3329, 2, 10),
    ("ML-KEM-512/768 ct v",   3329, 2, 4),
    ("ML-KEM-1024 ct u",      3329, 2, 11),
    ("ML-KEM-1024 ct v",      3329, 2, 5),
]

if __name__ == "__main__":
    print(f"{'component':22s} {'(q,eta,d)':13s} {'range_mu CP':>14s} {'Delta(N/2)':>12s}")
    for name, q, eta, d in COMPONENTS:
        print(f"{name:22s} ({q},{eta},{d})".ljust(36),
              f"{str(cp_range(q,eta,d)):>14s} {str(delta_nyquist(q,eta,d)):>12s}")
    print("\nML-KEM-1024 u counterexample to Nyquist maximization:")
    q, eta, d = 3329, 2, 11
    print(f"  Delta(N/4) = {delta_quarter_gaussint(q,eta,d)}  >  Delta(N/2) = {delta_nyquist(q,eta,d)}")
