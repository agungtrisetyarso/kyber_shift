#!/usr/bin/env python3
"""
channel_information.py
Exact information certificates (Table 3 of "Magnitude invariance of
quantized lattice samples", v4).

For U uniform on Z_q and e ~ centered binomial B_eta, per component:
  I(U; s~)   = log2 q - H(B_eta)        centre info of UNCOMPRESSED sample
  I(U; b~)                              centre info of compressed sample
  L          = I(U; s~) - I(U; b~) >= 0 strict compression loss
  V/(2 ln2)                            direct Nyquist lower bound on I(U;b~)
                                       (Theorem: I(U;b~) >= Var_mu(g)/(2 ln2))
V = Var_mu(g), g(mu) = E[(-1)^{b~} | U=mu] the Nyquist bin-parity correlation.

Channel probabilities are EXACT rationals; entropies/variances are
evaluated from them in double precision. Run: python3 -I channel_information.py
"""
from fractions import Fraction
from math import comb, log, log2

def compress(x, q, N):
    return ((2 * N * x + q) // (2 * q)) % N

def binom_noise(eta):
    t = 2 ** (2 * eta)
    return {v: Fraction(comb(2 * eta, eta + v), t) for v in range(-eta, eta + 1)}

def H_bits(dist):
    return -sum(float(p) * log2(float(p)) for p in dist.values() if p > 0)

def certificates(q, eta, d):
    nu = binom_noise(eta)
    I_s = log2(q) - H_bits(nu)
    if d is None:
        return I_s, I_s, 0.0, None
    N = 2 ** d
    cond = []
    g = []  # Nyquist correlation g(mu) = E[(-1)^Compress(mu+e)]
    for mu in range(q):
        row, s = {}, Fraction(0)
        for v, w in nu.items():
            y = compress((mu + v) % q, q, N)
            row[y] = row.get(y, Fraction(0)) + w
            s += w * (1 if y % 2 == 0 else -1)
        cond.append(row)
        g.append(float(s))
    marg = {}
    for row in cond:
        for y, p in row.items():
            marg[y] = marg.get(y, Fraction(0)) + p
    for y in marg:
        marg[y] /= q
    I_b = H_bits(marg) - sum((1.0 / q) * H_bits(row) for row in cond)
    mean = sum(g) / q
    V = sum((x - mean) ** 2 for x in g) / q
    return I_s, I_b, I_s - I_b, V / (2 * log(2))

COMPONENTS = [
    ("Kyber-2017 pk/u",               7681, 4, 11),
    ("Kyber-2017 ct v",               7681, 4, 3),
    ("ML-KEM-512 pk (uncompr.)",      3329, 3, None),  # eta_1 = 3
    ("ML-KEM-768/1024 pk (uncompr.)", 3329, 2, None),  # eta_1 = 2
    ("ML-KEM-512/768 ct u",           3329, 2, 10),
    ("ML-KEM-512/768 ct v",           3329, 2, 4),
    ("ML-KEM-1024 ct u",              3329, 2, 11),
    ("ML-KEM-1024 ct v",              3329, 2, 5),
]

if __name__ == "__main__":
    print(f"{"component":30s} {'(q,eta,d)':13s} "
          f"{'I(U;s~)':>8s} {'I(U;b~)':>8s} {'L':>7s} {'V/2ln2':>7s}")
    for name, q, eta, d in COMPONENTS:
        I_s, I_b, L, lb = certificates(q, eta, d)
        ds = "-" if d is None else str(d)
        lbs = "  ---" if lb is None else f"{lb:7.4f}"
        print(f"{name:30s} ({q},{eta},{ds})".ljust(40),
              f"{I_s:8.4f} {I_b:8.4f} {L:7.4f} {lbs}")
