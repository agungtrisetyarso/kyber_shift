#!/usr/bin/env python3
"""
verify_certificates.py  --  independent verification of the paper's theorems.

 [T4] Subgroup-invariance characterization, exhaustively on Z_3,Z_5,Z_7 and
      Z_3 x Z_3, and sampled on Z_9 and the non-abelian group of order 21.
 [P5] Sharp dyadic separation: the uniform-on-nonzero construction on
      Z_{2^m+1} attains D = 2^{1-m} AND Delta = 2^{2-2m} simultaneously.
Run:  python3 -I verify_certificates.py
"""
from fractions import Fraction
from itertools import product
import random

def make_group_tables(els, op, inv):
    """Index elements 0..n-1; return op table, inv table, identity index."""
    idx = {e: i for i, e in enumerate(els)}
    n = len(els)
    opt = [[idx[op(els[i], els[j])] for j in range(n)] for i in range(n)]
    invt = [idx[inv(els[i])] for i in range(n)]
    ident = next(i for i in range(n) if all(opt[i][j] == j for j in range(n)))
    return opt, invt, ident, n

def subgroup(supp, opt, invt, ident):
    gens = {opt[invt[a]][b] for a in supp for b in supp}
    H = {ident}
    frontier = [ident]
    while frontier:
        h = frontier.pop()
        for g in gens:
            z = opt[h][g]
            if z not in H:
                H.add(z); frontier.append(z)
    return frozenset(H)

def windows(n, max_den_log=2):
    """Two-point dyadic weight lists [(i, wi), (j, wj)] summing to 2^m."""
    for m in range(1, max_den_log + 1):
        tot = 2 ** m
        for i in range(n):
            for j in range(n):
                if i != j:
                    for k in range(1, tot):
                        yield [(i, Fraction(k, tot)), (j, Fraction(tot - k, tot))]

def test(els, op, inv, name, exhaustive=True, sample=1200):
    opt, invt, ident, n = make_group_tables(els, op, inv)
    wins = list(windows(n))
    # cache H and its left-coset partition per support
    cache = {}
    for w in wins:
        supp = tuple(sorted(i for i, _ in w))
        if supp not in cache:
            H = subgroup([i for i, _ in w], opt, invt, ident)
            part = {}
            for x in range(n):
                key = frozenset(opt[x][h] for h in H)
                part[x] = key
            cache[supp] = part
    if exhaustive:
        sign_iter = product((1, -1), repeat=n)
    else:
        sign_iter = (tuple(random.choice((1, -1)) for _ in range(n)) for _ in range(sample))
    checked = 0
    for sv in sign_iter:
        for w in wins:
            supp = tuple(sorted(i for i, _ in w))
            part = cache[supp]
            seen = {}
            coset_const = True
            for x in range(n):
                k = part[x]
                if k in seen:
                    if seen[k] != sv[x]:
                        coset_const = False; break
                else:
                    seen[k] = sv[x]
            mags = {abs(sum(wt * sv[opt[x][a]] for a, wt in w)) for x in range(n)}
            if (len(mags) == 1) != coset_const:
                return f"[FAIL] {name}"
            checked += 1
    return f"[OK]   {name}: {checked} (sign,window) pairs verified"

# groups
def cyclic(nn): return list(range(nn)), (lambda a, b: (a + b) % nn), (lambda a: (-a) % nn)
def prod33():
    els = [(a, b) for a in range(3) for b in range(3)]
    return els, (lambda x, y: ((x[0]+y[0])%3, (x[1]+y[1])%3)), (lambda x: ((-x[0])%3, (-x[1])%3))
def frob21():
    els = [(a, b) for a in range(7) for b in range(3)]
    def op(x, y): return ((x[0] + pow(2, x[1], 7) * y[0]) % 7, (x[1] + y[1]) % 3)
    tbl = {}
    for x in els:
        for y in els:
            if op(x, y) == (0, 0): tbl[x] = y
    return els, op, (lambda x: tbl[x])

def sharpness():
    out = []
    for m in range(1, 7):
        q = 2 ** m + 1
        w = {a: 1 for a in range(1, q)}
        minus = set(range(1, 2 ** (m - 1) + 1))
        chi = [-1 if x in minus else 1 for x in range(q)]
        g = [Fraction(sum(w[a] * chi[(x + a) % q] for a in w), 2 ** m) for x in range(q)]
        D = max(abs(v) for v in g) - min(abs(v) for v in g)
        Dl = max(v * v for v in g) - min(v * v for v in g)
        ok = (D == Fraction(2) ** (1 - m)) and (Dl == Fraction(2) ** (2 - 2 * m))
        out.append(f"  m={m}: q={q}, D={D}, Delta={Dl}  [{'OK' if ok else 'BAD'}]")
    return "\n".join(out)

if __name__ == "__main__":
    print("[T4] Subgroup-invariance characterization:")
    for nn in (3, 5, 7):
        e, o, i = cyclic(nn); print("  " + test(e, o, i, f"Z_{nn}", exhaustive=True))
    e, o, i = prod33(); print("  " + test(e, o, i, "Z_3 x Z_3", exhaustive=True))
    e, o, i = cyclic(9); print("  " + test(e, o, i, "Z_9 (sampled)", exhaustive=False))
    e, o, i = frob21(); print("  " + test(e, o, i, "F_21 non-abelian (sampled)", exhaustive=False, sample=800))
    print("\n[P5] Simultaneous sharpness on Z_{2^m+1}:")
    print(sharpness())
