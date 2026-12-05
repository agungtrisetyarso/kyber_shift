"""
Exact finite-group computation of compression-induced Fourier-magnitude
defect for translated centered-binomial distributions.

For modulus q (prime), binomial parameter eta, compression depth d (N=2^d):
  p_e(x)          centered-binomial pmf on Z_q
  C(x)            = round(N x / q) mod N          (Kyber Compress_q(.,d))
  K_kappa(x)      = exp(2 pi i kappa C(x) / N)
  Khat_kappa(k)   = (1/q) sum_x K_kappa(x) omega_q^{-k x}        (numpy fft)
  phi(k)          = cos^{2 eta}(pi k / q)          (exact char value, Lemma 1)
  c_k             = Khat_kappa(k) * phi(k)
  Ptilde_mu(kappa)= sum_k c_k omega_q^{k mu}  = q * ifft(c)      (all mu at once)

Magnitude defect at output frequency kappa:
  D(kappa) = max_mu |Ptilde_mu(kappa)| - min_mu |Ptilde_mu(kappa)|   (EXACT, over all mu in Z_q)

Two-sided bounds (Thm 5), with k* = argmax|c_k|, k2 = 2nd largest:
  U(kappa) = 2 * sum_{k != k*} |c_k|
  L(kappa) = max(0, 2*( |c_{k2}| - sum_{k not in {k*,k2}} |c_k| ))
Invariance (D=0) iff at most one c_k != 0 (Thm 4).
"""
import numpy as np
from math import comb, cos, pi

def binom_pmf(q, eta):
    p = np.zeros(q)
    for v in range(-eta, eta + 1):
        p[v % q] += comb(2 * eta, v + eta) / 2 ** (2 * eta)
    return p

def compress(q, N):
    x = np.arange(q)
    return np.floor(N * x / q + 0.5).astype(np.int64) % N   # round-half-up

def phi_vec(q, eta):
    k = np.arange(q)
    return np.cos(pi * k / q) ** (2 * eta)

def analyse(q, eta, d, kappa_list):
    N = 1 << d
    phi = phi_vec(q, eta)
    C = compress(q, N)
    out = []
    for kappa in kappa_list:
        Kk = np.exp(2j * pi * kappa * C / N)
        Khat = np.fft.fft(Kk) / q                 # Khat[k]
        c = Khat * phi                            # c_k
        Pt = q * np.fft.ifft(c)                    # Ptilde_mu(kappa), all mu
        mag = np.abs(Pt)
        D = mag.max() - mag.min()
        S1 = np.abs(c).sum()
        # Popoviciu lower bound: D >= sqrt(Var_mu |g|^2) / S1
        # Var_mu|g|^2 = sum_{t != 0} |gamma_t|^2, gamma_t = sum_k c_k conj(c_{k-t})
        g2 = mag ** 2
        gamma = np.fft.fft(g2) / q                 # Fourier coeffs of |g|^2 over mu
        var = (np.abs(gamma[1:]) ** 2).sum()       # drop DC (t=0)
        Lpop = (var ** 0.5) / S1 if S1 > 0 else 0.0
        U = 2 * (S1 - np.abs(c).max())             # 2 * sum over k != k*
        nonzero = int((np.abs(c) > 1e-12).sum())
        out.append((kappa, D, Lpop, U, mag.max(), nonzero))
    return out

def supernyquist_mass(q, eta, d):
    N = 1 << d
    phi = phi_vec(q, eta)
    k = np.arange(q)
    kk = np.minimum(k, q - k)                      # |k| as signed distance
    tot = phi.sum()
    sup = phi[kk > N // 2].sum()
    return sup / tot, phi[N // 2]                  # fraction, amplitude at Nyquist

def summary(name, q, eta, d):
    N = 1 << d
    frac, nyqamp = supernyquist_mass(q, eta, d)
    # scan a representative set of kappa (all, if N small; else a grid + full for peak)
    if N <= 64:
        ks = list(range(1, N))
    else:
        ks = list(range(1, N, max(1, N // 256)))
    res = analyse(q, eta, d, ks)
    Dmax = max(r[1] for r in res)
    kstar = max(res, key=lambda r: r[1])
    print(f"\n=== {name}: q={q}, eta={eta}, d={d} (N={N}, Nyquist={N//2}) ===")
    print(f"  Nyquist binomial amplitude cos^(2eta)(pi*2^(d-1)/q) = {nyqamp:.4f}")
    print(f"  super-Nyquist spectral-mass fraction T_d(eta)       = {frac:.4f}")
    print(f"  max magnitude defect over kappa  D_max             = {Dmax:.3e}")
    print(f"    attained at kappa={kstar[0]}:  L={kstar[2]:.3e} <= D={kstar[1]:.3e} <= U={kstar[3]:.3e}"
          f"   (peak |Ptilde|={kstar[4]:.3e})")
    # verify bounds hold for every scanned kappa
    ok = all(r[2] - 1e-9 <= r[1] <= r[3] + 1e-9 for r in res)
    # relative defect vs the carrier magnitude (dimensionless leak)
    rel = max((r[1] / r[4]) for r in res if r[4] > 1e-12)
    print(f"  two-sided bounds hold for all scanned kappa: {ok}")
    print(f"  max relative defect D/|carrier|                    = {rel:.4f}")
    return res, kstar, frac

def bandlimited_defect(q, d, Bfrac):
    """Max magnitude defect for a noise whose char function is triangular,
    supported on |k| <= Bfrac * (N/2).  Bfrac=1 -> full Nyquist band."""
    N = 1 << d
    B = max(1, int(Bfrac * (N // 2)))
    k = np.arange(q); kk = np.minimum(k, q - k)
    phi_bl = np.maximum(0.0, 1 - kk / B)
    C = compress(q, N)
    worst = 0.0
    for kappa in range(1, N, max(1, N // 128)):
        Kk = np.exp(2j * pi * kappa * C / N)
        Khat = np.fft.fft(Kk) / q
        c = Khat * phi_bl
        Pt = q * np.fft.ifft(c)
        worst = max(worst, np.abs(Pt).max() - np.abs(Pt).min())
    return worst, B

def representative_kappas(q, eta, d, kappas):
    """Print exact defect and two-sided bounds at specific kappa."""
    res = analyse(q, eta, d, kappas)
    for kappa, D, L, U, peak, nz in res:
        print(f"    kappa={kappa:5d}:  L={L:.4e}  <=  D={D:.4e}  <=  U={U:.4e}"
              f"   | nonzero c_k = {nz}")
    return res

if __name__ == "__main__":
    print("Exact finite-group magnitude-defect computation")
    r_pk, ks_pk, _ = summary("Kyber-2017 public key / u  (d=11)", 7681, 4, 11)
    # representative kappa: small (single-alias regime, L>0) vs peak
    print("  representative kappa (Kyber d=11):")
    representative_kappas(7681, 4, 11, [64, 128, 256, 1025])
    summary("Kyber-2017 ciphertext v    (d= 3)", 7681, 4, 3)
    representative_kappas(7681, 4, 3, [1, 2, 3, 4])
    summary("ML-KEM-768 ciphertext u    (d=10)", 3329, 2, 10)
    summary("ML-KEM-768 ciphertext v    (d= 4)", 3329, 2, 4)
    print("\n=== ML-KEM-768 public key: UNCOMPRESSED ===")
    print("  Published in Z_q with no rounding -> Theorem 1 applies directly:")
    print("  magnitude |phi(k)| is secret-independent, exact defect D = 0.")

    print("\n=== Preservation via band-limited noise (sufficient-condition demo) ===")
    for bf in [1.0, 0.5, 0.25, 0.125, 0.0625]:
        w, B = bandlimited_defect(7681, 11, bf)
        print(f"  band |k|<= {B:5d} (= {bf:>5.3f}*Nyquist):  max defect = {w:.4e}")
    print(f"  (binomial eta=4 at same d=11 compression: {ks_pk[1]:.4e})")
    print("  -> narrowing the noise band drives the defect toward 0: compression")
    print("     preserves invariance in the limit of sub-Nyquist (band-limited) noise.")


# =====================================================================
# Corrected criterion (autocorrelation) + improved bounds + chirp test
# Added for the revised theorem set (Thm 4-7).  See supplement S1-S5.
# =====================================================================
def delta_bounds(q, eta, d, kappa):
    """Exact squared-magnitude defect Delta and the Thm-6 bracket
    2||gamma_{!=0}||_2 <= Delta <= 2||gamma_{!=0}||_1, plus |gamma_N|."""
    N = 1 << d
    phi = phi_vec(q, eta); C = compress(q, N)
    Kk = np.exp(2j * pi * kappa * C / N); Khat = np.fft.fft(Kk) / q
    c = Khat * phi
    g = q * np.fft.ifft(c); m2 = np.abs(g) ** 2
    Delta = m2.max() - m2.min()
    gamma = np.fft.fft(np.abs(np.fft.fft(c)) ** 2) / q   # gamma[t]=sum_k c_k conj(c_{k-t})
    g0 = gamma.copy(); g0[0] = 0
    l2 = 2 * np.sqrt((np.abs(g0) ** 2).sum())
    l1 = 2 * np.abs(g0).sum()
    gN = abs(gamma[N % q])
    return Delta, l2, l1, gN

def chirp_test(q, a=1):
    """Gauss-chirp c_k = omega^{a k^2}/sqrt q: full support, flat |g|."""
    k = np.arange(q)
    c = np.exp(2j * pi * a * k * k / q) / np.sqrt(q)
    g = q * np.fft.ifft(c); mag = np.abs(g)
    return int((np.abs(c) > 1e-12).sum()), mag.min(), mag.max()

if __name__ == "__main__" and False:
    pass  # (the summary demo above runs; the block below is the revised demo)

def revised_demo():
    nz, lo, hi = chirp_test(7681, 1)
    print(f"Gauss-chirp q=7681: nonzero c_k={nz}/7681, |g| in [{lo:.4f},{hi:.4f}]"
          f"  -> Delta={hi-lo:.2e}  (single-frequency NOT necessary)")
    print(f"{'kappa':>6} {'|gamma_N|':>11} {'2||g||_2':>11} {'Delta':>11} {'2||g||_1':>11}  bracket")
    for kap in [64, 256, 512, 768, 1025]:
        D, l2, l1, gN = delta_bounds(7681, 4, 11, kap)
        print(f"{kap:>6} {gN:>11.4e} {l2:>11.4e} {D:>11.4e} {l1:>11.4e}  "
              f"{l2-1e-9 <= D <= l1+1e-9}")

if __name__ == "__main__":
    revised_demo()


# =====================================================================
# Rigorous strict-breakdown certificates (exact rational arithmetic).
# Collision probability CP(mu)=sum_y p_tilde_mu(y)^2 ; Parseval reduction
# (Prop) : invariance at all kappa => CP constant.  See Thm 5 / supplement.
# =====================================================================
from fractions import Fraction as _Fr
from math import comb as _comb, floor as _floor

def exact_CP(q, eta, d, mu):
    """Exact rational collision probability of the compressed law."""
    N = 1 << d
    den = 2 ** (2 * eta)
    pe = {v: _Fr(_comb(2 * eta, v + eta), den) for v in range(-eta, eta + 1)}
    from collections import defaultdict
    mass = defaultdict(_Fr)
    for v, pv in pe.items():
        x = (mu + v) % q
        y = _floor(N * x / q + 0.5) % N
        mass[y] += pv
    return sum(m * m for m in mass.values())

def breakdown_certificate(q, eta, d, mus=range(0, 40)):
    """Exhibit two mu with different exact CP (rigorous non-constancy)."""
    vals = {mu: exact_CP(q, eta, d, mu) for mu in mus}
    lo = min(vals, key=lambda m: vals[m]); hi = max(vals, key=lambda m: vals[m])
    return (lo, vals[lo]), (hi, vals[hi]), vals[hi] - vals[lo]

if __name__ == "__main__":
    print("\n# Rigorous breakdown certificates (exact rationals)")
    (lo, clo), (hi, chi), diff = breakdown_certificate(7681, 4, 11)
    print(f"Kyber pk d=11: CP({lo})={clo}, CP({hi})={chi}, diff={diff} (!=0) -> breakdown")
    # coarse d=3 point-mass
    c0 = exact_CP(7681, 4, 3, 0)
    print(f"Kyber v  d=3 : CP(0)={c0} (=1 iff point mass: {c0==1})")


# =====================================================================
# Universal Nyquist breakdown + CP range (exact).  See Thm 5 / Cor 1.
# =====================================================================
def nyquist_g(q, eta, d):
    """g(mu)=E[(-1)^Compress(mu+e)] = (p_e star chi)(mu); returns |g| defect."""
    N = 1 << d
    pe = binom_pmf(q, eta); C = compress(q, N); chi = (-1.0) ** C
    g = np.zeros(q)
    for a in range(-eta, eta + 1):
        g += pe[a % q] * np.roll(chi, -a)
    ag = np.abs(g)
    return ag.min(), ag.max(), ag.max() - ag.min()

def cp_range_exact(q, eta, d, full=True):
    """Exact rational range of CP over mu (full period if feasible)."""
    rng = range(q) if full else range(0, 40)
    lo = hi = exact_CP(q, eta, d, 0)
    for mu in rng:
        c = exact_CP(q, eta, d, mu)
        if c < lo: lo = c
        if c > hi: hi = c
    return lo, hi, hi - lo

if __name__ == "__main__":
    print("\n# Universal Nyquist breakdown (|g|-defect at kappa=N/2)")
    for q, eta, d in [(7681,4,11),(7681,4,3),(3329,2,10),(3329,2,4)]:
        lo, hi, dd = nyquist_g(q, eta, d)
        print(f"  ({q},{eta},{d}): |g| in [{lo:.4f},{hi:.4f}], Nyquist defect={dd:.4f}")
    print("\n# Exact CP ranges (Cor 1 lower bound on max_kappa Delta)")
    for q, eta, d in [(7681,4,11),(3329,2,10)]:
        lo, hi, r = cp_range_exact(q, eta, d, full=False)
        print(f"  ({q},{eta},{d}): range CP = {r} = {float(r):.4f}  (scan 0..39)")


# =====================================================================
# Corrected bounds check, parity invariant S, exact dyadic |g| (v8).
# =====================================================================
def check_bounds_correct(q, eta, d, kappas):
    """Verify 2||g||_2 <= Delta <= 2||g||_1 (no sqrt(N-1) factor)."""
    N = 1 << d; phi = phi_vec(q, eta); C = compress(q, N)
    ok = True
    for kap in kappas:
        c = (np.fft.fft(np.exp(2j*pi*kap*C/N))/q)*phi
        m2 = np.abs(q*np.fft.ifft(c))**2; D = m2.max()-m2.min()
        gm = np.fft.fft(np.abs(np.fft.fft(c))**2)/q; gm[0] = 0
        l1 = 2*np.abs(gm).sum(); l2 = 2*np.sqrt((np.abs(gm)**2).sum())
        if not (l2-1e-9 <= D <= l1+1e-9): ok = False
    return ok

def parity_S(q, eta, d):
    N = 1 << d; C = compress(q, N); chi = (-1)**C
    return int(chi.sum())

if __name__ == "__main__":
    print("\n# Corrected bounds 2||g||2 <= Delta <= 2||g||1 hold:",
          check_bounds_correct(7681, 4, 11, range(1, 1024, 16)))
    print("# Parity invariant S = sum chi(x) (should be odd, nonzero):")
    for q, eta, d in [(7681,4,11),(7681,4,3),(3329,2,10),(3329,2,4)]:
        S = parity_S(q, eta, d)
        print(f"   ({q},{eta},{d}): S={S}  odd={S%2!=0}")


# =====================================================================
# Exhaustive check of the universal dyadic magnitude-breakdown argument.
# For every odd prime q, even N=2^d<q, eta>=1: S odd, sum_mu G = 2^{2eta} S,
# |g| non-constant, chi non-constant.  (Thm: universal magnitude breakdown.)
# =====================================================================
def verify_dyadic(primes=(7,11,13,17,19,23,29,31,37,41,43,47)):
    from fractions import Fraction
    ok = True
    for q in primes:
        for d in range(1, 10):
            N = 1 << d
            if N >= q or N % 2: continue
            for eta in (1, 2, 3, 4):
                C = [(int((N*x)//q + ((N*x) % q)*2 >= q)) for x in range(q)]  # round(Nx/q)
                C = [((N*x + q//2)//q) % N for x in range(q)]
                chi = [1 if c % 2 == 0 else -1 for c in C]
                S = sum(chi)
                G = [sum(comb(2*eta, eta+a)*chi[(mu+a) % q]
                         for a in range(-eta, eta+1)) for mu in range(q)]
                mags = {abs(Fraction(g, 2**(2*eta))) for g in G}
                cond = (S % 2 != 0) and (sum(G) == 2**(2*eta)*S) \
                       and (len(mags) > 1) and (not all(c == chi[0] for c in chi))
                ok = ok and cond
    return ok

if __name__ == "__main__":
    print("\n# Exhaustive dyadic-argument check (small primes):", verify_dyadic())

# =====================================================================
# Cyclotomic support dichotomy (Theorem: thm:preservation) + the
# binomial-regime placement used in Remark rem:complementary.
#   (i)  2*diam(supp c) < q  =>  |g| const  iff  single atom
#   (ii) full-support Gauss chirp c_k = q^{-1/2} omega^{a k^2} is invariant
#   (iii) for Kyber/ML-KEM, supp(Khat_kappa)=Z_q (full), so D=q-1, 2D>=q.
# =====================================================================
def _g_of_c(q, c):
    # g(mu) = sum_k c_k omega_q^{k mu} over all mu, via +sign transform
    return q * np.fft.ifft(c)

def verify_cyclotomic_dichotomy(qs=(11, 13, 17, 19, 23), trials=200, seed=0):
    rng = np.random.default_rng(seed)
    ok = True
    for q in qs:
        Dmax = (q - 1) // 2          # ensures 2*Dmax < q (no-wraparound)
        # (i) iff in the thin regime: >=2 atoms within a width-(Dmax+1)
        #     window must give non-constant |g|; a single atom is constant.
        for _ in range(trials):
            D = int(rng.integers(1, Dmax + 1))        # support diameter D>=1
            c = np.zeros(q, dtype=complex)
            # place nonzero endpoints at 0 and D (diam exactly D), fill interior
            idx = [0, D] + list(rng.integers(1, D, size=max(0, D - 1))) if D >= 2 else [0, D]
            for j in set(idx):
                c[j] = rng.standard_normal() + 1j * rng.standard_normal()
            if np.count_nonzero(c) < 2:
                continue
            g = np.abs(_g_of_c(q, c))
            if g.max() - g.min() < 1e-9:              # must NOT be invariant
                ok = False
        # single atom -> invariant
        for k0 in range(q):
            c = np.zeros(q, dtype=complex); c[k0] = 1.3 - 0.4j
            g = np.abs(_g_of_c(q, c))
            if g.max() - g.min() > 1e-9:
                ok = False
        # (ii) full-support chirp -> |g| == const (=1)
        a = 1
        c = np.array([np.exp(2j*np.pi*a*(k*k)/q)/np.sqrt(q) for k in range(q)])
        g = np.abs(_g_of_c(q, c))
        chirp_flat = (g.max() - g.min()) < 1e-9
        ok = ok and chirp_flat
    return ok

def binomial_support_diameter(q, eta, d, kappa):
    # supp(c)=supp(Khat_kappa) since cos^{2eta}>0 everywhere (Lemma 1).
    N = 1 << d
    x = np.arange(q)
    C = (np.floor(N * x / q + 0.5).astype(np.int64)) % N
    K = np.exp(2j * np.pi * kappa * C / N)
    Khat = np.fft.fft(K) / q                 # over Z_q
    supp = np.where(np.abs(Khat) > 1e-9)[0]
    return supp.size, (supp.size == q)       # (|supp|, full?)

def sharp_minimal_diameter(q, alpha=1.0, R0=4.0):
    """Theorem thm:preservation(ii): non-monomial |g|=const at the minimal
    diameter D=(q+1)/2, via the EXACT aliasing identity D+(D-1)=q plus a
    Fejer-Riesz factorization.  Returns (exact_grid_flatness, D, diam, flat).
    The grid-flatness is exact (independent of factorization); the Fejer-
    Riesz step only realizes T as |P|^2."""
    D = (q + 1) // 2
    mu = np.arange(q); w = np.exp(2j * np.pi / q)
    # exact core: oscillatory part of T cancels at every root of unity
    osc = (2 * np.real(alpha * w ** (D * mu))
           - 2 * np.real(np.conj(alpha) * w ** ((D - 1) * mu)))
    grid_flat = np.abs(osc).max()
    # Fejer-Riesz: T(phi)=R0+2Re(a e^{iD phi})-2Re(conj a e^{i(D-1)phi})
    That = np.zeros(D + 1, dtype=complex)
    That[0] = R0; That[D] = alpha; That[D - 1] = -np.conj(alpha)
    full = np.concatenate([np.conj(That[1:][::-1]), That])
    r = np.roots(full); inside = r[np.abs(r) < 1 - 1e-9]
    P = np.poly(inside)
    s = np.sqrt(That[-1] / (P[0] * np.conj(P[-1])))
    c = (s * P[::-1])                               # c_0..c_D
    cfull = np.zeros(q, dtype=complex); cfull[:D + 1] = c
    g = q * np.fft.ifft(cfull); m2 = np.abs(g) ** 2
    nz = np.where(np.abs(c) > 1e-8)[0]
    diam = int(nz.max() - nz.min()) if nz.size else 0
    return grid_flat, D, diam, (m2.max() - m2.min())

if __name__ == "__main__":
    print("\n# Sharp support-diameter threshold (Thm thm:preservation)")
    ok = verify_cyclotomic_dichotomy()
    print(f"  (i) no-wraparound: 2D<q forces monomial (randomized check): {ok}")
    print("  (ii) minimal-diameter construction D=(q+1)/2 (aliasing + Fejer-Riesz):")
    for q in (5, 7, 11, 13, 17, 19, 23, 31):
        gf, D, diam, flat = sharp_minimal_diameter(q)
        print(f"    q={q:3d}: D=(q+1)/2={D:2d}, exact grid-flatness={gf:.1e}, "
              f"diam(supp c)={diam}, |g|^2 range={flat:.1e}, nonmonomial={diam>=1}")
    print("# Nyquist breakdown vs. maximization (Remark rem:nyqmax):")
    print("  Delta(kappa) = max_mu|g|^2 - min_mu|g|^2;  g(mu)=E_e[omega_N^{kappa b}]")
    def _delta_at(q, eta, d, kappa):
        N = 1 << d
        x = np.arange(q); C = np.floor(N*x/q + 0.5).astype(np.int64) % N
        p = np.array([__import__("math").comb(2*eta, eta+v)/4**eta
                      for v in range(-eta, eta+1)])
        W = np.exp(2j*np.pi*kappa*C/N); g = np.zeros(q, dtype=complex)
        for pv, v in zip(p, range(-eta, eta+1)):
            g += pv*np.roll(W, -v)
        m2 = np.abs(g)**2
        return m2.max() - m2.min()
    q, eta, d = 3329, 2, 11; N = 1 << d        # ML-KEM-1024 ciphertext u
    # EXACT at kappa=N/4: omega_N^{(N/4)y}=i^y, so 256|g|^2 is an integer.
    wc = [__import__("math").comb(2*eta, eta+v) for v in range(-eta, eta+1)]
    Cc = [int(np.floor(N*x/q + 0.5)) % N for x in range(q)]
    vals256 = []
    for mu in range(q):
        re = im = 0
        for e in range(-2, 3):
            y = Cc[(mu+e) % q]; p4 = y % 4; a = wc[e+2]
            if p4 == 0: re += a
            elif p4 == 1: im += a
            elif p4 == 2: re -= a
            else: im -= a
        vals256.append(re*re + im*im)          # = 256|g|^2, exact integer
    mx, mn = max(vals256), min(vals256)
    print(f"  ML-KEM-1024 u (q={q},eta={eta},d={d}) EXACT at kappa=N/4: "
          f"max|g|^2={_Fr(mx,256)}, min|g|^2={_Fr(mn,256)}, "
          f"Delta(N/4)={_Fr(mx-mn,256)} (=5/16: {_Fr(mx-mn,256)==_Fr(5,16)})")
    dh = _delta_at(q, eta, d, N//2)
    gmax = max((_delta_at(q, eta, d, k), k) for k in range(1, N))
    runner = max(_delta_at(q, eta, d, k) for k in range(1, N) if k not in (N//4, 3*N//4))
    print(f"    Delta(N/2)={_Fr(dh).limit_denominator(100000)} (=5/64); "
          f"global argmax kappa={gmax[1]}, NOT Nyquist: {gmax[1] != N//2}; "
          f"nearest competitor Delta={runner:.7f} < 5/16, gap={5/16-runner:.2e}")
    print("# Quantizer spectrum nowhere-vanishing (Lemma lem:nonvanish):")
    for (q, d) in [(7681, 11), (7681, 3), (3329, 10), (3329, 4), (257, 4), (97, 3)]:
        N = 1 << d
        mins = []
        for kappa in range(1, N):             # every nontrivial compression
            x = np.arange(q)
            C = np.floor(N * x / q + 0.5).astype(np.int64) % N
            H = np.fft.fft(np.exp(2j * np.pi * kappa * C / N)) / q
            mins.append(np.abs(H).min())
        print(f"    q={q:5d} d={d:2d}: min over kappa=1..N-1 of min_k|Khat| "
              f"= {min(mins):.2e} (>0 => nowhere vanishing: {min(mins) > 1e-12})")
    print("# Binomial placement (Remark rem:complementary): supp(Khat_kappa) at Nyquist")
    for (q, eta, d) in [(7681, 4, 11), (7681, 4, 3), (3329, 2, 10), (3329, 2, 4)]:
        n, full = binomial_support_diameter(q, eta, d, (1 << d) // 2)
        print(f"  (q={q},eta={eta},d={d}): |supp Khat|={n}/{q} full={full} "
              f"=> D=q-1, 2D>=q: {2*(q-1) >= q}")
