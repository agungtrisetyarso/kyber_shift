# Reproducibility package

Manuscript: *Fourier-magnitude variation under modular quantization of
centered-binomial distributions: theory and applications to Kyber.*

This package regenerates **every numerical claim** in the paper. All
statistics are computed by exact finite-group enumeration over `Z_q`
(no sampling, no Monte Carlo); collision-probability and defect
certificates use exact rational arithmetic (`fractions.Fraction`).

## Contents

| File                 | Purpose                                                        |
|----------------------|----------------------------------------------------------------|
| `compute_spectra.py` | All certificates and checks (single script, runs to stdout).   |
| `make_figure.py`     | Regenerates `defect_figure.pdf`/`.png` (Figure 1, both panels).|
| `defect_figure.pdf`  | Figure 1 output.                                               |

## Requirements

- Python ≥ 3.9
- `numpy` (transforms), `matplotlib` (figure only). Standard-library
  `fractions`, `math` for the exact-rational certificates.

```
pip install numpy matplotlib
python3 compute_spectra.py      # prints every certificate below
python3 make_figure.py          # writes defect_figure.pdf / .png
```

The run is deterministic: the one randomized check
(`verify_cyclotomic_dichotomy`) is seeded (`seed=0`) and asserts an
exact dichotomy, so its verdict is reproducible.

## Certificate → manuscript map

Each labelled block of stdout corresponds to a specific result:

| stdout block                                   | Manuscript item                                  |
|------------------------------------------------|--------------------------------------------------|
| per-κ defect table + `defect_figure.pdf`       | Fig. 1(a), Thm (two-sided bounds, `thm:bounds`)  |
| band-limited defect panel                      | Fig. 1(b), Rem `rem:complementary`(a)            |
| `Rigorous breakdown certificates`              | exact CP breakdown, Cor `cor:cplb`               |
| `Universal Nyquist breakdown (|g|-defect)`     | Thm `thm:breakdown`, Thm `thm:magbreak`          |
| `Exact CP ranges`                              | Cor `cor:cplb`, Prop `thm:cpnc`(ii), Table 1     |
| `Corrected bounds ... hold`                    | Thm `thm:bounds`                                 |
| `Parity invariant S` (odd, nonzero)            | parity invariant of Thm `thm:magbreak`           |
| `Exhaustive dyadic-argument check`             | Thm `thm:magbreak` (all odd primes q≤47, even N<q, η≤4) |
| `Nyquist breakdown vs. maximization`           | Rem `rem:nyqmax`: exact Gaussian-integer value max\|g\|²=29/64, min=9/64 ⇒ Δ(N/4)=5/16>5/64=Δ(N/2); global max by sweep (gap ≈3e-6) |
| `Sharp support-diameter threshold`             | Thm `thm:preservation`: (i) no-wraparound + (ii) minimal-diameter Fejér–Riesz construction |
| `Quantizer spectrum nowhere-vanishing`         | Lemma `lem:nonvanish` (⇒ Corollary 2): min_k\|Khat\|>0 for all κ≠0 |
| `Binomial placement ... supp(Khat_kappa)`      | Rem `rem:complementary`: D=q−1, 2D≥q             |

## Parameter sets

- Kyber (2017): `q=7681, n=256, η=4, (d_u,d_v,d_t)=(11,3,11), k=3`.
- ML-KEM-768 (FIPS 203): `q=3329, η∈{2,3}, (d_u,d_v)=(10,4)`, pk uncompressed.

Compression uses `Compress_q(x,d)=round(2^d·x/q) mod 2^d` (round-half-up),
matching the specifications.

## What the dyadic check proves (no numerical assumption)

`verify_dyadic` confirms, for every odd prime `q≤47`, every even
`N=2^d<q`, and every `η∈{1,2,3,4}`, the three algebraic facts the
universal magnitude-breakdown proof rests on:
`S=Σ_x(−1)^{Compress(x)}` is odd; `Σ_μ G(μ)=2^{2η}S` with `G∈Z`; and
`|g|` is non-constant. These are *verifications of a closed-form proof*
for small cases, not the basis of the theorem, which holds for all
parameters.

## Sharpness of the support-diameter threshold

`sharp_minimal_diameter(q)` exhibits a non-monomial sequence with
`|g|≡const` at the minimal diameter `D=(q+1)/2`. The proof's exact core
is the aliasing identity `D+(D−1)=q`, which cancels the oscillatory part
of the Fejér–Riesz symbol at every `q`-th root of unity — the reported
`grid-flatness` is machine-zero (≈1e-15) and is exact; the Fejér–Riesz
factorization only realizes the symbol as `|P|²` (its `|g|²`-range
carries ordinary root-finding error near the unit circle). The
no-wraparound half (`2D<q ⇒ monomial`) is confirmed by
`verify_cyclotomic_dichotomy`.
