# Supplementary materials

**Magnitude Invariance of Quantized Lattice Samples: Sharp Arithmetic
Characterizations and Information-Theoretic Bounds**
A. Trisetyarso. Archived at Zenodo, DOI 10.5281/zenodo.24851069 (CC BY 4.0).

All results are reproducible from the formulas in the paper. These scripts
regenerate every number, table, and figure by exact finite-group enumeration
and exact rational (and, at κ ∈ {N/2, N/4, 3N/4}, exact integer / Gaussian-
integer) arithmetic. Shannon entropies are evaluated from exact rational
channel laws in IEEE double precision.

## Requirements
- Python 3.8+ (standard library: `fractions`, `math`, `itertools`)
- `numpy`, `matplotlib` for `make_figure.py` only

Run each script with `python3 -I <script>.py` (isolated mode; no arguments).

## Scripts and the results they certify

| Script | Regenerates | Paper reference |
|---|---|---|
| `compute_spectra.py` | Exact `range_μ CP` and `Δ(N/2)`; the `Δ(N/4)=5/16 > 5/64` counterexample | Table 1; Remark (Nyquist maximization) |
| `channel_information.py` | `I(U;s~)`, `I(U;b~)`, loss `L`, Nyquist bound `V/(2 ln 2)` | Table 2; Theorems (MI chain, strict loss, spectral lower bound) |
| `verify_certificates.py` | Exhaustive check of the subgroup-invariance theorem on Z_3,Z_5,Z_7,Z_3×Z_3 and sampled on Z_9 and the non-abelian F_21; simultaneous sharpness D=2^{1-m}, Δ=2^{2-2m} on Z_{2^m+1} | Theorem (characterization); Proposition (sharp separation) |
| `make_figure.py` | `defect_figure.pdf` — Δ(κ) with the autocorrelation bracket, and the band-limited peak-defect curve | Figure 1 |

## Expected output (abridged)

`compute_spectra.py`:
```
Kyber-2017 pk/u      (7681,4,11)   range_mu CP = 819/4096    Delta(N/2) = 189/512
ML-KEM-1024 u: Delta(N/4) = 5/16 > Delta(N/2) = 5/64
```

`verify_certificates.py`:
```
[OK] Z_3, Z_5, Z_7, Z_3 x Z_3, Z_9, F_21 non-abelian  — characterization holds
[P5] m=1..6: D = 2^{1-m}, Delta = 2^{2-2m}  [OK]
```

## Scope
All quantities are for the single-coordinate scalar channel, not the full
module distribution. The information quantities are properties of the
compression channel; they are not a physical side-channel leakage
measurement, a distinguishing advantage, or a hardness statement.
