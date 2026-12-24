# heavy — the X2C and the DLU on HBr and HI in x2c-SVPall (#5637)

No new module: milestone 103's `x2c`, `atomic`, `dlu`, `dlu_gradient` and
`x2c_gradient` run unchanged on HBr and HI in contracted x2c-SVPall (point
nuclei), with I, a 5th-row atom, the heaviest. None of them needed a fix
for this set: the tight I exponents (s to 2.0e6) and its d shells (the
set's highest l) went through every module as they were.

`reference/heavy.py` writes, per molecule, PySCF's molecular `sfx2c1e`
core Hamiltonian, its `atom1e` variant, `reference/dlu.py`'s own
atom-diagonal build (`dlu.dlu_hcore`, imported, not copied), the X2C RHF
density, PySCF's X2C core-Hamiltonian gradient with response at it, and a
`summary.json` of the RHF energies over `T + V` and over the three
relativistic core Hamiltonians. `tests/heavy.rs` holds the tree to it.

## The checks and the bars

All relative to the reference's (or the gradient's) largest element.

| Check | Bar | HBr | HI |
|-------|-----|-----|----|
| molecular X2C `h` vs `sfx2c1e` | 1e-8 | 3.5e-14 | 1.7e-12 |
| `AtomicX` vs `atom1e` | 1e-8 | 1.8e-14 | 4.3e-14 |
| `Dlu` vs `dlu.dlu_hcore` | 1e-8 | 1.5e-15 | 5.9e-14 |
| `dlu_gradient` vs the difference (step 1e-3 bohr, one Richardson level, seeded D, ChaCha8 seed 5637) | 1e-7 | 6.7e-11 | 1.8e-11 |
| `Σ_A g_A = 0` | 1e-10 | 2.4e-14 | 1.6e-13 |
| the atom I: `AtomicX` and `Dlu` `h` vs the molecular X2C, uncontracted / contracted | 1e-10 | | 4.7e-15 / 4.2e-14 |

`n` (contracted) / `N` (uncontracted) are 37 / 81 for HBr and 41 / 112
for HI; the molecular `h`'s largest elements are 850 and 1482 hartree.

**The X2C bar's scale.** `cond(S)` of the uncontracted set is 2.00e4 for
HBr (Br alone 1.99e4) and 5.17e5 for HI (**I alone 5.14e5**): `cond(S)`
times rounding is ~6e-11 for HI, under the 1e-8 bar by more than two
orders, and the 1.7e-12 seen is under that estimate. The I set costs
about a factor 50 in HI's error over HBr's, as its `cond(S)` is 26 times
larger; the bar was not approached.

## The approximations' sizes (not gated)

Contracted x2c-SVPall, energies from a PySCF RHF (`conv_tol` 1e-11) over
each core Hamiltonian, gradients the core Hamiltonian's part at the X2C
RHF density (`Σ D ⊙ ∂h`), against the tree's `x2c_gradient`:

| Molecule | relativistic RHF shift | max \|Δh\| `AtomicX` (relative) | `Dlu` (relative) | ΔE `AtomicX` | ΔE `Dlu` | max \|Δg\| `Dlu` (relative) |
|----------|------|------|------|------|------|------|
| HBr | −46.334818 | 3.02e-4 (3.6e-7) | 3.02e-4 (3.6e-7) | −6.6e-8 | +2.78e-5 | 1.41e-7 (1.4e-8) |
| HI | −387.509274 | 1.15e-3 (7.8e-7) | 1.16e-3 (7.8e-7) | −1.32e-6 | +2.73e-5 | 3.34e-6 (2.9e-7) |

(hartree, hartree/bohr; the shift is `E_RHF(X2C) − E_RHF(T + V)`.) HBr's
shift here is nearly twice cc-pVDZ's −24.656749 (`notes/x2c.md`): x2c-SVPall
carries the tight core functions cc-pVDZ lacks. `AtomicX` keeps the energy
to about a microhartree and `Dlu` to 28 microhartree on both, as in
cc-pVDZ (`notes/dlu.md`, HBr +3.07e-5): 7e-8 of HI's shift. The DLU
gradient's error grows from HBr to HI, 1.4e-7 to 3.3e-6 hartree/bohr, so
cc-pVDZ's trend (water 1.21e-5, H2S 3.73e-6, HBr 2.69e-7, shrinking as
the heavy atom dominates) does not continue to I; still under a ~1e-5
hartree/bohr gradient tolerance by a factor 3. `notes/heavy6.md` explains it.

The tree's `x2c_gradient` agrees with PySCF's committed gradient to
2.3e-9 (HBr) and 3.8e-10 (HI), the 1e-9 rounding of the committed values,
so the DLU's differences against PySCF's are the same to the digits shown.

**Timing**, release, one run, 2 rayon threads (`RAYON_NUM_THREADS=2`), at
the X2C density, like for like (`dlu_parts` + `dlu_gradient` against
`x2c_gradient`, which builds its own forward parts):

| Molecule | N | DLU | `x2c_gradient` |
|----------|---|-----|----------------|
| HBr | 81 | 7.4 + 8.4 = 15.8 ms | 28.2 ms |
| HI | 112 | 12.7 + 18.9 = 31.6 ms | 70.9 ms |

In debug the same were 0.41 s against 1.82 s (HBr) and 0.74 s against
4.40 s (HI). The gap grows with `N`, as in cc-pVDZ.

## Runs

The cloud container, 2 threads. `reference/heavy.py` (from the worktree
root, `OMP_NUM_THREADS=2 uv run --group tools
experimental/relativistic/reference/heavy.py`): 7.0 s wall the first run
(HBr 2.5 s, HI 2.6 s), 5.2 s the second, which rewrote every file byte for
byte. `cargo test --locked --test heavy` with `RAYON_NUM_THREADS=2`: the
five tests 26.2 s in debug, 0.71 s in release. **The HI gradient check**
(the analytic gradient and the 24 forward DLU evaluations of its
difference) took 6.3 s in debug and 0.25 s in release, against the
5-minute bar; HBr's 5.7 s and 0.15 s.

## Decisions

- **The references are this issue's own files** under `data/heavy/`, not
  rows added to `data/x2c/` or `data/dlu/`: those generators and their
  summaries are milestone 103's and stay byte for byte. `heavy.py` imports
  `dlu.dlu_hcore` and `dlu.rhf_energy` rather than copying them.
- **Contracted only**: the acceptance's bars are on the contracted `h`;
  the uncontracted `h_X2C` is the same equations one `Pᵀ · P` earlier and
  is not written (the atom I's uncontracted check against the molecular
  X2C is the tree's own).
- **The gradient check runs HBr too**, beside the acceptance's HI: it
  costs 0.15 s in release, and the density comparison needs both.
- **The relativistic shift** is against an RHF over the nonrelativistic
  `T + V` of the same contracted set.
