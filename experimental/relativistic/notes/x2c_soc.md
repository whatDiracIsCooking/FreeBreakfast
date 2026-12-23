# x2c_soc — the one-electron spin-orbit operator under the X2C picture change, with SNSO (#5460)

`src/x2c_soc.rs` makes the three real antisymmetric AO matrices that
`soc` takes (`notes/soc.md`), in the heavy-element form: the spin-orbit
part of the small-component operator carried through the spin-free X2C
decoupling, and Boettger's screened-nuclear scaling of the result.

## What was built

- `x2c_soc(stamp, molecule, c, source, scaling) -> X2cSoc`: over the
  molecule's uncontracted primitives (`x2c::uncontraction`), bare point
  nuclei,

  ```
  h^k = Rᵀ Xᵀ (pV×p)_k X R / 2c²        k = x, y, z
  ```

  with `(pV×p)_k` from `pvp::pvxp` and `X`, `R` from `source`:
  `Source::Molecular` (`x2c::x2c_parts`, the molecule's decoupling) or
  `Source::Atomic(Decoupling::AtomicX | Decoupling::Dlu)`
  (`dlu::dlu_parts`, the atom-diagonal ones). `scaling` is
  `Scaling::Bare` or `Scaling::Snso` (below), applied element by element
  over the uncontracted set. `X2cSoc` keeps the uncontracted `h^k` and
  the `Uncontraction`; `X2cSoc::contracted()` is `Pᵀ h^k P`, what
  `soc::active` takes.
- `snso_factor(l_μ, Z_μ, l_ν, Z_ν) = 1 − √(Q(l_μ) Q(l_ν) / (Z_μ Z_ν))`,
  `Q(l) = l(l+1)(2l+1)/3` (0, 2, 10, 28, … for s, p, d, f), `Z` the bare
  charge of the nucleus the function sits on.

The public surface is these two functions, the two enums and the struct.

## The prefactor, and where it sits against Breit–Pauli

The modified Dirac problem's small-component block (`notes/x2c.md`) is
`W/4c²` with `W = (σ·p) V (σ·p) = p·Vp + i σ·(pV×p)`. The spin-free X2C
keeps `p·Vp`; the decoupled Hamiltonian's first-order term in the rest is

```
Rᵀ Xᵀ ( i σ·(pV×p) / 4c² ) X R  =  i Σ_k s_k · Rᵀ Xᵀ (pV×p)_k X R / 2c²      (σ = 2s)
```

The issue writes the operator as `(pV×p)_k / 4c²`: that is the
coefficient of `σ_k`. `soc`'s slot is `H^SO = i Σ_k h^k T^k` with the
spin `s = σ/2` (`notes/soc.md`), so the matrix handed to it carries
`1/2c² = α²/2`, and `X, R → 1` gives exactly `soc::breit_pauli`'s
`(α²/2) (pV×p)_k`, PySCF's `int1e_pnucxp` times `α²/2`, no further sign
(`notes/pvp.md`, "PySCF's convention"). `R` and `X` are real, so `R† = Rᵀ`.
This is the operator of PySCF's spin-free X2C helpers carried to first
order in spin-orbit; it is not PySCF's spinor `x2c1e`, whose `X` and `R`
are solved with the spin-orbit term in, and it neglects the change of `X`
and `R` themselves under spin-orbit (first order in the spin-orbit part
of `W`, as the issue sets).

## Which SNSO

Boettger's original screened-nuclear spin-orbit approximation (T. C.
Boettger, Phys. Rev. B 62, 7809 (2000)): the two-electron spin-orbit
terms modelled by scaling each one-electron spin-orbit matrix element
between functions of angular momenta `l_μ`, `l_ν` by
`1 − √(Q(l_μ) Q(l_ν) / (Z_μ Z_ν))` with `Q(l) = l(l+1)(2l+1)/3` for every
l, two-centre pairs by the geometric mean of the two charges. Here the
factor multiplies the picture-changed matrix over the uncontracted
primitives, after `Rᵀ Xᵀ … X R` and before the contraction `P`. It is not
the modified SNSO of Filatov, Zou and Cremer (J. Chem. Phys. 139, 014106
(2013)) nor a refitted parameterization (such as the Dirac–Coulomb–Breit
fitted `Q(l)` of Ehrman et al., J. Chem. Theory Comput. 2023), which
change `Q(l)`; those citations are from memory, not verified in this run
(the container has no access to the papers).

Two properties, both by the formula: an s function's factor is 1 with any
partner (`Q(0) = 0`), and hydrogen's p–p factor is `1 − 2/1 = −1`, a sign
flip (Boettger's Q is fit to heavy-atom screening; for `Z < Q(l)` it
overscreens). Hydrogen's p functions carry little spin-orbit weight, so
this changes nothing visible here, but it is what the formula says and
the code does it as written.

## The checks and the bars

`tests/x2c_soc.rs`, cc-pVDZ (`reference/x2c_soc.py` writes the
references):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| at `c × 100`, unscaled `h^k` (contracted) vs `soc::breit_pauli` at that c, of the largest element (water, H2S) | 1e-3 and the bound below | 9.3e-7 (H2S) |
| unscaled `h^k` (contracted) vs the same formula in numpy from PySCF's `X`, `R`, `int1e_pnucxp` and contraction, of the largest element (water, H2S, HBr) | 1e-8 | 6.9e-14 (H2S) |
| `snso_factor` for every `(l_μ, Z_μ, l_ν, Z_ν)` of HBr (both orders) vs values written out by hand in the test | 1e-15 | exact to 1e-15 |
| every scaled uncontracted element equals its factor times the unscaled one (HBr) | exact | exact |
| each scaled `h^k` antisymmetric, uncontracted and contracted, of its largest element (HBr) | 1e-13 | 4.1e-16 |
| one atom (Br): `AtomicX` and `Dlu` sources vs `Molecular`, SNSO, contracted, of the largest element | 1e-10 | 4.6e-14 |

**The limit's bound.** The leading correction to `X, R → 1` is `O(T/c²)`
relative, so the test holds the error to `max_μ T_μμ / c²` of the
uncontracted set at `c × 100` (and to 1e-3):

| Molecule | max T_μμ (Eh) | c² at c × 100 | bound | error |
|----------|---------------|---------------|-------|-------|
| water | 1.7580e4 (O's tightest s) | 1.8779e8 | 9.36e-5 | 1.26e-7 |
| H2S | 1.6620e5 (S's tightest s) | 1.8779e8 | 8.85e-4 | 9.30e-7 |

The errors sit three orders below the bound: the bound is set by the
tightest s primitive, which has no spin-orbit matrix element with an s
partner on its own centre, while the largest `h^k` elements are between
the much softer p functions. The bound is a ceiling, not an estimate;
both stay below the 1e-3 bar.

The numpy reference is a weak check by decision: the same formula twice.
It proves the plumbing (the AO order, `P`, the reuse of `x2c`'s `X` and
`R` against PySCF's `_x2c1e_xmatrix` and `_get_r`), not the physics; its
errors are at the `x2c` module's own (`notes/x2c.md`, ε · cond(S)).

## The numbers (not gated)

`physics_not_gated` prints these; `reference/data/x2c_soc/summary.json`
has the Br ones from numpy too (the contracted ones agree with the test
to all printed digits, SNSO included, a second evaluation of the factor).

**Thioformaldehyde SOC(S₀, T₁)**, CASCI(4,3) in RHF orbitals, contracted
cc-pVDZ: `reference/spin_states.py`'s committed states and orbitals
(read, not regenerated), through `soc::active`, `soc::matrix` and
`soc::norms`, with each operator:

| Operator | SOC(S₀, T₁) (cm⁻¹) |
|----------|--------------------|
| one-electron Breit–Pauli, bare charges | 180.42 |
| X2C picture-changed, unscaled | 178.69 |
| X2C + SNSO | 155.91 |
| AMFI | not available: #5459 had not merged when this was written (`src/amfi.rs` is still the placeholder on main) |

The Breit–Pauli number reproduces `notes/soc.md`'s 180.42. The picture
change lowers the coupling by 1% (sulfur is light enough that `X, R ≈ 1`
over the valence), and SNSO by 13% more, the size of the two-electron
screening one expects for a second-row atom's valence coupling. The
orbitals are nonrelativistic (the states are `spin_states`'), so the X2C
rows mix pictures slightly; at sulfur that is far below the screening.

**The Br atom's ²P splitting estimate.** The 4p level of a spherically
averaged atomic SCF (PySCF's `AtomSphAverageRHF`, 4p^5 as 5/3 per
orbital) over the spin-free X2C core Hamiltonian, one radial function
for px, py, pz. For a pure real p triplet `|h^k_ij| = ζ` in any
orientation, so `ζ = √(Σ_k ‖Cᵀ h^k C‖²_F / 6)`, and the one-configuration
splitting of ²P (p^5, inverted, the same magnitude as p^1) is
`E(²P½) − E(²P3/2) = 3ζ/2`:

| Operator | contracted cc-pVDZ | uncontracted cc-pVDZ (numpy) |
|----------|--------------------|------------------------------|
| one-electron Breit–Pauli, bare charges | 3344.7 | 3886.4 |
| X2C picture-changed, unscaled | 3166.8 | 3648.3 |
| X2C + SNSO | 2985.9 | 3439.8 |
| experiment | 3685 | 3685 |

(cm⁻¹.) The contracted set's numbers are 9–19% low, and most of that is
the basis: cc-pVDZ's 4p contraction is the nonrelativistic atom's, frozen
over the inner region where `(pV×p)` lives; uncontracting the same
primitives raises every row by 15%. In the uncontracted set the ordering
is the physical one: bare Breit–Pauli overshoots (its `1/r³` is too
strong at the nucleus and there is no two-electron screening), the
picture change takes 6% off, and SNSO's Br p–p factor, `1 − 2/35`,
another 6%, landing 7% below experiment. A one-configuration,
uncorrelated estimate in a double-zeta set built without relativity is
not a test of SNSO's accuracy; it shows the operator has the right size
and the right ordering for a heavy p shell. Whether Boettger's Br 4p
factor, `1 − 2/35 = 0.943`, screens too much or too little would need a
relativistic basis and the two-electron operator (`so2e`) in the same
orbitals, which is outside this issue.

## Runs

The cloud container, `OMP_NUM_THREADS=2`. `reference/x2c_soc.py` (from the
worktree root, `OMP_NUM_THREADS=2 uv run --group tools
experimental/relativistic/reference/x2c_soc.py`): water 0.43 s, H2S 0.31 s,
HBr 0.48 s on its first run (the ROHF variant of the Br step then, 1.57 s);
the final script on a rerun: water 0.05 s, H2S 0.02 s, HBr 0.03 s, Br
contracted 0.74 s, uncontracted 0.20 s, 1.8 s wall. Six consecutive
reruns of the final script rewrote every file byte for byte (an earlier
ROHF version did not: its open-shell orbitals moved at 1e-4 between runs,
which is why the step is the spherically averaged SCF with coefficients
rounded to 1e-8). `cargo test --locked --test x2c_soc`: 3.4 s for the five
tests (debug).
