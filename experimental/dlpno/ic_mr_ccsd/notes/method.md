# method — the dense method the milestone converges to

`reference/dense.py` and `reference/closed.py` (#6317). With every local cutoff
at zero the Rust pipeline must give these numbers, so this page says exactly
which method they are. "The prototype" is `../../../ic_mr_ccsd`, its note
`note/ic_mr_ccsd.md`.

## The equations

The prototype's recommended icMRCCSD (`note/verdict.md`), one singlet, c
relaxed, with one difference. With `R` the raw residual `⟨0|τ_ρ† H̄|0⟩`:

- **Terms with an active label**: through the second commutator, as the
  prototype's `contracted.Contracted` has them at order 2. So are the energy
  and H_eff, whole.
- **Terms with no active label** (they are only on `ia` and `Sijrs`): every
  commutator, that is closed-shell CCSD, `../../ccsd/notes/equations.md`. The
  energy's end at the second commutator by themselves, so it needs no change.
- **The metric**: of the doubles normal-ordered to the reference, a function
  kept over 2η, absolute, η = 1e-4.

The loop, its tolerances and its preconditioner are the prototype's
`solve.icmrccsd`: |R̃| below 1e-10, and the energy and H_eff's root within
1e-10 hartree of each other.

`Dense.residual` makes the first two as

    R[h] − C[h + f_active] + CCSD at F⁰,

C the order-2 terms with no active label, `f_active` the active electrons' field
at the CASSCF's own c, and `F⁰ = h + f_active + Σ_k [2 (pq|kk) − (pk|qk)]`.
`contracted.Residual` with no active orbital is C. The first two terms are
`plan.md`'s block `active` (`Dense.active_residual`). The third and higher
commutators have no h, so any symmetric field gives the same sum. This one is
kept when c relaxes, as in `plan.md`.

## The closed-shell part in the prototype's projections

`t_ijrs` is half of `t_ij^rs`, and with `R_i^a`, `R_ij^rs` of `equations.md`

    raw_ia = 2 R_i^a,    raw_ij^rs = 4 R_ij^rs − 2 R_ij^sr.

`closed.py` assumes no Fock block zero, neither the occupied–virtual one nor
the occupied–occupied and virtual–virtual off-diagonals.

## How the energy is split

    E = E_ref + E_closed + E_active,

`E_closed` the closed-shell correlation formula at F⁰ and the amplitudes of
the whole solve, `E_active` the rest, H_eff's lowering by the relaxation in
it. `closed_shell_ccsd` is another number: the CCSD of the core and virtual
orbitals solved alone at F⁰, with no active term in its equations.

## Results

Hartree. `python reference/dense.py --check`, against determinants, PySCF
and the plan:

| | Bar | Worst |
|---|---|---|
| `closed.py`'s residual and energy, (2, 0, 6), every Fock block, against `hbar` at the exact order | 1e-11 of the norm | 4.1e-13 |
| `h2o_sym`, `h2o_str`, c fixed, against determinants | 1e-9 | 1.4e-14 |
| the same, c relaxed, from another start | 1e-9 | 8.7e-12 |
| `h2o_cas00` against PySCF's DF-CCSD | 1e-9 | 1.9e-11 |
| `h2o_sym/random/`: the residual, class by class, against determinants | 1e-11 of the norm | 1.7e-14 |
| H_eff there | 1e-11 of the norm | 6.8e-16 |
| the active part there against the `active` block of `plan.json.gz` | 1e-11 of the norm | 9.7e-15 |

The determinants' run is `hbar` at order 2 plus, over the core and virtual
orbitals alone, `hbar` exact less `hbar` at order 2.

What the difference to the prototype is worth, relaxed, the same cut in all
three, the other two in determinants:

| | order 2 throughout | every order throughout |
|---|---|---|
| `h2o_sym`: dense less | −3.8e-7 | 7.47e-5 |
| `h2o_str`: dense less | −3.2e-7 | 2.04e-5 |

So the truncation left is that of the terms with an active label. Without
active orbitals the method is CCSD.

The energies, committed in full in `reference/data/<case>/dense.json`:

| Case | CCSD alone at F⁰ | c fixed, total | relaxed, total | `closed_shell` | `active` | Kept | \|⟨c\|c⁰⟩\| | Updates |
|---|---|---|---|---|---|---|---|---|
| `h2o_sym` | −0.028485358 | −76.119397638 | −76.120399604 | −0.027999753 | −0.054556988 | 1,246 | 0.999860 | 23, 44 |
| `h2o_str` | −0.025214553 | −75.893030473 | −75.894244941 | −0.023372050 | −0.047337322 | 1,306 | 0.998739 | 24, 36 |
| `h2o_cas00` | −0.134457464 | −76.118428732 | −76.118428732 | −0.134457464 | 0 | 560 | 1.000000 | 15, 0 |
| `ethylene_90` | −0.178229575 | −78.230894173 | −78.230894173 | −0.171861152 | −0.111077392 | 37,933 | 1.000000 | 19, 0 |
| `ethylene` | −0.127694925 | −78.212598208 | −78.213119172 | −0.121547407 | −0.058053061 | 7,947 | 0.999339 | 17, 20 |
| `ethylene_h2o_60` | −0.262152390 | −154.331027007 | −154.331547971 | −0.256004871 | −0.058053062 | 42,063 | 0.999339 | 18, 22 |
| `butene` | −0.325807265 | −156.452988946 | −156.453544455 | −0.319253640 | −0.064553928 | 112,053 | 0.999277 | 23, 24 |
| `hexene` | −0.530889108 | −234.693226601 | −234.693788793 | −0.524279604 | −0.064983532 | 537,819 | 0.999269 | 25, 25 |
| `butadiene` | −0.342395867 | −155.521743552 | −155.523151624 | −0.324644723 | −0.212374040 | 437,343 | 0.997935 | 24, 28 |

A relaxed solve starts from the one at the CASSCF's c, and its updates are the
ones it adds. At `ethylene_90` the two active electrons are in one
configuration by symmetry, so c has nothing to relax. `h2o_sym`,
`h2o_str` and `butadiene` keep other counts at the two c's.

**Size consistency.** `ethylene_h2o_60` less `ethylene` less `h2o_cas00`,
relaxed: −6.6e-8 in the total energy, of which −6.4e-8 is `E_ref`'s
(`reference/data/README.md`) and −2.5e-9 the correlation energy's.

## Cost

One residual takes some 55,000 small matrix products, whatever the case.
At `butadiene`, two threads, it takes 23 s at best and up to 190 s when the
shared 4-core cloud box is busy: 61 of them and 67 minutes in all.
