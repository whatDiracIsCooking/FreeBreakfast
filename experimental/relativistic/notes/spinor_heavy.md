# `spinor_heavy`: spin-orbit coupling in the SCF against the first order (#6178)

`tests/spinor_heavy.rs`: Br, I and Tl, HBr, HI, TlH and AuH over the
two-component track, against `reference/spinor_heavy.py` (PySCF's GHF with the
same occupations and fitting sets). Point nuclei. "2c" is x2c-SVPall-2c with
its acCD set; "c" is contracted, "u" uncontracted.

**From which element on is the first order not enough?** For the ²P splitting,
from the lightest one here, Br: the first order in the spin-free orbitals is
11 % under experiment for Br, 12 % for I and 38 % for Tl, the SCF within 2 %,
3 % and 3 %. For a closed-shell molecule's bond, from the sixth row: coupling
moves `r_e` by 0.001 bohr in HBr and 0.005 in HI, but by −0.023 in AuH and
−0.053 in TlH, and the first order gives a closed shell none of it.

## The splittings

An SCF averaged over the p shell (`ghf`), then the levels of p⁵ or p¹
(`spinor_ci`, six spinors) under the two-component `h`: the *first order* in
the orbitals of the spin-free X2C `h`, the *SCF* in those of the two-component
one. The screening is `spinor_dlu::screening` at the density of the atom's own
spin-free run. cm⁻¹.

| | bare, first | bare, SCF | screened, first | screened, SCF | experiment |
|---|---|---|---|---|---|
| Br cc-pVDZ u | 3637.2 | 4141.7 | 3277.2 | 3748.5 | 3685.24 |
| Br 2c c | 3678.1 | 4127.8 | 3315.8 | 3738.2 | |
| Br 2c u | 3639.8 | 4145.1 | 3279.2 | 3750.1 | |
| I x2c-SVPall u | 7117.4 | 8300.7 | 6637.6 | 7764.2 | 7603.15 |
| I 2c c | 7151.8 | 8271.8 | 6671.4 | 7736.2 | |
| I 2c u | 7144.8 | 8345.3 | 6664.2 | 7807.4 | |
| Tl 2c c | 5120.1 | 8081.0 | 4874.2 | 7711.7 | 7792.7 |
| Tl 2c u | 5101.0 | 7890.7 | 4855.6 | 7553.5 | |

Experiment is NIST's *Handbook of Basic Atomic Spectroscopic Data*, "Energy
Levels of Neutral Bromine", "Iodine" and "Thallium"
(`physics.nist.gov/PhysRefData/Handbook/Tables/brominetable5.htm`,
`iodinetable5.htm`, `thalliumtable5.htm`). The agreement is no bar: these are
mean-field numbers in double-zeta sets, with no correlation.

**What the first order misses is mostly linear in the coupling.** With the
two-component part of the screened `h` scaled by `λ`
(`the_ratio_against_the_coupling`), the SCF's splitting over the first order's:

| λ | Br cc-pVDZ u | I x2c-SVPall u | Tl 2c u |
|---|---|---|---|
| 0.1 | 1.121 | 1.119 | 1.360 |
| 0.5 | 1.131 | 1.140 | 1.427 |
| 1 | 1.144 | 1.170 | 1.556 |

The ratio does not go to 1 with `λ`. The part left is the orbitals' response
to the coupling, which a first order with response would carry; the growth from
0.1 to 1 is higher order: 2 %, 5 % and 20 % of the first-order splitting.

**Against the trial.** Its numbers are the screened ones over exact integrals,
which the reference's `exact` rows reproduce to the last digit it gave:

| | trial | exact integrals | fitted | fitted − trial |
|---|---|---|---|---|
| Br cc-pVDZ, first order | 3258.2 | 3258.24 | 3277.15 | 18.9 |
| Br cc-pVDZ, SCF | 3731.0 | 3731.01 | 3748.46 | 17.5 |
| I x2c-SVPall, first order | 6638.9 | 6638.90 | 6637.59 | −1.3 |
| I x2c-SVPall, SCF | 7767.1 | 7767.13 | 7764.18 | −2.9 |

I's are within 5 cm⁻¹. **Br's fitted ones, the crate's, are not**: that is the
fit's error, cc-pVDZ-JKFIT being made for the contracted set and used here
under the uncontracted one. The crate has no exact-integral run of its own.

## The hydrides

2c contracted, the closed-shell `ghf`, bare and screened, over the molecule's
decoupling. PySCF's numbers. The minimum and its curvature are those of the
cubic through four energies 0.05 bohr apart.

| | | r_e, bohr | k, hartree/bohr² | Δr_e | Δk | energy lowering, hartree |
|---|---|---|---|---|---|---|
| HBr | spin-free | 2.6544 | 0.2991 | | | |
| | bare | 2.6553 | 0.2981 | +0.0010 | −0.3 % | 0.05826 |
| | screened | 2.6552 | 0.2983 | +0.0008 | −0.3 % | 0.04444 |
| HI | spin-free | 3.0233 | 0.2296 | | | |
| | bare | 3.0289 | 0.2255 | +0.0055 | −1.8 % | 1.26685 |
| | screened | 3.0282 | 0.2259 | +0.0049 | −1.6 % | 1.10475 |
| AuH | spin-free | 2.9592 | 0.1623 | | | |
| | bare | 2.9328 | 0.1634 | −0.0264 | +0.6 % | 19.49602 |
| | screened | 2.9359 | 0.1629 | −0.0233 | +0.3 % | 17.84871 |
| TlH | spin-free | 3.5753 | 0.0795 | | | |
| | bare | 3.5158 | 0.0817 | −0.0595 | +2.8 % | 23.50645 |
| | screened | 3.5219 | 0.0816 | −0.0534 | +2.7 % | 21.56031 |

The lowering, at the third distance, is second order and nearly all the
core's; what the bond feels of it is `Δr_e`.

**Why four points.** The parabola through three (the last three here) reads
`k` off at the middle point, not at each curve's own minimum. Where coupling
moves the minimum the two differ by the anharmonicity: TlH's `k` comes out
0.0803 spin-free and 0.0744 screened, a fall of 7 % where the cubic has a
rise of 3 %; AuH's 0.1620 and 0.1519, a fall of 6 % for the cubic's +0.3 %.
`r_e` moves by at most 0.002 bohr between the two fits.

The highest occupied spinor energies at the third distance, one per Kramers
pair, hartree:

| | spin-free | screened |
|---|---|---|
| HBr | −0.5790, −0.4275, −0.4275 | −0.5795, −0.4339, −0.4209 |
| HI | −0.5281, −0.3814, −0.3814 | −0.5299, −0.3943, −0.3681 |
| AuH | −0.4885, −0.4722, −0.4722, −0.3530 | −0.4930, −0.4597, −0.4474, −0.3524 |
| TlH | −0.8400, −0.8400, −0.5011, −0.2864 | −0.8081, −0.8072, −0.5013, −0.2901 |

## The atom-by-atom decoupling

On an atom it is the molecule's, bit for bit (asserted), so its error on every
splitting is zero. On the hydrides, against the molecule's (screened; the bare
errors are the same to 1.5e-5 in `r_e` and `k`, both programs PySCF):

| | energy, hartree | r_e, bohr | k, hartree/bohr² | worst occupied spinor energy |
|---|---|---|---|---|
| HBr | 2.8e-5 | 4.3e-5 | −6.2e-5 | 9.0e-6 |
| HI | 2.7e-5 | 8.3e-5 | −6.2e-5 | 1.8e-5 |
| AuH | 9.6e-6 | −2.3e-4 | −1.1e-4 | 1.0e-5 |
| TlH | 9.9e-6 | 8.9e-5 | 1.1e-4 | 6.7e-6 |

At least fourteen times below what coupling does to the same `r_e` or `k`, but
for AuH's `k`, five times: coupling itself moves that by 0.3 %.

**The crate's molecular decoupling is not smooth enough for a force constant
at TlH and AuH.** Its energies are off PySCF's by a different amount at each
distance, 5e-8 to 8.9e-5 hartree for TlH and 2e-8 to 1.1e-4 for AuH, and an
error `δ` in one of these energies moves `k` by about `δ/h²`, 400 `δ`:

| screened | k, crate | k, PySCF | r_e, crate | r_e, PySCF |
|---|---|---|---|---|
| TlH, molecular | 0.0581 | 0.0816 | 3.5090 | 3.5219 |
| TlH, atom by atom | 0.0817 | 0.0817 | 3.5220 | 3.5220 |
| AuH, molecular | 0.1783 | 0.1629 | 2.9520 | 2.9359 |
| AuH, atom by atom | 0.1628 | 0.1628 | 2.9357 | 2.9357 |

So the molecular rows above are PySCF's, whose difference from its atom-by-atom
energies is smooth in the distance (TlH: −1.08, −1.02, −0.99, −0.94 in 1e-5
hartree). The likely cause is rounding at `cond(S)` = 4e12
(`notes/spinor_x2c.md`, "TlH"); it was not isolated here. Atom by atom the
decoupling does not change with the distance: the crate's energies are off by
a constant, 3.3e-5 (TlH) and 4.9e-5 (AuH), and the curves agree to 4e-6 bohr
and 3e-6 hartree/bohr². For a heavy molecule's geometry, that is the one to use.

## The checks

| Check | Bar | Largest error |
|---|---|---|
| Br, I splittings vs PySCF, 24 | 0.5 cm⁻¹ | 5.4e-4 |
| Tl splittings, 8, by hand | 0.5 cm⁻¹ | 4.6e-2 |
| HBr energies, 20 | 1e-8 hartree | 7.7e-10 |
| HBr occupied spinor energies | 1e-6 hartree | 1.7e-8 |
| HI energies; spinor energies, by hand | none | 5.5e-8; 2.6e-8 |
| TlH, by hand | none | 8.9e-5; 9.1e-6 |
| AuH, by hand | none | 1.1e-4; 1.3e-5 |

The SCFs' tolerance is 1e-9 on the residual's largest element, 1e-7 for
uncontracted Tl, whose residual stops falling at 9e-9 (I's, uncontracted, at
4e-10).

## Runs

The cloud container, shared with other jobs. `reference/spinor_heavy.py`
(`OMP_NUM_THREADS=2`): 67 min; a rerun of the atoms gave the same values.
`cargo test --locked --test spinor_heavy` (debug, `RAYON_NUM_THREADS=2`): 102 s
and 155 s, one test at a time. By hand: Tl contracted 13 min, 12 of them its
three-centre integrals, uncontracted 3.5 min; the three hydrides 52 min; the
ratio 4 min.
