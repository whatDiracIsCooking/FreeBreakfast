# `hexs/`: the core-hole projection of a RAS wavefunction, a host prototype

HEXS keeps the determinants of a RAS space that have a hole in RAS1, the
core-valence separation as OpenMolcas's `HEXS` and `DEXS` build it
(milestone 114). The spec gains one key, `min_holes`, a lower limit on
RAS1's holes: 1 is HEXS, 2 is DEXS, 0 is the plain RAS space. The working
spec, with its questions and their answers, is
[`note/hexs.md`](note/hexs.md).

**The verdict**: the extended space reaches one hole below the limit; the
RASSCF holds the 1s; the projection costs a core-excited root at most 0.005
eV; RASPT2 leaves out the functions that refill the 1s, where OpenMolcas
keeps them. See "The verdict" below.

This is plain Python over PySCF and numpy on the CPU, on neither gate. It
imports `tools/emit/`'s generators and [`raspt2/`](../raspt2/README.md)'s
modules and copies nothing out of them. Run everything from the repository
root with the `tools` dependency group:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools python -m hexs.<script>
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools pytest -rs -s experimental/ras/hexs/test_<module>.py
```

## What is here

One row per module of the milestone.

| Module | Issue | What |
|--------|-------|------|
| [`note/hexs.md`](note/hexs.md) | #5775 | The working spec: the definition, the cases, and the questions with their answers. |
| [`space.py`](space.py) | #5775 | The space and its CI. `HexsSpace(norb, nelec, ras, max_holes, max_electrons, min_holes=0)` is `rasci_reference.RasSpace` with the blocks under the lower limit taken out, the same string sets and block order, `RasSpace` exactly at 0; it raises on each spec the note refuses. `HexsFCI` is `rasci_reference.RasFCI` over it. The oracle is `rasci_reference.dense`: H over the whole CAS sector element by element, the kept rows and columns diagonalized within the sector's spin. `test_space.py`, 16 checks with no molecule: the four lowest singlets against the oracle's at seeded random integrals over four specs (largest miss 1.8e-14), the dimensions against a determinant count, the refusals. |
| [`states.py`](states.py) | #5776 | The seven references every later module reads, over one set of orbitals a molecule: the ground partner's minimum with the 1s held, and at its orbitals the HEXS roots, water's DEXS root and the CAS control. See "`states.py`" below. `test_states.py` checks the embedding, the energies, the minimum, the core holes, the 1s and the control. |
| [`rdm.py`](rdm.py) | #5777 | The RDMs RASPT2 and the dipoles read, and how far the extended space must reach under a lower limit. `rdm.Space` is `raspt2.rdm.Space` over a `HexsSpace` with a reach `(up, down)`: every intermediate is projected onto `min_holes − down ≤ h ≤ max_holes + up`, `e ≤ max_electrons + up`. `space.rdms(c, f, reach)` and `space.trans_rdms(b, c, reach, f=None, bra=None)` give dm1, dm2, dm3, dm2f, dm3f and dm4f in `docs/caspt2.md`'s layouts; `bra` is b's `Space` where it is not c's, and the reach is counted from c's limits. **The rule**, for a product of k generators, a whole f counted as one and the block-diagonal f′ as none: the upward reach is ⌊k/2⌋. The downward reach is ⌊k/2⌋ too when bra and ket are in one space, and **k − 1 when the bra is in the ground space**, whose missing lower limit bounds nothing from the left. A reach stops at `min_holes` downward and at the most holes and electrons the orbitals take upward. `rdm.least(name, space, ground_bra, block)` returns it. (up, down) before those stops: dm1 (0, 0) both ways; dm2 and dm2f (1, 1) both ways; dm3 and dm3f (1, 1), from a ground bra (1, 2); dm4f (2, 2), from a ground bra (2, 3); with f′, dm2f (0, 0), dm3f (1, 1), dm4f (1, 1), from a ground bra (1, 2). **So at `min_holes = 1` the downward reach is 1 for everything but dm1 (and dm2f with f′), and the two kinds of density do not differ; from `min_holes = 2` they do.** The transition dm1 of a dipole needs (0, 0): it has no intermediate. Its bra is no intermediate either and need not lie in the ket's extended space; code that holds both vectors in one space must hold the ground space for the bra's sake. **Measured** at seeded random vectors and a seeded f, six electrons (`results/rdm/reach.json`: every density at every reach, largest absolute miss): `[1, 4, 0]` at `min_holes, max_holes` (1, 1) and (2, 2), `[2, 3, 1]` at (1, 2) and `max_electrons = 1`, and `[2, 3, 1]` at (3, 3), added because only there does no downward reach stop at 0 holes. At its least reach every density is within 2.7e-15 of the whole-sector product; at every reach not at or above it, in either direction, the miss is at least 5.2e-2, so each pair is the one least, not one of several. At (2, 2) the upward least is 0, one orbital holding no third hole, and no step is below it. **The dimensions** (`results/rdm/dimensions.json`, each spin filling RAS1 and half of RAS2): the extended space at down = `min_holes` *is* the unprojected RAS space at the same upward reach, so HEXS saves the CI vector and nothing in the intermediates: `[2, 4, 8]` at 1 hole and 1 electron, 1760 against 2180 determinants, and 31800 at (1, 1) both ways. DEXS at (1, 1) saves little: `[2, 4, 8]` at 2 and 2, 171508 against 175080. `test_rdm.py`: 49 checks, the counts against a filter of every determinant and `min_holes = 0` against `raspt2.rdm` bit for bit among them. |
| [`rasscf.py`](rasscf.py) | #5778 | The HEXS RASSCF, state-specific (`ss`) and over the four roots (`sa4`), with the 1s held or relaxed, by `rasscf_reference`'s gradient, relaxed Hessian, route and guard. **The 1s is held.** None of its pairs is redundant under exactly one hole; relaxed, the energy's minimum has the 1s doubly occupied in the core and the hole in an orbital of 2s and 3s functions, 14.6 to 19.5 hartree lower, and the point that keeps the hole is a saddle of index 4. Held, all four are minima with the 1s intact; water's `sa4` needed `descend`, the trust-region Newton, to leave a symmetric saddle. The argument and the numbers are in the note, "The RASSCF: the 1s is held". `results/rasscf/<molecule>_<route>_<weighting>.json` has each route's row, a relaxed one with its `descent` and its `stationary_point`; `<molecule>_pairs.json` the gradient's check and each block of pairs. `test_rasscf.py`: 13 checks, the gradient within 6.6e-7 of the CI-relaxed energy's central difference at seeded orbitals (bar 1e-6) among them. |
| [`cvs.py`](cvs.py) | #5779 | What the projection costs: each projected root against every singlet of H, by full diagonalization, over the unprojected RAS space and over the CAS sector, with the overlap, the spread of its weight and the second-order estimate over the determinants taken out. **A HEXS root lies below the state of the RAS space it approximates by at most 2.0e-4 hartree (0.005 eV)**, the DEXS root by 4.6e-3 (0.125 eV); see "What the projection costs" below. `test_cvs.py`, 12 checks: the projector identity (1.8e-13) and P H P's roots (1.3e-13), completeness, the matched roots against the control's cached sector, the committed files. |
| [`dipoles.py`](dipoles.py) | #5780 | Transition dipoles over one set of orbitals. `transition(bra, ket, i, j, origin)` is ⟨I\|μ\|J⟩, the active part by `rdm.trans_rdms`' dm1 at its reach (0, 0), the core and nuclear part weighted by ⟨I\|J⟩; `spectrum(ground, roots)` adds the excitation energies and f = (2/3) ΔE \|μ\|². Two states whose active orbitals or core space differ are refused by name: that is RASSI. **The overlap is not zero**: the ground root and a HEXS root are eigenvectors of two different projected H, the HEXS space inside the ground one, and they overlap by up to 1.0e-3 (water) and 3.4e-4 (ammonia). A dipole without the ⟨I\|J⟩ term moves with the origin; about the centre of nuclear charge it reads water's fourth stick as 2.1e-3 a.u. against 2.9e-4. **Water's K-edge** at the ground partner's orbitals (`results/dipoles/h2o_631g_hexs114.json`): 549.37 eV, f 9.92e-02; 549.57 eV, f 7.32e-02; 571.08 eV, f 6.40e-04; 572.46 eV, f 1.21e-06. `test_dipoles.py`, 7 checks: each dipole against the operator applied in determinants (2.8e-17), swapped (5.6e-17) and about another origin (6.3e-15), the ground state's own against PySCF's (2.4e-15), and the refusals. |
| [`pt2.py`](pt2.py) | #5781 | RASPT2 of a core-excited root by the determinant oracle, and the class functions that refill the 1s kept or projected out. See "`pt2.py`" below. Over the four-root averages, eV above the ground partner, reference → `"keep"` / `"project"`: water 539.14 → 538.20 / 538.17, 541.93 → 540.55 / 540.51, 551.82 → 551.39 / 551.38, 552.74 → 552.54 / 552.51; stretched ammonia 401.46 → 400.74 / 400.72, 403.38 → 402.82 / 402.80, 405.94 → 405.70 / 405.66, 406.24 → 405.99 / 405.96. The variants differ by 0.44 to 1.40 millihartree. **Recommended: `"project"`** ([`note/hexs.md`](note/hexs.md), "RASPT2: the recommendation"): the refilling functions are intruders at IPEA 0.25 and move four of the eight averaged roots by more than 1 millihartree besides. `test_pt2.py`: 21 checks, the projector's two sides by a second route on a small system and the gates over every recorded root. |
| [`multistate.py`](multistate.py) | #5782 | XMS over the four core-excited roots, each variant, by `raspt2.multistate` inside `pt2.projected`; XDW and RMS as numbers. XMS core excitations, eV above the ground partner's RASPT2, `"keep"` / `"project"`: water 538.07 / 538.04, 540.31 / 540.27, 551.20 / 551.19, 552.34 / 552.30; stretched ammonia 400.60 / 400.58, 402.71 / 402.68, 405.62 / 405.59, 405.92 / 405.88. **That is 0.13 to 0.24 eV below `pt2.py`'s single-state ones for water and 0.07 to 0.14 for ammonia**, the same in both variants to 0.006 eV. **`"keep"` is OpenMolcas's XMS within 1.0e-8 hartree**, both molecules, no factor needed; `"project"` is 0.6 to 1.3 millihartree below it. See "`multistate.py`" below. `test_multistate.py`: 23 checks, with U the identity or one root `pt2.pt2` exactly among them. |
| [`outside/`](outside/README.md), [`outside.py`](outside.py) | #5774, #5783 | OpenMolcas's numbers (#5774) and the comparison (#5783), over an exact factor of the conventional integrals and at OpenMolcas's own orbitals. **OpenMolcas computes `"keep"`**, with one coupling of its own: its VJTU-VJAI element of H0 (f_ia's) is √2 times the operators'. With that factor put in, `"keep"` is its E2 at all 16 roots and both shifts, within 1.8e-10 hartree at the roots' own orbitals and 1.2e-7 at the ground's, valence intruders included; `"project"` is 6.2e-4 to 1.4e-3 off at the former. As `pt2.py` stands, without the factor, `"keep"` is 9.3e-7 to 7.2e-5 off there and misses the 1e-6 bar at 13 of those 16 root-and-shift pairs. The CI roots agree within 4.7e-9 hartree, the held RASSCFs within 8.3e-9 a root (**water's average is a saddle in both programs**, 32 millihartree above our minimum), RASSI's dipoles and oscillator strengths within 3.9e-10. See the note, "What OpenMolcas computes". `test_outside.py`: 23 checks. |
| [`verdict.py`](verdict.py) | #5784 | The table of "The verdict" below, each row a `results/` file and key. |
| `goldens.py` | #5784 | The goldens at the verdict's choices: the references, RASPT2, XMS and the dipoles. Moved into the tree, `tools/emit/hexs_reference.py`; see "The goldens" below. |
| [`note/design.md`](note/design.md) | #5784 | The text proposed for `docs/rasscf.md`, `docs/caspt2.md` and their rules rows. |

## `states.py`

`states.load(name)` returns one state as
[`raspt2/`](../raspt2/README.md)'s dict ("The keys" there) with `min_holes`
beside the other limits, building every state of its molecule first if the
cache does not have it. Run as a script it builds what is missing (all with
`--rebuild`) and prints each state's energies and checks. Both molecules
are 6-31G with cc-pVDZ-JKFIT, two core orbitals, `ras = [1, 4, 0]`,
three α and three β active electrons; `<mol>` is `h2o` or `nh3_str2`.

| Case | Kind | Holes | What |
|---|---|---|---|
| `<mol>_631g_hexs114_ground` | `rasscf` | 0 to 1 | The ground partner: the DF-RASSCF minimum with the 1s held. 84 of the 100 determinants. |
| `<mol>_631g_hexs114` | `rasci` | 1 | The four lowest HEXS singlets at the partner's orbitals. 48 determinants. |
| `h2o_631g_hexs114_dexs` | `rasci` | 2 | The lowest DEXS singlet at the partner's orbitals. 16 determinants. |
| `<mol>_631g_hexs114_ss` | `rasscf` | 1 | The HEXS RASSCF minimum on the lowest root, the 1s held at the partner's (`rasscf.py`). |
| `<mol>_631g_hexs114_sa4` | `rasscf` | 1 | The same over the four lowest at equal weights. |
| `<mol>_631g_hexs114_cas` | `control` | 0 to 2 | The lowest root of the CAS(6,5) at the partner's orbitals, and every root of the sector: `sector_energies` and `sector_s2`, 100 roots of which 50 singlets. |

**The orbitals' order.** `active` is not contiguous: the two occupied
orbitals between the 1s and the valence are inactive. The SCF's orbitals
are put in the order core, active, virtual before anything reads them, so
`mo`'s core block holds the SCF's orbitals 1 and 2 (from 0) and its column
`ncore` is the 1s. Every state of a molecule has the same active columns
and the same core and virtual spaces; within those two blocks each is
canonical over its own Fock, the four HEXS roots' over their equal-weight
average, so the columns there differ from state to state. `_ss` and `_sa4`
are the exception: each has orbitals of its own, and shares only the 1s.

**The 1s is held.** The partner is a minimum over every pair but the 1s's
own (against the core, RAS2 and the virtuals), the 1s staying the SCF's.
Over every pair there is no minimum with the 1s in RAS1: a hole in a
valence orbital correlates more than one in the 1s, so the 1s rotates out
of RAS1. Run so, the route did not converge for either molecule: it
stopped at ‖g‖ 3.4e-3 (water) and 5.0e-4 (ammonia) with RAS1 a mix of the
heavy atom's 1s, 2s and 3s functions, below the held minimum by 1.7e-4 and
7.8e-5 hartree. At the held minimum:

| | water | stretched ammonia |
|---|---|---|
| energy | −76.03707409 | −56.03444813 |
| ‖g‖, the pairs optimized | 2.8e-13 | 1.5e-12 |
| least eigenvalue, the pairs optimized | +0.0194 | +0.1007 |
| ‖g‖, every pair | 3.5e-3 | 1.7e-2 |
| least eigenvalue, every pair | −0.194 | −0.080 |
| the 1s's coefficient on the first s function | 0.99578 | 0.99628 |

The core-excited roots above their partner, hartree:

| Case | Roots |
|---|---|
| `h2o_631g_hexs114` | 20.18886, 20.19647, 20.98662, 21.03743 |
| `nh3_str2_631g_hexs114` | 14.87265, 14.96912, 15.08380, 15.11783 |
| `h2o_631g_hexs114_dexs` | 43.37901 |
| `h2o_631g_hexs114_ss` | 19.78768 |
| `h2o_631g_hexs114_sa4` | 19.81290, 19.91564, 20.27898, 20.31279 |
| `nh3_str2_631g_hexs114_ss` | 14.74073 |
| `nh3_str2_631g_hexs114_sa4` | 14.75323, 14.82408, 14.91784, 14.92888 |

Measured on the cloud container (4 cores, one thread a process, beside
other runs): 65 s to build a molecule from a cold cache (the route 46 s,
the relaxed Hessian over every pair 20 s), and `test_states.py` 44 s from
a warm one, most of it the import. The largest miss of ⟨c|H|c⟩ against the
solver's energy is 1.5e-13, and of the control against PySCF's DF-CASCI
2.1e-14.

## What the projection costs

The energy of the root of H nearest each projected root (largest overlap)
less the projected root's, over the unprojected RAS space (`min_holes = 0`,
`max_holes` the root's) and over the CAS sector, whose `max_holes` is 2.
From `results/cvs/`: `difference`, `second_order`, `spread` (1 − overlap²).

| Root | RAS, Eh | RAS, eV | second order, Eh | spread | CAS, Eh | CAS, eV | second order, Eh | spread |
|---|---|---|---|---|---|---|---|---|
| `h2o_631g_hexs114` 0 | +1.44e−05 | +0.0004 | +1.43e−05 | 7.8e−07 | −1.16e−03 | −0.0316 | −1.15e−03 | 5.3e−05 |
| `h2o_631g_hexs114` 1 | +7.60e−05 | +0.0021 | +7.60e−05 | 4.0e−06 | −2.70e−03 | −0.0734 | −2.64e−03 | 1.3e−04 |
| `h2o_631g_hexs114` 2 | +4.58e−05 | +0.0012 | +4.61e−05 | 2.3e−06 | −6.93e−04 | −0.0189 | −6.85e−04 | 4.6e−05 |
| `h2o_631g_hexs114` 3 | +1.96e−04 | +0.0053 | +1.97e−04 | 1.0e−05 | −2.57e−03 | −0.0699 | −2.43e−03 | 1.7e−04 |
| `nh3_str2_631g_hexs114` 0 | +1.21e−05 | +0.0003 | +1.21e−05 | 8.5e−07 | −5.70e−04 | −0.0155 | −5.50e−04 | 4.0e−05 |
| `nh3_str2_631g_hexs114` 1 | +8.93e−06 | +0.0002 | +8.90e−06 | 6.3e−07 | −5.12e−04 | −0.0139 | −5.07e−04 | 3.5e−05 |
| `nh3_str2_631g_hexs114` 2 | +1.03e−05 | +0.0003 | +1.03e−05 | 7.4e−07 | −2.88e−04 | −0.0078 | −2.78e−04 | 6.7e−05 |
| `nh3_str2_631g_hexs114` 3 | +2.62e−05 | +0.0007 | +2.65e−05 | 1.8e−06 | −9.60e−04 | −0.0261 | −9.14e−04 | 1.1e−04 |
| `h2o_631g_hexs114_dexs` 0 | +4.61e−03 | +0.1255 | +4.70e−03 | 2.1e−04 | +4.61e−03 | +0.1255 | +4.70e−03 | 2.1e−04 |

**Against the RAS space the projection costs at most 2.0e-4 hartree
(0.005 eV) for a HEXS root.** The sign is up: the core-full determinants
lie 13 hartree or more below, so H's coupling to them pushes a
core-excited state higher. No valence state is near: the least |E_I − E_k|
over the taken-out determinants is 16.0 hartree for water and 13.6 for
ammonia, which is why second order gives the difference to within 2%.

**Against the CAS the difference is negative and 13 to 80 times larger**, up to −2.7e-3 hartree (−0.073 eV) for water. That is not the
lower limit's cost but the upper one's: the determinants with two 1s holes,
which `max_holes = 1` leaves out, lie above the root and correlate it. The
DEXS root's CAS and RAS spaces are the same, and its projection costs
+4.6e-3 hartree (0.125 eV).

## `pt2.py`

`pt2.pt2(state, variant)` is `raspt2.oracle.oracle` with the active Fock
block-diagonal, over all of the class functions (`"keep"`), over their
parts with at least `min_holes` holes in RAS1 (`"project"`) or over the
rest (`"refill"`, what `"project"` leaves out, solved alone). It reads
`state["ci"]`; `pt2.root(state, k)` is root k alone with its own density's
Fock, which is what `case(name)` runs. `pt2.projected(state, variant)` is
the projector as a context around any call that ends in
`caspt2_reference.oracle`, `raspt2.multistate.multistate` among them.
`python -m hexs.pt2 --table` prints the excitation energies from
`results/pt2/`, whose files hold, per root and variant: every shift's
energies, counts and least denominators, the unshifted signed denominators
per class and of the coupled equation, the oracle's gates, and the internal
space whole and its core-refilling part.

Energies above the ground partner at the same shift, eV, `"keep"` /
`"project"`, then hartree × 10³: `"keep"` less `"project"` unshifted and at
the imaginary shift 0.2, and the refilling functions' own E2 with the
classes uncoupled; then the norm² of `"keep"`'s first-order function, and
the least |denominator| of the refilling functions at IPEA 0.25. The names
drop `_631g_hexs114`; no suffix is the four roots at the ground orbitals.

| State | Root | Reference | RASPT2 | Imaginary 0.2 | Δ | Δ, imaginary | Refilling, uncoupled | norm² | IPEA's least |
|---|---|---|---|---|---|---|---|---|---|
| `h2o_sa4` | 0 | 539.14 | 538.20 / 538.17 | 538.20 / 538.17 | 0.99 | 0.99 | 0.80 | 0.04 | 0.2892 |
| `h2o_sa4` | 1 | 541.93 | 540.55 / 540.51 | 540.55 / 540.51 | 1.32 | 1.32 | 1.03 | 0.05 | 0.0427 |
| `h2o_sa4` | 2 | 551.82 | 551.39 / 551.38 | 551.39 / 551.38 | 0.44 | 0.44 | 0.47 | 0.03 | 16.4652 |
| `h2o_sa4` | 3 | 552.74 | 552.54 / 552.51 | 552.54 / 552.51 | 1.23 | 1.23 | 1.31 | 0.03 | 16.4658 |
| `nh3_str2_sa4` | 0 | 401.46 | 400.74 / 400.72 | 400.74 / 400.72 | 0.75 | 0.75 | 0.62 | 0.04 | 0.3066 |
| `nh3_str2_sa4` | 1 | 403.38 | 402.82 / 402.80 | 402.82 / 402.80 | 0.70 | 0.70 | 0.61 | 0.04 | 5.5973 |
| `nh3_str2_sa4` | 2 | 405.94 | 405.70 / 405.66 | 405.69 / 405.65 | 1.40 | 1.34 | 1.27 | 0.12 | 4.0976 |
| `nh3_str2_sa4` | 3 | 406.24 | 405.99 / 405.96 | 406.00 / 405.96 | 1.33 | 1.32 | 1.25 | 0.04 | 7.4805 |
| `h2o_ss` | 0 | 538.45 | 538.08 / 538.06 | 538.08 / 538.06 | 0.78 | 0.78 | 0.69 | 0.03 | 0.0025 |
| `nh3_str2_ss` | 0 | 401.12 | 400.63 / 400.61 | 400.63 / 400.61 | 0.68 | 0.68 | 0.59 | 0.04 | 1.5937 |
| `h2o` | 0 | 549.37 | 536.20 / 536.14 | 536.73 / 536.67 | 2.40 | 2.18 | 0.69 | 1.29 | 0.0193 |
| `h2o` | 1 | 549.57 | 522.26 / 522.04 | 527.88 / 527.74 | 8.36 | 4.85 | 0.65 | 5.63 | 0.3979 |
| `h2o` | 2 | 571.08 | 549.42 / 549.03 | 425.20 / 431.53 | 14.13 | −232.62 | 1.01 | 17.52 | 6.1707 |
| `h2o` | 3 | 572.46 | 508.84 / 507.56 | 531.78 / 531.56 | 47.18 | 8.12 | 0.83 | 71.27 | 12.2130 |
| `h2o_dexs` | 0 | 1180.40 | 1128.32 / 1112.46 | 1136.79 / 1131.38 | 582.53 | 198.98 | 11.25 | 43.42 | 17.6634 |
| `nh3_str2` | 0 | 404.71 | 400.63 / 400.62 | 400.64 / 400.63 | 0.35 | 0.33 | 0.43 | 0.13 | 1.2390 |
| `nh3_str2` | 1 | 407.33 | 405.50 / 404.37 | 402.63 / 402.62 | 41.57 | 0.43 | 0.44 | 48.58 | 1.9504 |
| `nh3_str2` | 2 | 410.45 | 405.03 / 405.00 | 405.24 / 405.22 | 0.98 | 0.63 | 0.74 | 0.43 | 2.0114 |
| `nh3_str2` | 3 | 411.38 | 404.43 / 404.33 | 405.40 / 405.37 | 3.60 | 0.82 | 0.73 | 1.80 | 1.1569 |

**At the core-excited roots' own orbitals** (`_sa4`, `_ss`) the two
variants differ by 0.4 to 1.4 millihartree (0.01 to 0.04 eV) at every
shift but one, the refilling functions' own E2 to within 0.3
millihartree. `"keep"` is the higher: the functions lie below the root and
push it up. The one is water's `_ss` root at IPEA 0.25, 1.50 millihartree.
**At the ground orbitals** RASPT2 is not usable for water, in either
variant: with the orbitals unrelaxed the first-order function's norm²
is 1.3 to 71, E2 −0.56 to −2.4 hartree, and the coupled equation has
eigenvalues down to 0.002, so its difference between the variants is
that near-singularity amplifying the same small part (ammonia's root 1
likewise). The shifts do not mend it (the real one gives water's root 3
an E2 of −271 hartree). The DEXS root, at the ground orbitals too,
is the same, and there the refilling functions are worth ten times more,
1.1e-2 hartree uncoupled.

**The refilling functions' denominators** are −22 to −12 hartree
unshifted, −44 for the DEXS root's double refill: no intruder. **At IPEA
0.25 they have some**: least |denominator| 0.0025 (water's `_ss`, Sr),
0.019 (water's root 0 at the ground orbitals, Sr) and 0.043 (water's
`_sa4` root 1, Si), and 0.29 to 0.40 on three more. The hole-keeping
functions have their own, the same in both variants: 0.0013 and 0.0056
in Sr (ammonia's `_sa4` roots 2 and 3, unshifted), and 0.02 to 0.04 at
three of the roots at the ground orbitals.

**The internal space**, omitted, is worth −1.6e-3 to −1.6e-4 hartree at the
relaxed roots. Its core-refilling part alone is worth +1.0e-5 to +9.9e-5,
its least |denominator| 13.8.

Measured on the cloud container (4 cores, one thread a process, two
processes side by side beside other runs, load 6 to 9): a pass 8 to 43 s
for water and 46 to 153 s for ammonia, about 40 minutes for every state;
`test_pt2.py` 112 s, half of it the import.

## `multistate.py`

`multistate.multistate(state, variant, forms=("xms",))` is
`raspt2.multistate.multistate` over the block-diagonal active Fock, each
rotated state's functions `variant`'s. `python -m hexs.multistate --table`
prints the numbers below from `results/multistate/`: `<case>.json` per
average, `<reference>_outside.json` for the comparison with OpenMolcas.

eV above the ground partner's RASPT2, no shift, single-state → XMS; then
the XMS eigenvalues' `"keep"` less `"project"` in hartree × 10³. The names
drop `_631g_hexs114`.

| State | Root | `"keep"` | moved | `"project"` | moved | Δ |
|---|---|---|---|---|---|---|
| `h2o_sa4` | 0 | 538.195 → 538.068 | −0.127 | 538.168 → 538.040 | −0.128 | 1.01 |
| `h2o_sa4` | 1 | 540.546 → 540.311 | −0.235 | 540.510 → 540.274 | −0.236 | 1.38 |
| `h2o_sa4` | 2 | 551.391 → 551.201 | −0.191 | 551.380 → 551.189 | −0.190 | 0.43 |
| `h2o_sa4` | 3 | 552.540 → 552.336 | −0.204 | 552.506 → 552.303 | −0.204 | 1.23 |
| `nh3_str2_sa4` | 0 | 400.739 → 400.597 | −0.142 | 400.719 → 400.576 | −0.143 | 0.79 |
| `nh3_str2_sa4` | 1 | 402.821 → 402.706 | −0.115 | 402.802 → 402.680 | −0.121 | 0.95 |
| `nh3_str2_sa4` | 2 | 405.702 → 405.623 | −0.079 | 405.664 → 405.587 | −0.077 | 1.33 |
| `nh3_str2_sa4` | 3 | 405.994 → 405.922 | −0.072 | 405.957 → 405.885 | −0.072 | 1.34 |

At the imaginary shift 0.2 water's moves are the same within 0.002 eV and
ammonia's are −0.14, −0.08, −0.05 and −0.05. **Water's four roots do not
couple**: they are one of each symmetry, so its whole move is the average's
Fock in place of each root's own (the note, "XMS over the core-excited
roots").

**Intruders.** Ammonia's single-state roots 2 and 3 had hole-keeping
functions at 0.0013 and 0.0056 hartree. Rotated, over the average's Fock,
those two states' least are 0.12 and 0.08, and the second state takes one:
0.011 in Sr, reference weight 0.77 (`"keep"`) and 0.73 (`"project"`), 0.96
at the imaginary shift, which moves that XMS energy by 1.3 and 1.5
millihartree. Water's least is 0.029, its weights 0.947 or more.

**Against OpenMolcas** (`outside/`, #5774), its reference reached here
over an exact factor of the conventional ERI, hartree:

| Reference | roots, largest miss | XMS `"keep"`, largest miss | `"project"` less OpenMolcas |
|---|---|---|---|
| `h2o_hexs_sa4`, the symmetric saddle | 7.6e-9 | 1.0e-8 | −9.8e-4, −1.2e-3, −5.7e-4, −1.1e-3 |
| `nh3_str2_hexs_sa4` | 4.8e-9 | 3.4e-9 | −7.9e-4, −9.5e-4, −1.3e-3, −1.3e-3 |

Measured on the cloud container (4 cores, one thread a process, two
processes side by side beside other runs, load 6 to 7): XMS alone 46 to 62
s for water and 139 to 158 s for ammonia, a case with every form and check
5.4 minutes a variant for water and 11 to 16 for ammonia.

## The verdict

Each answer below cites rows of the table under it, which `verdict.py`
prints from the `results/` files and keys its last column names
(`PYTHONPATH=experimental/ras uv run --frozen python -m hexs.verdict`;
`--check` compares it with this page). Rows are cited by their first
column. The text the design pages would take is
[`note/design.md`](note/design.md).

**1. The reach: one hole below `min_holes`, one above `max_holes`, for
every density the tree forms.** For ⟨I\|…\|I⟩ in one space dm3 and dm4f
with the block-diagonal Fock need at most (up, down) = (1, 1), dm4f with
the whole Fock two on one side, a transition dm1 (0, 0) (rows "1 reach").
From a ground space with no lower limit the downward reach is one more
where there are holes to lose: dm3 to a two-hole space needs (0, 2). At or
above its least reach a density is exact to 2.7e-15; at any other it
misses by 0.053 or more. **At `min_holes = 1` the extended space is the
RAS space's own**, so HEXS makes the CI vector smaller (1760 for 2180
determinants at [2, 4, 8]) and no intermediate (31800 either way); DEXS
takes 2 % off the extended space. The whole Fock's reach would cost 5.5
times the (1, 1) space at HEXS and 2.8 at DEXS.

**2. The RASSCF: the 1s held at the ground partner's.** Held, all four
runs have a minimum (least eigenvalue 0.0025 to 0.11). With the 1s free
the point that keeps the core hole is a saddle with four negative
eigenvalues, −29 to −39 hartree at the least, and the minimum is 14.6 to
19.5 hartree lower, the 1s doubly occupied in the core (weight 0.999 or
more) and the hole gone from it (rows "2 RASSCF"). Holding costs 0.16 to
0.40 eV on an absolute position. Against OpenMolcas the held roots agree
within 8.3e-9 hartree. **Water's average has a trap**: from symmetric
orbitals both programs stop on a saddle, 32 millihartree above the minimum
cached here.

**3. What the projection costs a root: next to nothing for one core hole.**
A HEXS root lies above the root of the RAS space it approximates by at most
0.0053 eV, the DEXS root by 0.125 eV (rows "3 cost"): the nearest
determinant taken out is 13.6 hartree away. The CAS sector's roots are 0.3
to 2.7 millihartree below the projected ones, which is `max_holes = 1`'s
cost and not the lower limit's.

**4. RASPT2: project out the functions that refill the 1s.** Kept, they
move the averaged roots by 0.44 to 1.40 millihartree, four of the eight by
more than one, and at IPEA 0.25 they are intruders: 0.0025 hartree at
water's own root, where the functions left have 0.79 (rows "4 RASPT2").
The CI has no element that reaches those determinants, so the projected
space is also the consistent one. **OpenMolcas computes the other
variant**, `"keep"`: its CASPT2 does not know of HEXS. `"keep"` is within
7.2e-5 hartree of it at averaged orbitals and within 1.8e-10 once
OpenMolcas's one H0 element that is √2 times the operators' is put in;
`"project"` is 6.4e-4 to 1.4e-3 off. **XMS says the same** (rows "4 XMS"):
`"keep"` is OpenMolcas's within 1.1e-8, with no factor, since f_ia vanishes
for the average's Fock at its own stationary point, and the variants are
0.43 to 1.38 millihartree apart. Two limits hold for either variant. The
orbitals have to be relaxed for the core hole: at the ground partner's,
water's first-order functions have a norm² of 1.3 to 74. And the
hole-keeping functions have intruders of their own, 0.0013 hartree in
ammonia, which the imaginary shift is for.

**5. The K-edge sticks**, eV above the ground partner at the same level
(its RASPT2 for the last two), `"project"`, over each molecule's averaged
orbitals (rows "5 K-edge"):

| Root | Water: reference | RASPT2 | XMS | Ammonia: reference | RASPT2 | XMS |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 539.14 | 538.17 | 538.04 | 401.46 | 400.72 | 400.58 |
| 1 | 541.93 | 540.51 | 540.27 | 403.38 | 402.80 | 402.68 |
| 2 | 551.82 | 551.38 | 551.19 | 405.94 | 405.66 | 405.59 |
| 3 | 552.74 | 552.51 | 552.30 | 406.24 | 405.96 | 405.88 |

Correlation lowers a position by 0.2 to 1.4 eV and XMS by 0.07 to 0.24
more. **The intensities exist at the reference level only**, at shared
orbitals: the RASPT2 and XMS sticks are moved positions. At the ground
partner's orbitals the positions are 8 to 20 eV for water and 3 to 5 eV for
ammonia above the averaged ones, what the missing relaxation costs. There
the ground and core-excited states overlap by up to 9.8e-4, so a dipole
needs its core and nuclear part weighted by the overlap or it moves with
the origin. The oscillator strengths agree with OpenMolcas's RASSI within
3.9e-10.

**What was not asked.** Whether another start reaches a lower held minimum
(the uniqueness check of `tools/emit/hexs_reference.py`, #6029, turns the
start: every minimum but `h2o_631g_hexs114_sa4` passes it), a basis with
functions in the Auger continuum, an atom whose 1s is not alone in RAS1,
and spin-orbit coupling.

| Q | What | Value | Read from |
|---|---|---:|---|
| 1 reach | [1, 4, 0], 1 hole: dm3, one space, (up, down) | (1, 1) | `rdm/reach.json:hexs_140.same/f.dm3.least` |
| 1 reach | [1, 4, 0], 1 hole: dm4f with f′, one space, (up, down) | (1, 1) | `rdm/reach.json:hexs_140.same/f_block.dm4f.least` |
| 1 reach | [1, 4, 0], 1 hole: dm4f with f whole, one space, (up, down) | (1, 1) | `rdm/reach.json:hexs_140.same/f.dm4f.least` |
| 1 reach | [1, 4, 0], 1 hole: dm1 from the ground space, (up, down) | (0, 0) | `rdm/reach.json:hexs_140.ground_bra/f.dm1.least` |
| 1 reach | [1, 4, 0], 1 hole: dm3 from the ground space, (up, down) | (1, 1) | `rdm/reach.json:hexs_140.ground_bra/f.dm3.least` |
| 1 reach | [1, 4, 0], 1 hole: dm4f with f′ from the ground space, (up, down) | (1, 1) | `rdm/reach.json:hexs_140.ground_bra/f_block.dm4f.least` |
| 1 reach | [1, 4, 0], 2 holes: dm3, one space, (up, down) | (0, 1) | `rdm/reach.json:dexs_140.same/f.dm3.least` |
| 1 reach | [1, 4, 0], 2 holes: dm4f with f′, one space, (up, down) | (0, 1) | `rdm/reach.json:dexs_140.same/f_block.dm4f.least` |
| 1 reach | [1, 4, 0], 2 holes: dm4f with f whole, one space, (up, down) | (0, 2) | `rdm/reach.json:dexs_140.same/f.dm4f.least` |
| 1 reach | [1, 4, 0], 2 holes: dm1 from the ground space, (up, down) | (0, 0) | `rdm/reach.json:dexs_140.ground_bra/f.dm1.least` |
| 1 reach | [1, 4, 0], 2 holes: dm3 from the ground space, (up, down) | (0, 2) | `rdm/reach.json:dexs_140.ground_bra/f.dm3.least` |
| 1 reach | [1, 4, 0], 2 holes: dm4f with f′ from the ground space, (up, down) | (0, 2) | `rdm/reach.json:dexs_140.ground_bra/f_block.dm4f.least` |
| 1 reach | [2, 3, 1], 1 to 2 holes: dm3, one space, (up, down) | (1, 1) | `rdm/reach.json:hexs_231.same/f.dm3.least` |
| 1 reach | [2, 3, 1], 1 to 2 holes: dm4f with f′, one space, (up, down) | (1, 1) | `rdm/reach.json:hexs_231.same/f_block.dm4f.least` |
| 1 reach | [2, 3, 1], 1 to 2 holes: dm4f with f whole, one space, (up, down) | (2, 1) | `rdm/reach.json:hexs_231.same/f.dm4f.least` |
| 1 reach | [2, 3, 1], 1 to 2 holes: dm1 from the ground space, (up, down) | (0, 0) | `rdm/reach.json:hexs_231.ground_bra/f.dm1.least` |
| 1 reach | [2, 3, 1], 1 to 2 holes: dm3 from the ground space, (up, down) | (1, 1) | `rdm/reach.json:hexs_231.ground_bra/f.dm3.least` |
| 1 reach | [2, 3, 1], 1 to 2 holes: dm4f with f′ from the ground space, (up, down) | (1, 1) | `rdm/reach.json:hexs_231.ground_bra/f_block.dm4f.least` |
| 1 reach | [2, 3, 1], 3 holes: dm3, one space, (up, down) | (1, 1) | `rdm/reach.json:three_231.same/f.dm3.least` |
| 1 reach | [2, 3, 1], 3 holes: dm4f with f′, one space, (up, down) | (1, 1) | `rdm/reach.json:three_231.same/f_block.dm4f.least` |
| 1 reach | [2, 3, 1], 3 holes: dm4f with f whole, one space, (up, down) | (1, 2) | `rdm/reach.json:three_231.same/f.dm4f.least` |
| 1 reach | [2, 3, 1], 3 holes: dm1 from the ground space, (up, down) | (0, 0) | `rdm/reach.json:three_231.ground_bra/f.dm1.least` |
| 1 reach | [2, 3, 1], 3 holes: dm3 from the ground space, (up, down) | (1, 2) | `rdm/reach.json:three_231.ground_bra/f.dm3.least` |
| 1 reach | [2, 3, 1], 3 holes: dm4f with f′ from the ground space, (up, down) | (1, 2) | `rdm/reach.json:three_231.ground_bra/f_block.dm4f.least` |
| 1 reach | largest miss at or above a density's least reach | +2.66e-15 | every `miss` in `rdm/reach.json` at or above its `least` |
| 1 reach | smallest miss at any other reach | 0.0525783 | every `miss` in `rdm/reach.json` not at or above its `least` |
| 1 reach | [2, 4, 8], 1 hole, max_electrons 1: the space | 1760 | `rdm/dimensions.json:35.0,0.dimension` |
| 1 reach | [2, 4, 8], 1 hole, max_electrons 1: the RAS space with no lower limit | 2180 | `rdm/dimensions.json:35.ras+0.dimension` |
| 1 reach | [2, 4, 8], 1 hole, max_electrons 1: extended (1, 1) | 31800 | `rdm/dimensions.json:35.1,1.dimension` |
| 1 reach | [2, 4, 8], 1 hole, max_electrons 1: extended +1 with no lower limit | 31800 | `rdm/dimensions.json:35.ras+1.dimension` |
| 1 reach | [2, 4, 8], 1 hole, max_electrons 1: (2, 1) / (1, 1), what f whole would cost | 5.50566 | `rdm/dimensions.json:35.2,1.dimension` / `rdm/dimensions.json:35.1,1.dimension` |
| 1 reach | [2, 4, 8], 2 holes, max_electrons 2: the space | 18980 | `rdm/dimensions.json:37.0,0.dimension` |
| 1 reach | [2, 4, 8], 2 holes, max_electrons 2: the RAS space with no lower limit | 31800 | `rdm/dimensions.json:37.ras+0.dimension` |
| 1 reach | [2, 4, 8], 2 holes, max_electrons 2: extended (1, 1) | 171508 | `rdm/dimensions.json:37.1,1.dimension` |
| 1 reach | [2, 4, 8], 2 holes, max_electrons 2: extended +1 with no lower limit | 175080 | `rdm/dimensions.json:37.ras+1.dimension` |
| 1 reach | [2, 4, 8], 2 holes, max_electrons 2: (2, 2) / (1, 1), what f whole would cost | 2.76212 | `rdm/dimensions.json:37.2,2.dimension` / `rdm/dimensions.json:37.1,1.dimension` |
| 2 RASSCF | h2o ss, held: the energy | -56.24939717 | `rasscf/h2o_631g_hexs114_held_ss.json:energy` |
| 2 RASSCF | h2o ss, held: least eigenvalue | +0.00727 | `rasscf/h2o_631g_hexs114_held_ss.json:least_eigenvalue` |
| 2 RASSCF | h2o ss, relaxed, the hole kept: negative eigenvalues | 4 | `rasscf/h2o_631g_hexs114_relaxed_ss.json:stationary_point.negative_eigenvalues` |
| 2 RASSCF | h2o ss, relaxed, the hole kept: least eigenvalue | -38.8948637 | `rasscf/h2o_631g_hexs114_relaxed_ss.json:stationary_point.least_eigenvalue` |
| 2 RASSCF | h2o ss: what holding costs, the energy above that saddle, eV | 0.397 | `rasscf/h2o_631g_hexs114_held_ss.json:energy` − `rasscf/h2o_631g_hexs114_relaxed_ss.json:stationary_point.energy`, in eV |
| 2 RASSCF | h2o ss, relaxed, the minimum: the 1s's weight in the core | 0.999951 | `rasscf/h2o_631g_hexs114_relaxed_ss.json:descent.ground_1s_weight.core` |
| 2 RASSCF | h2o ss, relaxed, the minimum: its energy above the held one's | -19.47161855 | `rasscf/h2o_631g_hexs114_relaxed_ss.json:descent.energy` − `rasscf/h2o_631g_hexs114_held_ss.json:energy` |
| 2 RASSCF | h2o sa4, held: the energy | -55.95699872 | `rasscf/h2o_631g_hexs114_held_sa4.json:energy` |
| 2 RASSCF | h2o sa4, held: least eigenvalue | +0.00973 | `rasscf/h2o_631g_hexs114_held_sa4.json:least_eigenvalue` |
| 2 RASSCF | h2o sa4, relaxed, the hole kept: negative eigenvalues | 4 | `rasscf/h2o_631g_hexs114_relaxed_sa4.json:stationary_point.negative_eigenvalues` |
| 2 RASSCF | h2o sa4, relaxed, the hole kept: least eigenvalue | -38.43399912 | `rasscf/h2o_631g_hexs114_relaxed_sa4.json:stationary_point.least_eigenvalue` |
| 2 RASSCF | h2o sa4: what holding costs, the energy above that saddle, eV | 0.244 | `rasscf/h2o_631g_hexs114_held_sa4.json:energy` − `rasscf/h2o_631g_hexs114_relaxed_sa4.json:stationary_point.energy`, in eV |
| 2 RASSCF | h2o sa4, relaxed, the minimum: the 1s's weight in the core | 0.999998 | `rasscf/h2o_631g_hexs114_relaxed_sa4.json:descent.ground_1s_weight.core` |
| 2 RASSCF | h2o sa4, relaxed, the minimum: its energy above the held one's | -19.46388128 | `rasscf/h2o_631g_hexs114_relaxed_sa4.json:descent.energy` − `rasscf/h2o_631g_hexs114_held_sa4.json:energy` |
| 2 RASSCF | nh3_str2 ss, held: the energy | -41.29372307 | `rasscf/nh3_str2_631g_hexs114_held_ss.json:energy` |
| 2 RASSCF | nh3_str2 ss, held: least eigenvalue | +0.00248 | `rasscf/nh3_str2_631g_hexs114_held_ss.json:least_eigenvalue` |
| 2 RASSCF | nh3_str2 ss, relaxed, the hole kept: negative eigenvalues | 4 | `rasscf/nh3_str2_631g_hexs114_relaxed_ss.json:stationary_point.negative_eigenvalues` |
| 2 RASSCF | nh3_str2 ss, relaxed, the hole kept: least eigenvalue | -28.989467 | `rasscf/nh3_str2_631g_hexs114_relaxed_ss.json:stationary_point.least_eigenvalue` |
| 2 RASSCF | nh3_str2 ss: what holding costs, the energy above that saddle, eV | 0.168 | `rasscf/nh3_str2_631g_hexs114_held_ss.json:energy` − `rasscf/nh3_str2_631g_hexs114_relaxed_ss.json:stationary_point.energy`, in eV |
| 2 RASSCF | nh3_str2 ss, relaxed, the minimum: the 1s's weight in the core | 0.999248 | `rasscf/nh3_str2_631g_hexs114_relaxed_ss.json:descent.ground_1s_weight.core` |
| 2 RASSCF | nh3_str2 ss, relaxed, the minimum: its energy above the held one's | -14.66706212 | `rasscf/nh3_str2_631g_hexs114_relaxed_ss.json:descent.energy` − `rasscf/nh3_str2_631g_hexs114_held_ss.json:energy` |
| 2 RASSCF | nh3_str2 sa4, held: the energy | -41.1784424 | `rasscf/nh3_str2_631g_hexs114_held_sa4.json:energy` |
| 2 RASSCF | nh3_str2 sa4, held: least eigenvalue | 0.110892 | `rasscf/nh3_str2_631g_hexs114_held_sa4.json:least_eigenvalue` |
| 2 RASSCF | nh3_str2 sa4, relaxed, the hole kept: negative eigenvalues | 4 | `rasscf/nh3_str2_631g_hexs114_relaxed_sa4.json:stationary_point.negative_eigenvalues` |
| 2 RASSCF | nh3_str2 sa4, relaxed, the hole kept: least eigenvalue | -28.59523749 | `rasscf/nh3_str2_631g_hexs114_relaxed_sa4.json:stationary_point.least_eigenvalue` |
| 2 RASSCF | nh3_str2 sa4: what holding costs, the energy above that saddle, eV | 0.163 | `rasscf/nh3_str2_631g_hexs114_held_sa4.json:energy` − `rasscf/nh3_str2_631g_hexs114_relaxed_sa4.json:stationary_point.energy`, in eV |
| 2 RASSCF | nh3_str2 sa4, relaxed, the minimum: the 1s's weight in the core | 0.999997 | `rasscf/nh3_str2_631g_hexs114_relaxed_sa4.json:descent.ground_1s_weight.core` |
| 2 RASSCF | nh3_str2 sa4, relaxed, the minimum: its energy above the held one's | -14.60069709 | `rasscf/nh3_str2_631g_hexs114_relaxed_sa4.json:descent.energy` − `rasscf/nh3_str2_631g_hexs114_held_sa4.json:energy` |
| 2 RASSCF | h2o sa4, held, where the route stops: energy | -55.92470342 | `rasscf/h2o_631g_hexs114_held_sa4.json:route_end.energy` |
| 2 RASSCF | h2o sa4, held, where the route stops: least eigenvalue | -0.0581942 | `rasscf/h2o_631g_hexs114_held_sa4.json:route_end.least_eigenvalue` |
| 2 RASSCF | h2o sa4, held: that saddle above the minimum | 0.0322953 | `rasscf/h2o_631g_hexs114_held_sa4.json:route_end.energy` − `rasscf/h2o_631g_hexs114_held_sa4.json:energy` |
| 2 RASSCF | h2o sa4 at OpenMolcas's orbitals: negative eigenvalues | 1 | `outside/h2o_hexs_sa4.json:rasscf.at_openmolcas_orbitals.negative_eigenvalues` |
| 2 RASSCF | largest miss of a held RASSCF root against OpenMolcas | +8.33e-09 | largest of `outside/h2o_ground.json:rasscf.route_end.miss.*`, `outside/h2o_hexs_sa4.json:rasscf.route_end.miss.*`, `outside/nh3_str2_ground.json:rasscf.route_end.miss.*`, `outside/nh3_str2_hexs_sa4.json:rasscf.route_end.miss.*` |
| 3 cost | h2o root 0: the RAS space's root less the projected one | +1.44e-05 | `cvs/h2o_631g_hexs114.json:roots.0.ras.difference` |
| 3 cost | h2o root 0: the CAS sector's root less the projected one | -0.00116 | `cvs/h2o_631g_hexs114.json:roots.0.cas.difference` |
| 3 cost | h2o root 1: the RAS space's root less the projected one | +7.6e-05 | `cvs/h2o_631g_hexs114.json:roots.1.ras.difference` |
| 3 cost | h2o root 1: the CAS sector's root less the projected one | -0.0027 | `cvs/h2o_631g_hexs114.json:roots.1.cas.difference` |
| 3 cost | h2o root 2: the RAS space's root less the projected one | +4.58e-05 | `cvs/h2o_631g_hexs114.json:roots.2.ras.difference` |
| 3 cost | h2o root 2: the CAS sector's root less the projected one | -0.000693 | `cvs/h2o_631g_hexs114.json:roots.2.cas.difference` |
| 3 cost | h2o root 3: the RAS space's root less the projected one | +0.000196 | `cvs/h2o_631g_hexs114.json:roots.3.ras.difference` |
| 3 cost | h2o root 3: the CAS sector's root less the projected one | -0.00257 | `cvs/h2o_631g_hexs114.json:roots.3.cas.difference` |
| 3 cost | nh3_str2 root 0: the RAS space's root less the projected one | +1.21e-05 | `cvs/nh3_str2_631g_hexs114.json:roots.0.ras.difference` |
| 3 cost | nh3_str2 root 0: the CAS sector's root less the projected one | -0.00057 | `cvs/nh3_str2_631g_hexs114.json:roots.0.cas.difference` |
| 3 cost | nh3_str2 root 1: the RAS space's root less the projected one | +8.93e-06 | `cvs/nh3_str2_631g_hexs114.json:roots.1.ras.difference` |
| 3 cost | nh3_str2 root 1: the CAS sector's root less the projected one | -0.000512 | `cvs/nh3_str2_631g_hexs114.json:roots.1.cas.difference` |
| 3 cost | nh3_str2 root 2: the RAS space's root less the projected one | +1.03e-05 | `cvs/nh3_str2_631g_hexs114.json:roots.2.ras.difference` |
| 3 cost | nh3_str2 root 2: the CAS sector's root less the projected one | -0.000288 | `cvs/nh3_str2_631g_hexs114.json:roots.2.cas.difference` |
| 3 cost | nh3_str2 root 3: the RAS space's root less the projected one | +2.62e-05 | `cvs/nh3_str2_631g_hexs114.json:roots.3.ras.difference` |
| 3 cost | nh3_str2 root 3: the CAS sector's root less the projected one | -0.00096 | `cvs/nh3_str2_631g_hexs114.json:roots.3.cas.difference` |
| 3 cost | h2o_dexs root 0: the RAS space's root less the projected one | +0.00461 | `cvs/h2o_631g_hexs114_dexs.json:roots.0.ras.difference` |
| 3 cost | h2o_dexs root 0: the CAS sector's root less the projected one | +0.00461 | `cvs/h2o_631g_hexs114_dexs.json:roots.0.cas.difference` |
| 3 cost | a HEXS root's cost, the largest, eV | 0.0053 | largest of `cvs/h2o_631g_hexs114.json:roots.*.ras.difference`, `cvs/nh3_str2_631g_hexs114.json:roots.*.ras.difference`, in eV |
| 3 cost | a HEXS root's nearest determinant taken out, hartree | 13.57798728 | least of `cvs/h2o_631g_hexs114.json:roots.*.ras.least_gap`, `cvs/nh3_str2_631g_hexs114.json:roots.*.ras.least_gap` |
| 3 cost | the DEXS root's cost, eV | 0.125 | `cvs/h2o_631g_hexs114_dexs.json:roots.0.ras.difference_ev` |
| 4 RASPT2 | h2o sa4 root 0: E2 keep − project | +0.000989 | `pt2/h2o_631g_hexs114_sa4.json:roots.0.keep_minus_project.none` |
| 4 RASPT2 | h2o sa4 root 1: E2 keep − project | +0.00132 | `pt2/h2o_631g_hexs114_sa4.json:roots.1.keep_minus_project.none` |
| 4 RASPT2 | h2o sa4 root 2: E2 keep − project | +0.000437 | `pt2/h2o_631g_hexs114_sa4.json:roots.2.keep_minus_project.none` |
| 4 RASPT2 | h2o sa4 root 3: E2 keep − project | +0.00123 | `pt2/h2o_631g_hexs114_sa4.json:roots.3.keep_minus_project.none` |
| 4 RASPT2 | nh3_str2 sa4 root 0: E2 keep − project | +0.000749 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.0.keep_minus_project.none` |
| 4 RASPT2 | nh3_str2 sa4 root 1: E2 keep − project | +0.000704 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.1.keep_minus_project.none` |
| 4 RASPT2 | nh3_str2 sa4 root 2: E2 keep − project | +0.0014 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.2.keep_minus_project.none` |
| 4 RASPT2 | nh3_str2 sa4 root 3: E2 keep − project | +0.00133 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.3.keep_minus_project.none` |
| 4 RASPT2 | refilling functions' denominators at the relaxed roots, lowest | -21.29439156 | least of `pt2/h2o_631g_hexs114_sa4.json:roots.*.variants.refill.denominators.*.lowest`, `pt2/nh3_str2_631g_hexs114_sa4.json:roots.*.variants.refill.denominators.*.lowest`, `pt2/h2o_631g_hexs114_ss.json:roots.*.variants.refill.denominators.*.lowest`, `pt2/nh3_str2_631g_hexs114_ss.json:roots.*.variants.refill.denominators.*.lowest` |
| 4 RASPT2 | refilling functions' denominators at the relaxed roots, highest | -12.45629376 | greatest of `pt2/h2o_631g_hexs114_sa4.json:roots.*.variants.refill.denominators.*.highest`, `pt2/nh3_str2_631g_hexs114_sa4.json:roots.*.variants.refill.denominators.*.highest`, `pt2/h2o_631g_hexs114_ss.json:roots.*.variants.refill.denominators.*.highest`, `pt2/nh3_str2_631g_hexs114_ss.json:roots.*.variants.refill.denominators.*.highest` |
| 4 RASPT2 | h2o ss, IPEA 0.25: least \|D\|, refill | +0.00254 | smallest of `pt2/h2o_631g_hexs114_ss.json:roots.0.variants.refill.solutions.ipea.least_denominator.*` |
| 4 RASPT2 | h2o ss, IPEA 0.25: least \|D\|, project | 0.79396 | smallest of `pt2/h2o_631g_hexs114_ss.json:roots.0.variants.project.solutions.ipea.least_denominator.*` |
| 4 RASPT2 | h2o sa4 root 1, IPEA 0.25: least \|D\|, refill | 0.0427308 | smallest of `pt2/h2o_631g_hexs114_sa4.json:roots.1.variants.refill.solutions.ipea.least_denominator.*` |
| 4 RASPT2 | h2o sa4 root 1, IPEA 0.25: least \|D\|, project | 0.910313 | smallest of `pt2/h2o_631g_hexs114_sa4.json:roots.1.variants.project.solutions.ipea.least_denominator.*` |
| 4 RASPT2 | h2o root 0 at the ground orbitals, IPEA 0.25: least \|D\|, refill | 0.0192956 | smallest of `pt2/h2o_631g_hexs114.json:roots.0.variants.refill.solutions.ipea.least_denominator.*` |
| 4 RASPT2 | h2o root 0 at the ground orbitals, IPEA 0.25: least \|D\|, project | 0.355365 | smallest of `pt2/h2o_631g_hexs114.json:roots.0.variants.project.solutions.ipea.least_denominator.*` |
| 4 RASPT2 | h2o ss, IPEA 0.25: E2 keep − project | +0.0015 | `pt2/h2o_631g_hexs114_ss.json:roots.0.keep_minus_project.ipea` |
| 4 RASPT2 | the hole-keeping functions' least \|D\|, unshifted, nh3_str2 sa4 | +0.0013 | smallest of `pt2/nh3_str2_631g_hexs114_sa4.json:roots.*.variants.project.denominators.*.least` |
| 4 RASPT2 | h2o root 0 at the ground orbitals, project: the norm² of Ψ1 | 1.29836 | `pt2/h2o_631g_hexs114.json:roots.0.variants.project.solutions.none.norm` |
| 4 RASPT2 | h2o root 1 at the ground orbitals, project: the norm² of Ψ1 | 5.71818 | `pt2/h2o_631g_hexs114.json:roots.1.variants.project.solutions.none.norm` |
| 4 RASPT2 | h2o root 2 at the ground orbitals, project: the norm² of Ψ1 | 17.75640094 | `pt2/h2o_631g_hexs114.json:roots.2.variants.project.solutions.none.norm` |
| 4 RASPT2 | h2o root 3 at the ground orbitals, project: the norm² of Ψ1 | 73.99553257 | `pt2/h2o_631g_hexs114.json:roots.3.variants.project.solutions.none.norm` |
| 4 RASPT2 | nh3_str2 root 0 at the ground orbitals, project: the norm² of Ψ1 | 0.128461 | `pt2/nh3_str2_631g_hexs114.json:roots.0.variants.project.solutions.none.norm` |
| 4 RASPT2 | nh3_str2 root 1 at the ground orbitals, project: the norm² of Ψ1 | 17.91011932 | `pt2/nh3_str2_631g_hexs114.json:roots.1.variants.project.solutions.none.norm` |
| 4 RASPT2 | nh3_str2 root 2 at the ground orbitals, project: the norm² of Ψ1 | 0.45062 | `pt2/nh3_str2_631g_hexs114.json:roots.2.variants.project.solutions.none.norm` |
| 4 RASPT2 | nh3_str2 root 3 at the ground orbitals, project: the norm² of Ψ1 | 2.00937 | `pt2/nh3_str2_631g_hexs114.json:roots.3.variants.project.solutions.none.norm` |
| 4 RASPT2 | E2 − OpenMolcas at the sa4 orbitals, keep, smallest | +9.32e-07 | smallest of `outside/h2o_hexs_sa4.json:pt2.*.cases.*.keep.miss`, `outside/nh3_str2_hexs_sa4.json:pt2.*.cases.*.keep.miss` |
| 4 RASPT2 | E2 − OpenMolcas at the sa4 orbitals, keep, largest | +7.16e-05 | largest of `outside/h2o_hexs_sa4.json:pt2.*.cases.*.keep.miss`, `outside/nh3_str2_hexs_sa4.json:pt2.*.cases.*.keep.miss` |
| 4 RASPT2 | E2 − OpenMolcas at the sa4 orbitals, keep, its VJTU–VJAI element × √2, smallest | +8.07e-12 | smallest of `outside/h2o_hexs_sa4.json:pt2.*.cases.*.keep_sgm.miss`, `outside/nh3_str2_hexs_sa4.json:pt2.*.cases.*.keep_sgm.miss` |
| 4 RASPT2 | E2 − OpenMolcas at the sa4 orbitals, keep, its VJTU–VJAI element × √2, largest | +1.83e-10 | largest of `outside/h2o_hexs_sa4.json:pt2.*.cases.*.keep_sgm.miss`, `outside/nh3_str2_hexs_sa4.json:pt2.*.cases.*.keep_sgm.miss` |
| 4 RASPT2 | E2 − OpenMolcas at the sa4 orbitals, project, smallest | +0.000643 | smallest of `outside/h2o_hexs_sa4.json:pt2.*.cases.*.project.miss`, `outside/nh3_str2_hexs_sa4.json:pt2.*.cases.*.project.miss` |
| 4 RASPT2 | E2 − OpenMolcas at the sa4 orbitals, project, largest | +0.0014 | largest of `outside/h2o_hexs_sa4.json:pt2.*.cases.*.project.miss`, `outside/nh3_str2_hexs_sa4.json:pt2.*.cases.*.project.miss` |
| 4 RASPT2 | E2 − OpenMolcas at the ground orbitals, keep × √2, largest | +1.21e-07 | largest of `outside/h2o_hexs_ci.json:pt2.*.cases.*.keep_sgm.miss`, `outside/nh3_str2_hexs_ci.json:pt2.*.cases.*.keep_sgm.miss` |
| 4 RASPT2 | a HEXS, DEXS or ground CI root − OpenMolcas, largest | +4.75e-09 | largest of `outside/h2o_ground.json:space.miss.*`, `outside/h2o_hexs_ci.json:space.miss.*`, `outside/nh3_str2_ground.json:space.miss.*`, `outside/nh3_str2_hexs_ci.json:space.miss.*`, `outside/h2o_dexs_ci.json:space.miss.*` |
| 4 RASPT2 | nh3_str2 sa4 root 0, over DF: E2 keep − OpenMolcas | +7.67e-06 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.0.variants.keep.solutions.none.corrected` − `outside/nh3_str2_hexs_sa4.json:pt2.0.cases.ipea0.openmolcas.e2_variational` |
| 4 RASPT2 | nh3_str2 sa4 root 1, over DF: E2 keep − OpenMolcas | +1.04e-05 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.1.variants.keep.solutions.none.corrected` − `outside/nh3_str2_hexs_sa4.json:pt2.1.cases.ipea0.openmolcas.e2_variational` |
| 4 RASPT2 | nh3_str2 sa4 root 2, over DF: E2 keep − OpenMolcas | +1.63e-05 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.2.variants.keep.solutions.none.corrected` − `outside/nh3_str2_hexs_sa4.json:pt2.2.cases.ipea0.openmolcas.e2_variational` |
| 4 RASPT2 | nh3_str2 sa4 root 3, over DF: E2 keep − OpenMolcas | +1.27e-05 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.3.variants.keep.solutions.none.corrected` − `outside/nh3_str2_hexs_sa4.json:pt2.3.cases.ipea0.openmolcas.e2_variational` |
| 4 XMS | h2o root 0: XMS keep − project | +0.00101 | `multistate/h2o_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.0` − `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.0` |
| 4 XMS | h2o root 1: XMS keep − project | +0.00138 | `multistate/h2o_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.1` − `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.1` |
| 4 XMS | h2o root 2: XMS keep − project | +0.00043 | `multistate/h2o_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.2` − `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.2` |
| 4 XMS | h2o root 3: XMS keep − project | +0.00123 | `multistate/h2o_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.3` − `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.3` |
| 4 XMS | h2o: XMS − OpenMolcas, keep, largest | +1.05e-08 | largest of `multistate/h2o_hexs_sa4_outside.json:variants.keep.miss.*` |
| 4 XMS | h2o: XMS − OpenMolcas, project, largest | +0.00122 | largest of `multistate/h2o_hexs_sa4_outside.json:variants.project.miss.*` |
| 4 XMS | h2o, project: the rotated states' least reference weight | 0.946672 | least of `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.states.*.reference_weight` |
| 4 XMS | h2o, project: the same at the imaginary shift 0.2 | 0.94836 | least of `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.imaginary.states.*.reference_weight` |
| 4 XMS | nh3_str2 root 0: XMS keep − project | +0.000789 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.0` − `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.0` |
| 4 XMS | nh3_str2 root 1: XMS keep − project | +0.000951 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.1` − `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.1` |
| 4 XMS | nh3_str2 root 2: XMS keep − project | +0.00133 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.2` − `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.2` |
| 4 XMS | nh3_str2 root 3: XMS keep − project | +0.00134 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.keep.forms.xms.shifts.none.energies.3` − `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.3` |
| 4 XMS | nh3_str2: XMS − OpenMolcas, keep, largest | +3.42e-09 | largest of `multistate/nh3_str2_hexs_sa4_outside.json:variants.keep.miss.*` |
| 4 XMS | nh3_str2: XMS − OpenMolcas, project, largest | +0.00134 | largest of `multistate/nh3_str2_hexs_sa4_outside.json:variants.project.miss.*` |
| 4 XMS | nh3_str2, project: the rotated states' least reference weight | 0.733435 | least of `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.states.*.reference_weight` |
| 4 XMS | nh3_str2, project: the same at the imaginary shift 0.2 | 0.954824 | least of `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.imaginary.states.*.reference_weight` |
| 5 K-edge | h2o sa4 root 0: reference, eV | 539.136 | `pt2/h2o_631g_hexs114_sa4.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | h2o sa4 root 0: RASPT2, project, eV | 538.168 | `pt2/h2o_631g_hexs114_sa4.json:roots.0.energy` + `pt2/h2o_631g_hexs114_sa4.json:roots.0.variants.project.solutions.none.corrected` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o sa4 root 0: XMS, project, eV | 538.040 | `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.0` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o sa4 root 1: reference, eV | 541.932 | `pt2/h2o_631g_hexs114_sa4.json:roots.1.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | h2o sa4 root 1: RASPT2, project, eV | 540.510 | `pt2/h2o_631g_hexs114_sa4.json:roots.1.energy` + `pt2/h2o_631g_hexs114_sa4.json:roots.1.variants.project.solutions.none.corrected` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o sa4 root 1: XMS, project, eV | 540.274 | `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.1` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o sa4 root 2: reference, eV | 551.819 | `pt2/h2o_631g_hexs114_sa4.json:roots.2.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | h2o sa4 root 2: RASPT2, project, eV | 551.380 | `pt2/h2o_631g_hexs114_sa4.json:roots.2.energy` + `pt2/h2o_631g_hexs114_sa4.json:roots.2.variants.project.solutions.none.corrected` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o sa4 root 2: XMS, project, eV | 551.189 | `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.2` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o sa4 root 3: reference, eV | 552.739 | `pt2/h2o_631g_hexs114_sa4.json:roots.3.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | h2o sa4 root 3: RASPT2, project, eV | 552.506 | `pt2/h2o_631g_hexs114_sa4.json:roots.3.energy` + `pt2/h2o_631g_hexs114_sa4.json:roots.3.variants.project.solutions.none.corrected` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o sa4 root 3: XMS, project, eV | 552.303 | `multistate/h2o_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.3` − `pt2/h2o_631g_hexs114_ground.json:roots.0.energy` − `pt2/h2o_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | h2o at OpenMolcas's sa4 orbitals, root 0: f | 0.0403035 | `outside/h2o_hexs_sa4.json:dipoles.sticks.0.oscillator_strength` |
| 5 K-edge | h2o at OpenMolcas's sa4 orbitals, root 1: f | 0.0548485 | `outside/h2o_hexs_sa4.json:dipoles.sticks.1.oscillator_strength` |
| 5 K-edge | h2o at OpenMolcas's sa4 orbitals, root 2: f | +0.00456 | `outside/h2o_hexs_sa4.json:dipoles.sticks.2.oscillator_strength` |
| 5 K-edge | h2o at OpenMolcas's sa4 orbitals, root 3: f | +0.00115 | `outside/h2o_hexs_sa4.json:dipoles.sticks.3.oscillator_strength` |
| 5 K-edge | h2o at the ground orbitals, root 0: eV | 549.367 | `dipoles/h2o_631g_hexs114.json:sticks.0.excitation_ev` |
| 5 K-edge | h2o at the ground orbitals, root 0: f | 0.0991983 | `dipoles/h2o_631g_hexs114.json:sticks.0.oscillator_strength` |
| 5 K-edge | h2o at the ground orbitals, root 1: eV | 549.574 | `dipoles/h2o_631g_hexs114.json:sticks.1.excitation_ev` |
| 5 K-edge | h2o at the ground orbitals, root 1: f | 0.0731795 | `dipoles/h2o_631g_hexs114.json:sticks.1.oscillator_strength` |
| 5 K-edge | h2o at the ground orbitals, root 2: eV | 571.075 | `dipoles/h2o_631g_hexs114.json:sticks.2.excitation_ev` |
| 5 K-edge | h2o at the ground orbitals, root 2: f | +0.00064 | `dipoles/h2o_631g_hexs114.json:sticks.2.oscillator_strength` |
| 5 K-edge | h2o at the ground orbitals, root 3: eV | 572.458 | `dipoles/h2o_631g_hexs114.json:sticks.3.excitation_ev` |
| 5 K-edge | h2o at the ground orbitals, root 3: f | +1.21e-06 | `dipoles/h2o_631g_hexs114.json:sticks.3.oscillator_strength` |
| 5 K-edge | h2o at the ground orbitals: \|⟨0\|I⟩\|, largest | +0.000978 | largest of `dipoles/h2o_631g_hexs114.json:sticks.*.overlap` |
| 5 K-edge | nh3_str2 sa4 root 0: reference, eV | 401.456 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | nh3_str2 sa4 root 0: RASPT2, project, eV | 400.719 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.0.energy` + `pt2/nh3_str2_631g_hexs114_sa4.json:roots.0.variants.project.solutions.none.corrected` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 sa4 root 0: XMS, project, eV | 400.576 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.0` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 sa4 root 1: reference, eV | 403.384 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.1.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | nh3_str2 sa4 root 1: RASPT2, project, eV | 402.802 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.1.energy` + `pt2/nh3_str2_631g_hexs114_sa4.json:roots.1.variants.project.solutions.none.corrected` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 sa4 root 1: XMS, project, eV | 402.680 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.1` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 sa4 root 2: reference, eV | 405.935 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.2.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | nh3_str2 sa4 root 2: RASPT2, project, eV | 405.664 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.2.energy` + `pt2/nh3_str2_631g_hexs114_sa4.json:roots.2.variants.project.solutions.none.corrected` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 sa4 root 2: XMS, project, eV | 405.587 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.2` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 sa4 root 3: reference, eV | 406.236 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.3.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy`, in eV |
| 5 K-edge | nh3_str2 sa4 root 3: RASPT2, project, eV | 405.957 | `pt2/nh3_str2_631g_hexs114_sa4.json:roots.3.energy` + `pt2/nh3_str2_631g_hexs114_sa4.json:roots.3.variants.project.solutions.none.corrected` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 sa4 root 3: XMS, project, eV | 405.885 | `multistate/nh3_str2_631g_hexs114_sa4.json:variants.project.forms.xms.shifts.none.energies.3` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.energy` − `pt2/nh3_str2_631g_hexs114_ground.json:roots.0.variants.keep.solutions.none.corrected`, in eV |
| 5 K-edge | nh3_str2 at OpenMolcas's sa4 orbitals, root 0: f | 0.0511346 | `outside/nh3_str2_hexs_sa4.json:dipoles.sticks.0.oscillator_strength` |
| 5 K-edge | nh3_str2 at OpenMolcas's sa4 orbitals, root 1: f | 0.0554807 | `outside/nh3_str2_hexs_sa4.json:dipoles.sticks.1.oscillator_strength` |
| 5 K-edge | nh3_str2 at OpenMolcas's sa4 orbitals, root 2: f | +0.00133 | `outside/nh3_str2_hexs_sa4.json:dipoles.sticks.2.oscillator_strength` |
| 5 K-edge | nh3_str2 at OpenMolcas's sa4 orbitals, root 3: f | +0.000788 | `outside/nh3_str2_hexs_sa4.json:dipoles.sticks.3.oscillator_strength` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 0: eV | 404.705 | `dipoles/nh3_str2_631g_hexs114.json:sticks.0.excitation_ev` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 0: f | 0.0426362 | `dipoles/nh3_str2_631g_hexs114.json:sticks.0.oscillator_strength` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 1: eV | 407.330 | `dipoles/nh3_str2_631g_hexs114.json:sticks.1.excitation_ev` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 1: f | 0.0512009 | `dipoles/nh3_str2_631g_hexs114.json:sticks.1.oscillator_strength` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 2: eV | 410.451 | `dipoles/nh3_str2_631g_hexs114.json:sticks.2.excitation_ev` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 2: f | +0.000232 | `dipoles/nh3_str2_631g_hexs114.json:sticks.2.oscillator_strength` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 3: eV | 411.377 | `dipoles/nh3_str2_631g_hexs114.json:sticks.3.excitation_ev` |
| 5 K-edge | nh3_str2 at the ground orbitals, root 3: f | +0.000403 | `dipoles/nh3_str2_631g_hexs114.json:sticks.3.oscillator_strength` |
| 5 K-edge | nh3_str2 at the ground orbitals: \|⟨0\|I⟩\|, largest | +0.000342 | largest of `dipoles/nh3_str2_631g_hexs114.json:sticks.*.overlap` |
| 5 K-edge | f − OpenMolcas's RASSI, largest | +3.89e-10 | largest of `outside/h2o_hexs_sa4.json:dipoles.sticks.*.f_miss`, `outside/nh3_str2_hexs_sa4.json:dipoles.sticks.*.f_miss` |
| goldens | h2o: the ground partner | -76.03707409 | `goldens/goldens.json:cases.h2o_631g_hexs114_ground.energies.0` |
| goldens | h2o: the lowest HEXS root there | -55.84820936 | `goldens/goldens.json:cases.h2o_631g_hexs114.energies.0` |
| goldens | h2o ss: E2 | -0.0905513 | `goldens/goldens.json:cases.h2o_631g_hexs114_ss_pt2.roots.0.energies.none.total` |
| goldens | h2o sa4 root 1: E2 | -0.128503 | `goldens/goldens.json:cases.h2o_631g_hexs114_sa4_pt2.roots.1.energies.none.total` |
| goldens | h2o sa4: XMS root 0 | -56.34070488 | `goldens/goldens.json:cases.h2o_631g_hexs114_sa4_xms.xms.shifts.none.energies.0` |
| goldens | nh3_str2: the ground partner | -56.03444813 | `goldens/goldens.json:cases.nh3_str2_631g_hexs114_ground.energies.0` |
| goldens | nh3_str2: the lowest HEXS root there | -41.16179712 | `goldens/goldens.json:cases.nh3_str2_631g_hexs114.energies.0` |
| goldens | nh3_str2 ss: E2 | -0.0933268 | `goldens/goldens.json:cases.nh3_str2_631g_hexs114_ss_pt2.roots.0.energies.none.total` |
| goldens | nh3_str2 sa4 root 1: E2 | -0.0961678 | `goldens/goldens.json:cases.nh3_str2_631g_hexs114_sa4_pt2.roots.1.energies.none.total` |
| goldens | nh3_str2 sa4: XMS root 0 | -41.3883382 | `goldens/goldens.json:cases.nh3_str2_631g_hexs114_sa4_xms.xms.shifts.none.energies.0` |
| goldens | a reference's, XMS's or a dipole's number − its results/ | 0 | largest of `goldens/goldens.json:cases.h2o_631g_hexs114_ground.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114_dexs.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114_ss.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114_sa4.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_ground.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_ss.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_sa4.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114_sa4_xms.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114_dipoles.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_sa4_xms.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_dipoles.source_miss.*` |
| goldens | an E2 − results/pt2's, every root and shift | 0 | largest of `goldens/goldens.json:cases.h2o_631g_hexs114_ground_pt2.roots.*.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114_ss_pt2.roots.*.source_miss.*`, `goldens/goldens.json:cases.h2o_631g_hexs114_sa4_pt2.roots.*.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_ground_pt2.roots.*.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_ss_pt2.roots.*.source_miss.*`, `goldens/goldens.json:cases.nh3_str2_631g_hexs114_sa4_pt2.roots.*.source_miss.*` |

### The goldens

**They moved into the tree** (#6029): the arrays are
`mcscf/gpu/tests/data/caspt2/hexs/` and their generator, this directory's
`goldens.py` before, `tools/emit/hexs_reference.py`, which adds each
minimum's uniqueness verdict; the data README's "`caspt2/`", "The
core-excited cases", is their record. OpenMolcas's numbers are copied to
`tests/data/caspt2_outside/` (`hexs_energies.json`). `results/goldens/`
keeps `goldens.json`, the manifest the rows above read: each case's spec,
energies, gates and struck labels at the choices above, every number with
a source in `results/` equal to it, not close. Its IPEA 0.25 numbers are at
the metric cut before #6637, which made the oracle's OpenMolcas's: the
tree's `hexs.json` has them at the new cut, an energy up to 5.9e-4 hartree
away, and every other number within 1e-8.

| Case | What |
|---|---|
| `<mol>_631g_hexs114_ground`, `<mol>_631g_hexs114`, `_ss`, `_sa4`, water's `_dexs` | The references: `h1`, `b`, `mo`, `ci` and `ci_ras` |
| `_ss_pt2`, `_sa4_pt2` | RASPT2, `"project"`, no shift, both shifts and IPEA: the arrays of one root (0 and 1), every root's energies |
| `_ground_pt2` | The ground partner's RASPT2 energies, in the manifest alone |
| `_sa4_xms` | XMS over the four roots |
| `_dipoles` | The transition dm1s, overlaps and dipoles at the ground partner's orbitals |

### The port

One issue each, in order; #5697 to #5701 are RASPT2's own.

| | Issue | What | Waits for |
|---|---|---|---|
| 1 | #6028 | `fb-ci`: `min_holes` in the blocks, the extended space's downward reach | |
| 2 | #6030 | `fb_mcscf::ras`: the spec, its refusals, a held RAS1 | 1, 5 |
| 3 | #6031 | `fb_mcscf::caspt2` over a core-excited reference | 1, 2, 5, #5700 |
| 4 | #6032 | `fb-steps`: the keys and the transition dipoles | 1, 2, 5, #5701 |
| 5 | #6029 | The goldens and their generator | 6, #5698 |
| 6 | #6027 | The design text and its rules rows | #5697 |

## What `ras/rassi` needs

The dipoles between a ground RASSCF and a core-excited RASSCF, each at its
own orbitals, are RASSI's. No issue is filed for it. A prototype beside this
one would read:

- `dipoles.py`. `transition` refuses two states whose active orbitals or
  core space differ, by name; that refusal is where RASSI starts, and at
  equal orbitals it has to give `transition`'s numbers.
- `rdm.trans_rdms` (#5777): the transition densities between two spaces of
  different limits, at the least reach that is exact.
- `outside/`'s RASSI inputs (#5774), the template for its outside numbers:
  they are at shared orbitals, so the new ones differ in the `JOBIPH` files
  they read.

It would have to add:

- **Biorthogonal orbitals and the CI transformation that goes with them.**
  The two sets are made biorthogonal and each CI vector counter-rotated.
  Within a RAS subspace the vector stays in its space. A rotation between
  subspaces leaves it, so the transformation has to be block by block or
  run over a larger space. At held orbitals the 1s is the same in both sets,
  which leaves RAS2 alone to transform here.
- **State sets from separate RASSCFs**: several files of states, the
  overlap and H between all of them, and the generalized eigenproblem,
  since states of different orbitals are neither orthogonal nor
  uncoupled.
- **Spin-orbit coupling** between core-hole states of different spin: one-
  electron spin-orbit integrals, which nothing here has, and transition spin
  densities. A 2p edge needs it; the 1s edges here do not.
