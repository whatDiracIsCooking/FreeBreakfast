# `hexs/`: the core-hole projection of a RAS wavefunction, a host prototype

HEXS keeps the determinants of a RAS space that have a hole in RAS1, the
core-valence separation as OpenMolcas's `HEXS` and `DEXS` build it
(milestone 114). The spec gains one key, `min_holes`, a lower limit on
RAS1's holes: 1 is HEXS, 2 is DEXS, 0 is the plain RAS space. The working
spec, with the open questions and the issue that answers each, is
[`note/hexs.md`](note/hexs.md).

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

One row per module of the milestone. Each module's issue fills its own row.

| Module | Issue | What |
|--------|-------|------|
| [`note/hexs.md`](note/hexs.md) | #5775 | The working spec: the definition, the cases, and the open questions with the issue that answers each. |
| [`space.py`](space.py) | #5775 | The space and its CI. `HexsSpace(norb, nelec, ras, max_holes, max_electrons, min_holes=0)` is `rasci_reference.RasSpace` with the blocks under the lower limit taken out, the same string sets and block order, `RasSpace` exactly at 0; it raises on each spec the note refuses. `HexsFCI` is `rasci_reference.RasFCI` over it. `dense(h1, eri, norb, nelec, spec)` is the oracle: H over the whole CAS sector element by element, the kept rows and columns diagonalized. `test_space.py`, 16 checks with no molecule: the four lowest singlets against the oracle's at seeded random integrals over four specs (largest miss 1.8e-14), the dimensions against a determinant count, the refusals. |
| [`states.py`](states.py) | #5776 | The seven references every later module reads, over one set of orbitals a molecule: the ground partner's minimum with the 1s held, and at its orbitals the HEXS roots, water's DEXS root and the CAS control. See "`states.py`" below. `test_states.py` checks the embedding, the energies, the minimum, the core holes, the 1s and the control. |
| [`rdm.py`](rdm.py) | #5777 | The RDMs RASPT2 and the dipoles read, and how far the extended space must reach under a lower limit. `rdm.Space` is `raspt2.rdm.Space` over a `HexsSpace` with a reach `(up, down)`: every intermediate is projected onto `min_holes − down ≤ h ≤ max_holes + up`, `e ≤ max_electrons + up`. `space.rdms(c, f, reach)` and `space.trans_rdms(b, c, reach, f=None, bra=None)` give dm1, dm2, dm3, dm2f, dm3f and dm4f in `docs/caspt2.md`'s layouts; `bra` is b's `Space` where it is not c's, and the reach is counted from c's limits. **The rule**, for a product of k generators, a whole f counted as one and the block-diagonal f′ as none: the upward reach is ⌊k/2⌋. The downward reach is ⌊k/2⌋ too when bra and ket are in one space, and **k − 1 when the bra is in the ground space**, whose missing lower limit bounds nothing from the left. A reach stops at `min_holes` downward and at the most holes and electrons the orbitals take upward. `rdm.least(name, space, ground_bra, block)` returns it. (up, down) before those stops: dm1 (0, 0) both ways; dm2 and dm2f (1, 1) both ways; dm3 and dm3f (1, 1), from a ground bra (1, 2); dm4f (2, 2), from a ground bra (2, 3); with f′, dm2f (0, 0), dm3f (1, 1), dm4f (1, 1), from a ground bra (1, 2). **So at `min_holes = 1` the downward reach is 1 for everything but dm1 (and dm2f with f′), and the two kinds of density do not differ; from `min_holes = 2` they do.** The transition dm1 of a dipole needs (0, 0): it has no intermediate. Its bra is no intermediate either and need not lie in the ket's extended space; code that holds both vectors in one space must hold the ground space for the bra's sake. **Measured** at seeded random vectors and a seeded f, six electrons (`results/rdm/reach.json`: every density at every reach, largest absolute miss): `[1, 4, 0]` at `min_holes, max_holes` (1, 1) and (2, 2), `[2, 3, 1]` at (1, 2) and `max_electrons = 1`, and `[2, 3, 1]` at (3, 3), added because only there does no downward reach stop at 0 holes. At its least reach every density is within 2.7e-15 of the whole-sector product; at every reach not at or above it, in either direction, the miss is at least 5.2e-2, so each pair is the one least, not one of several. At (2, 2) the upward least is 0, one orbital holding no third hole, and no step is below it. **The dimensions** (`results/rdm/dimensions.json`, each spin filling RAS1 and half of RAS2): the extended space at down = `min_holes` *is* the unprojected RAS space at the same upward reach, so HEXS saves the CI vector and nothing in the intermediates: `[2, 4, 8]` at 1 hole and 1 electron, 1760 against 2180 determinants, and 31800 at (1, 1) both ways. DEXS at (1, 1) saves little: `[2, 4, 8]` at 2 and 2, 171508 against 175080. `test_rdm.py`: 49 checks, the counts against a filter of every determinant and `min_holes = 0` against `raspt2.rdm` bit for bit among them. |
| [`rasscf.py`](rasscf.py) | #5778 | The HEXS RASSCF, state-specific (`ss`) and over the four roots (`sa4`), with the 1s held or relaxed, by `rasscf_reference`'s gradient, relaxed Hessian, route and guard. **The 1s is held.** None of its pairs is redundant under exactly one hole; relaxed, the energy's minimum has the 1s doubly occupied in the core and the hole in an orbital of 2s and 3s functions, 14.6 to 19.5 hartree lower, and the point that keeps the hole is a saddle of index 4. Held, all four are minima with the 1s intact; water's `sa4` needed `descend`, the trust-region Newton, to leave a symmetric saddle. The argument and the numbers are in the note, "The RASSCF: the 1s is held". `results/rasscf/<molecule>_<route>_<weighting>.json` has each route's row, a relaxed one with its `descent` and its `stationary_point`; `<molecule>_pairs.json` the gradient's check and each block of pairs. `test_rasscf.py`: 13 checks, the gradient within 6.6e-7 of the CI-relaxed energy's central difference at seeded orbitals (bar 1e-6) among them. |
| [`cvs.py`](cvs.py) | #5779 | What the projection costs: each projected root against every singlet of H, by full diagonalization, over the unprojected RAS space and over the CAS sector, with the overlap, the spread of its weight and the second-order estimate over the determinants taken out. **A HEXS root lies below the state of the RAS space it approximates by at most 2.0e-4 hartree (0.005 eV)**, the DEXS root by 4.6e-3 (0.125 eV); see "What the projection costs" below. `test_cvs.py`, 12 checks: the projector identity (1.8e-13) and P H P's roots (1.3e-13), completeness, the matched roots against the control's cached sector, the committed files. |
| [`dipoles.py`](dipoles.py) | #5780 | Transition dipoles over one set of orbitals. `transition(bra, ket, i, j, origin)` is ⟨I\|μ\|J⟩, the active part by `rdm.trans_rdms`' dm1 at its reach (0, 0), the core and nuclear part weighted by ⟨I\|J⟩; `spectrum(ground, roots)` adds the excitation energies and f = (2/3) ΔE \|μ\|². Two states whose active orbitals or core space differ are refused by name: that is RASSI. **The overlap is not zero**: the ground root and a HEXS root are eigenvectors of two different projected H, the HEXS space inside the ground one, and they overlap by up to 1.0e-3 (water) and 3.4e-4 (ammonia). A dipole without the ⟨I\|J⟩ term moves with the origin; about the centre of nuclear charge it reads water's fourth stick as 2.1e-3 a.u. against 2.9e-4. **Water's K-edge** at the ground partner's orbitals (`results/dipoles/h2o_631g_hexs114.json`): 549.37 eV, f 9.92e-02; 549.57 eV, f 7.32e-02; 571.08 eV, f 6.40e-04; 572.46 eV, f 1.21e-06. `test_dipoles.py`, 7 checks: each dipole against the operator applied in determinants (2.8e-17), swapped (5.6e-17) and about another origin (6.3e-15), the ground state's own against PySCF's (2.4e-15), and the refusals. |
| `pt2.py` | #5781 | *To be filled by #5781*: RASPT2 over a HEXS reference, the core-refilling functions kept or projected. |
| `multistate.py` | #5782 | *To be filled by #5782*: XMS over the core-excited roots. |
| `outside/`, `outside.py` | #5774, #5783 | *To be filled by #5783*: OpenMolcas's numbers (`outside/`, #5774) and the comparison. |
| the verdict | #5784 | *To be filled by #5784*: the answers, the proposed design text and the goldens. |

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
