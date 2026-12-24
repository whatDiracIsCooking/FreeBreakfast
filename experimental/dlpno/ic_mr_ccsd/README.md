# dlpno/ic_mr_ccsd — local internally contracted multireference CCSD, on the host

Milestone 127's prototype: the energy of one singlet over a CASSCF
reference, the reference's CI vector relaxed, in plain Rust over `../ccsd`
(`fb-dlpno-ccsd`) and `../mp2` (`fb-dlpno-mp2`). `../README.md`, "What a
multireference adds", is the method's digest. In progress.

**Decided.** The method is the icMRCCSD
[`../../ic_mr_ccsd`](../../ic_mr_ccsd/README.md) recommends (its
`note/ic_mr_ccsd.md` and `note/verdict.md`), with one difference: the terms
with no active label are complete closed-shell CCSD, not cut at the second
commutator. That closed-shell part is `../ccsd`'s own code; the terms with an
active label are made dense, from generated term lists, for the LMOs near the
active space alone. At most four active orbitals, frozen core, cc-pVDZ-JKFIT.
Out: open shells, several states, triples, gradients.

No local icMRCCSD program or number was found, so the gates are (1) zero
thresholds equal the dense method over the same fitting set, (2) the residual
in complete spaces equals the dense one at random inputs, and (3) the
truncated active part equals the complete one, projected.

A cargo package of its own outside the workspace (`fb-dlpno-ic-mr-ccsd`), so
neither gate builds it: no GPU, no kernel library, no CMake target.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files, this package's and its neighbours';
they need no Python.

## The modules

`src/lib.rs` declares every module of the milestone, each a file with one
line until its issue lands; then it has its own code, its test and its
`notes/<module>.md`.

| Module | What | Checked by | Issue |
|---|---|---|---|
| `thresholds` | `MrThresholds`: ccsd's thresholds, the region's and the metric's, the defaults and `zero()` | `tests/thresholds.rs` | #6310 |
| `goldens` | the DF-CASSCF orbitals and CI vectors of nine cases (`reference/data/README.md`), and their reader | `tests/goldens.rs`: shapes, orthonormality; the generator's `--check` | #6312 |
| `plan` | the generated equations as data, and their reader | the generator's own `--check` against `contracted.py` | #6313 |
| `execute` | the plan run over dense tensors, under a memory cap | committed arrays at random tensors; capped against whole | #6316, #6320 |
| `active` | the active density matrices to rank 5, an operator on the CI vector and its right root | `rdm.py`'s and `terms/heff.py`'s arrays | #6315 |
| `basis` | the metric, its cut, and the maps to and from orthogonal amplitudes | `metric.py`'s blocks and kept counts | #6318 |
| `reference` | the local orbitals of a CASSCF and the closed-shell part of the energy | the reference energy; the dense closed-shell CCSD | #6319 |
| `region` | the LMOs near the active space, one virtual space for them, and their integrals | the dense integrals, rotated; a direct fit | #6321 |
| `first_order` | each LMO's pair energy with the active space, and the region it chooses | the dense first-order energies; nesting | #6322 |
| `spaces` | the natural orbitals of every class with a virtual label | the dense densities; orthonormality, nesting | #6324 |
| `residual` | the closed-shell and the active part together, in the natural orbitals | the dense residual; the complete one, projected | #6325 |
| `effective` | the energy and the effective Hamiltonian of the CAS | the dense ones at random amplitudes | #6323 |
| `solve` | the amplitudes and the relaxed CI vector | the dense energies and kept counts | #6326 |
| `energy` | the pipeline end to end | the dense method at zero thresholds; `dlpno_ccsd` with no active space | #6327 |

The dense method they are held to is `reference/closed.py` and
`reference/dense.py` (#6317), over `../../ic_mr_ccsd`; `notes/method.md` says
which equations it solves, how far they were checked, and its energies.

## The thresholds

`thresholds::MrThresholds::default()`; the ones not listed are ccsd's (its
README, "The thresholds").

| Threshold | Default | What it cuts |
|---|---|---|
| `ccsd.mp2.t_cut_pno` | 1e-7 | every natural-orbital space, by occupation (ccsd's own default is 3.33e-7) |
| `ccsd.singles_pno_scale` | 0.03 | the one-virtual spaces V(i), V(A) and V(ij), × `t_cut_pno` |
| `t_cut_active` | 1e-4 Eh | an LMO whose first-order pair energy with the active space is below it stays out of the region |
| `eta` | 1e-4 | the metric's cut: a function is kept over 2η, absolute, over the shifted doubles |

`zero()` sets every local cutoff to 0. It keeps the scales, `s_cut` and
`eta`: the metric's cut is part of the method, not a local truncation.

## Accuracy

Not measured yet (#6328).

## Curves

Not measured yet (#6329).

## Scaling

Not measured yet (#6330).

## Conventions

mp2's and ccsd's (their READMEs, "Conventions"): atomic units, column-major
arrays, the tree's AO order, Mulliken integrals `(pq|rs)`. i, j are LMOs, t,
u, v, w active orbitals, r, s virtual ones; the classes are named as
`../../ic_mr_ccsd` names them.

## Dependencies

`Cargo.toml` fixes the whole milestone's set, so a later module edits neither
it nor `Cargo.lock`. It is ccsd's, with `fb-host-scf` for the generalised
Fock matrix and `flate2` for the gzipped plan. None links `wwr-sys` or a
kernel library.
