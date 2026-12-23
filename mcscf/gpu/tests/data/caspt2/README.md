# `caspt2/`: the CASPT2 oracle's references

The closed-shell CASPT2 references `fb_mcscf::caspt2`'s tests read
([`docs/caspt2.md`](../../../../../docs/caspt2.md), "The bars"), written by
`tools/emit/caspt2_reference.py` and never hand-edited:

```bash
OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/caspt2_reference.py
```

`--only <case> --out <dir>` writes one case elsewhere (never here);
`tests/pytest/test_caspt2_reference.py` holds the files to this README and
reruns `h2o_631g_cas22_casscf` against them.

## The oracle

Nothing here comes from an RDM or a class formula. A reference (h, the
fitted B, the active CI vector) is laid out in determinants: every alpha
and beta string over the correlated orbitals with at most two core holes
and two virtual electrons, E_pq the sum of each spin's string excitation,
H|0⟩ the two-body H applied in that basis. Each class's functions
Ω|0⟩ = E_pq E_rs |0⟩ (below) are built as vectors there and projected off
the CAS space; then S = ⟨Ω_P|Ω_Q⟩, H0 = ⟨Ω_P|F̂|Ω_Q⟩ with
F̂ = Σ_pq f_pq E_pq, and b = ⟨Ω_P|H|0⟩ are inner products of them.

**Each class is solved** block by block (a block is a connected set of
its functions, one external tuple): the metric cut at PC-NEVPT2's floor,
max(1e-13, 100 ε √d) of the block's largest eigenvalue, H0 − E0 S
diagonalized in the kept range, its eigenvalues the denominators D. The
**uncoupled** class energy is −Σ y²/D over that basis. The **coupled**
total solves every class at once in those bases, couplings included, by a
dense LAPACK solve up to 6000 amplitudes (every case here) and MINRES to
a relative residual of 1e-13 past it, the residual measured and gated. The shifts and their corrections are `docs/caspt2.md`'s
("The shifts", "IPEA"): real D + ε, corrected E − ε⟨Ψ1|Ψ1⟩; imaginary
D + ε²/D, corrected E − ε² Σ y²/D; IPEA H0_PP += ½ ε s_P S_PP on the raw
diagonal before the class solve, s_P summed over the function's active
labels, 2 − γ_tt for each label created into and γ_tt for each
annihilated from. Each case has one nonzero value of each:
`shifts` in the manifest, real 0.2, imaginary 0.2, IPEA 0.25.

## Orbitals and conventions

Orbitals are core, active, virtual, the frozen core the lowest core
columns. **Every array is in the oracle's orbitals**: the case's
orbitals with the core and the virtuals rotated to the eigenvectors of the
generalized Fock f = h + Σ_rs D_rs [(pq|rs) − ½(ps|rq)] in each block,
ascending (the whole core, frozen orbitals among them, before the lowest
are frozen); the active orbitals and the CI as the case gives them.
E0 = Σ_pq f_pq D_pq. The arrays depend on those orbitals' phases, the
energies do not, so a test reads h1, b and ci from here rather than
rebuilding them.

## The classes and their labels

Each class's functions are indexed by a label tuple, row-major in the
order given, i, j over the correlated core, r, s over the virtuals and
t, u, v over the active orbitals, each counted from its block's first
orbital (`labels` in the manifest gives each case's shape). Every label
is a function, coincident ones included (E_ri E_sj and E_sj E_ri are one
function at two labels): the cut drops the dependence.

| Class | OpenMolcas | Function | Labels |
|---|---|---|---|
| Sijrs | H | E_ri E_sj | (i, j, r, s) |
| Sijr | E | E_ti E_rj | (i, j, r, t) |
| Srsi | G | E_ri E_st | (r, s, i, t) |
| Srs | F | E_rt E_su | (r, s, t, u) |
| Sij | B | E_ti E_uj | (i, j, t, u) |
| Sir | D | E_ri E_tu (k = 0), E_ti E_ru (k = 1) | (i, r, k, t, u) |
| Sr | C | E_rt E_uv | (r, t, u, v) |
| Si | A | E_ti E_uv | (i, t, u, v) |

E_pq E_rs applies E_rs first. Only these pairs share a Fock block; H0
between any other two classes, and S between any two, is zero (a gate):

| Fock block | Class pairs |
|---|---|
| f_it | Si–Sij, Sr–Sir, Sir–Sijr, Srs–Srsi, Srsi–Sijrs |
| f_ta | Sr–Srs, Si–Sir, Sir–Srsi, Sij–Sijr, Sijr–Sijrs |
| f_ia | Si–Sijr, Sr–Srsi, Sir–Sijrs |

## Cases

Closed-shell singlets over the tree's `data/basis` JSON and
`data/aux_basis/cc-pVDZ-JKFIT.json`, every two-electron quantity over the
DF-RHF's fit. Water is `scf_reference.py`'s `WATER` (bohr, C2v), in the
manifest's `geometry_bohr`.

| case | basis | orbitals and CI | ncore (frozen) | CAS | nvirt | naux |
|---|---|---|---:|---|---:|---:|
| `h2o_631g_cas00_rhf` | 6-31G | DF-RHF, the determinant | 5 | (0, 0) | 8 | 116 |
| `h2o_631g_cas22_casscf` | 6-31G | DF-CASSCF, its CASCI vector | 4 | (2, 2) | 7 | 116 |
| `h2o_631g_cas22_random` | 6-31G | DF-CASSCF's rotated, its CI perturbed | 4 | (2, 2) | 7 | 116 |
| `h2o_631g_cas44_casscf` | 6-31G | DF-CASSCF, its CASCI vector | 3 | (4, 4) | 6 | 116 |
| `h2o_631g_cas44_random` | 6-31G | DF-CASSCF's rotated, its CI perturbed | 3 | (4, 4) | 6 | 116 |
| `h2o_631g_cas44_casci` | 6-31G | DF-RHF, its CASCI vector | 3 | (4, 4) | 6 | 116 |
| `h2o_631g_cas44_casscf_fc` | 6-31G | `h2o_631g_cas44_casscf`'s, its O 1s frozen | 3 (1) | (4, 4) | 6 | 116 |

A CASCI vector is the lowest root over the orbitals, refined to
|H c − E c| < 1e-9. A **random** case is non-stationary, so f_ia is
nonzero: the DF-CASSCF's orbitals times exp(K), K antisymmetric from
uniform entries in ±0.01 (seed 4700), and the DF-CASSCF's CI vector
plus 0.1 times a random unit combination of the CI space's singlets (the
null space of S², same generator), normalized. A random singlet alone
sits far above the ground state, where the coupled equation nears a pole
and the invariance gate missed by 9e-9 at CAS(4,4). The frozen
case shares its twin's orbitals, CI and integrals and writes no h1, b or
ci (`inputs_of` in the manifest).

## Files

Each `<case>/<array>.npy` is `<f8`, Fortran order past one index, as
`nevpt2/`'s are. n = n_mo, the label shapes the manifest's.

| Array | Shape | Contents |
|---|---|---|
| `h1` | n × n | the core Hamiltonian in the MO basis |
| `b` | n_aux × n × n | B, (pq\|rs) = Σ_Q B[Q,p,q] B[Q,r,s] |
| `ci` | n_α × n_β strings | the CI vector, PySCF's string order |
| `fock` | n × n | f, its core and virtual blocks diagonal |
| `rhs_<class>` | the labels | b = ⟨Ω\|H\|0⟩, raw (non-orthogonal) |
| `metric_<class>`, `h0_<class>` | d × d | S and ⟨Ω\|F̂\|Ω⟩ (not less E0) over the active labels at the first external tuple of distinct indices (i, j = 0, 1; r, s = 0, 1; one index of a kind 0), d their count, Sir's k outermost |
| `probe_<class>` | the labels | seeded uniform amplitudes in ±1 (seed 4701) |
| `sigma_<P>_<Q>` | P's labels | H0_PQ probe_Q, raw, for each coupled pair both ways |

A class with no function (CAS(0,0)'s seven) writes its empty `rhs` alone.
A σ in an orthonormal basis U (Ω_orth = Ω U) is `Uᵀ sigma` taken from
probe amplitudes t_Q = U_Qᵀ S_Q probe_Q, the probe's projection onto the
kept range.

`caspt2_cases.json` records per case its space, each class's function
count and label shape, E_ref, E0, and per `none`, `real`, `imaginary` and
`ipea`: each class's uncoupled energy and its shift-corrected one, the
coupled total and its corrected one, ⟨Ψ1|Ψ1⟩ and each class's kept count;
the least |D| of each class; and the gates' measured misses below.

## The gates

Run on every case, each a bar the generator asserts (`tolerances`):

| Check | Bar | Why |
|---|---|---|
| `reference_energy`: E_ref in determinants against PySCF's CASCI energy over the same h and B | 1e-10 | one sum in two orders |
| `e0_determinants`: ⟨0\|F̂\|0⟩ against Σ f D | 1e-12 | the same |
| `h0_symmetry`: max \|H0 − H0ᵀ\| | 1e-12 | f's rounding |
| `cross_class_metric`, `uncoupled_h0`, `cas_projection` | 1e-14 | exact zeros |
| `zero_shift_bitwise`: each shift at 0 against none | exact | the same arithmetic |
| `invariance`: every energy but IPEA's with the active orbitals mixed by a seeded rotation (seed 4699, the CI carried along) | 1e-10 | the solve's rounding |
| `mp2`: CAS(0,0)'s total against PySCF's DF-MP2 over the same fit | 1e-10 | the same sum |

`ipea_rotation_moves` records how far the same rotation moves the IPEA
total: no bar, nonzero by design.
