# `casscf/`: the CASSCF in the state-averaged solvent field

The Python half of the crate's second round (milestone 117) and of its
third (128): the CASSCF
converged in the averaged field of
[`../README.md`](../README.md#nonequilibrium)'s `nonequilibrium` section,
each root's nuclear gradient and the coupling between two roots, so that
each term that section derives is held to a finite difference. Plain Python
over PySCF and numpy, no GPU, no build. The formulas stay in that README;
here is what each module does and what it measured. What the numbers mean
for the port is in [`../README.md`](../README.md#the-second-round-5896).

## Running it

From the repository root:

```bash
OMP_NUM_THREADS=2 uv run --frozen --group tools pytest -rs -s experimental/solvation/casscf/
```

The modules import each other by name, so they run from any directory, but
in a pytest process of their own: other `experimental/` directories have a
`common.py` too. Nothing here is in `testpaths`, so no gate runs it.

## The cases

| Case | Space | Weights | Vacuum energies, hartree |
|------|-------|---------|--------------------------|
| `water` | CAS(4,4) | 1 | −76.0778358 |
| `formaldehyde` | CAS(4,3) | 0.5, 0.5 | −113.9049289, −113.7550788 |
| `skewed_sa2` | CAS(4,3) | 0.5, 0.5 | −113.9029154, −113.7583383 |
| `skewed_sa3` | CAS(4,3) | 1/3 each | −113.8486935, −113.7406544, −113.5468432 |
| `skewed_sa2_unequal` | CAS(4,3) | 0.7, 0.3 | −113.9055084, −113.7543356 |
| `skewed_sa3_unequal` | CAS(4,3) | 0.5, 0.3, 0.2 | −113.9013526, −113.7525067, −113.4501539 |

cc-pVDZ over cc-pVDZ-JKFIT, spherical, at the geometries of
`tools/emit/casscf_gradient_prototype.py`; C-PCM and IEF-PCM in water
(ε = 78.3553). `common.frontier_pair(name)` adds the CAS(2,1) of a molecule
of `../reference/data/scf/`, one determinant, whose energy is the RHF's.

The last four are `common.SKEWED`, formaldehyde with no symmetry
(`casscf_nac_reference.py`'s `FORMALDEHYDE_SKEW`), for the third round: the
second round's tests run over the first two alone, `common.CASES`. Their
points in the field are written and read as the others' are,
`solve.harness("skewed_sa3", "iefpcm")`.

## The modules

Each has its test, `test_<module>.py`. The line under a module's row is
what it measured.

| Module | What | Issue |
|--------|------|-------|
| `common` | The cases, their vacuum CASSCF, PySCF's `PCM` over them, and the imports of `tools/emit`'s gradient and coupling generators | #5896 |
| | Energies within 1.8e-13 hartree of `casscf_gradient.json`'s; 2.5e-12 between two starts (orbitals turned by a seeded κ of norm 0.05); CAS(2,1) at the DF-RHF's orbitals 3.8e-13 from the RHF goldens. 14 tests in 80 s, the formaldehyde CASSCF 35 s of it | |
| `field` | The state-averaged functional at any orbitals and CI vectors, and its gradients | #5897 |
| | At seeded random points the gradient is `E_SA`'s central difference to 1.3e-8 relative (bar 1e-7; `K⁻¹R v` for `q_sym` misses IEF-PCM's by 2.3e-6 and 9.3e-6), and CAS(2,1) at the solvated RHF's orbitals is its energy to 5.3e-13 hartree. Its CASSCF has no `fix_spin_`, whose penalty enters `gen_g_hop`'s gradient at a spin-mixed vector. `gradient_from` is the gradient to difference for a second derivative: the displaced point's own differs by a commutator off a stationary point. 22 tests in 70 s on a shared box, over half of it the vacuum CASSCFs | |
| `explicit` | The field's explicit nuclear derivative, a function of two densities | #5898 |
| | Both forms are their values' central difference at fixed AO densities (five-point, 1e-4 bohr) to 2.3e-11 of the largest element (bar 1e-7); at one density PySCF's gradient to 6.9e-17 hartree/bohr; the atoms sum to under 1.5e-14. 12 tests in 72 s on a shared box | |
| `solve` | The CASSCF converged in the averaged field; writes `data/`, the points every later module reads | #5900 |
| | Gradient at the written points at most 3.1e-11; two starts within 2.3e-13 hartree; CAS(2,1) 5.7e-13 from the solvated RHF. Newton steps from the vacuum CASSCF's point to \|g\| < 1e-10: water 10 (C-PCM) and 9 (IEF-PCM), formaldehyde 11, each step a factor of 10 (water) or 6 (formaldehyde); with `K(dD̄)` in the step 3 everywhere, quadratic. After the field's resets, \|g\| about 1e-6: 5 without, 1 with. Water's two correlating natural occupations are 2.5e-6 apart, so its canonical active orbitals are not to be compared between runs. 22 tests in 200 s and `solve.py` 160 s, on a shared box | |
| `hessian_vector` | The functional's second derivative on a vector, with the solvent's kernel | #5901 |
| | At seeded random points `H b` is the gradient's central difference to 9.6e-12 relative (bar 1e-6), 1.7e-3 to 2.4e-3 away without the kernel; symmetric to 9.3e-15. The CI block between two roots is exactly zero without the kernel, up to 2.5e-3 with it. 12 tests in 97 s on a shared box, most of it the vacuum CASSCFs | |
| `source` | One root's right-hand side, the CI source of every root included | #5902 |
| | At seeded random points each root's source is the central difference of `E_I + g_I` to 3.9e-9 relative (bar 1e-7), and the pair's that of `⟨I\|H + F̄ − e\|J⟩` to 3.0e-10. Without the kernel's CI rows formaldehyde's roots miss by 4.3e-2 and 7.0e-2; without `K(D_IJ)` the pair by 5.9e-2. 14 tests in 44 s, most of it the vacuum CASSCFs | |
| `gradient` | Each root's nuclear gradient | #5903 |
| | Each root's gradient is the five-point difference (5e-4 bohr, estimate at most 4.6e-8) of the re-converged `E_I + g_I` to 5.9e-10 hartree/bohr (bar 1e-6), every case and method. On formaldehyde it misses by 6.9e-5 without `K` in the Z-vector's operator, 4.7e-5 without the CI source, and 2.4e-4 without the overlap's derivative through `D̄`. The atoms sum to under 4.9e-14. 14 tests in 211 s on a shared box; `gradient.py` 31 s | |
| `coupling` | The nonadiabatic coupling between two roots | #5904 |
| | Formaldehyde's ⟨I\|dJ/dR⟩ is the five-point difference of the overlaps to 3.1e-9 bohr⁻¹ (bar 1e-6), both orders, C-PCM and IEF-PCM; antisymmetric to 7.8e-16. Without `K(D_IJ)` on the right-hand side it misses by 7.3e-4, and the overlap's derivative through `D̄` is 6.7e-4 of its 4.4e-2. The Z-vector is solved off every averaged root, the right-hand side and the operator projected before and after; without that a Krylov solve leaves a component there that its residual does not show, and the coupling was 1.1e-4 bohr⁻¹ off. Equal weights only: others are refused. With no solvent its parts are PySCF's to 1.7e-14. 9 tests in 233 s on a shared box | |
| `unequal` | A root's gradient and a coupling at unequal fixed weights | #6401 |
| `dynamic` | The dynamically weighted CASSCF converged in its own averaged field | #6402 |
| `dynamic_gradient` | A root's gradient under dynamic weights | #6408 |
| `dynamic_coupling` | The coupling under dynamic weights | #6412 |
| `nevpt2` | SC- and PC-NEVPT2 energies over the averaged field's Hamiltonian | #6403 |
| `nevpt2_response` | The correlation density in the field's source, on relaxed dipoles | #6409 |
| `nevpt2_gradient` | NEVPT2's nuclear gradient | #6413 |
| `qd_nevpt2` | QD-NEVPT2 energies and relaxed dipoles | #6414 |
| `qd_nevpt2_gradient` | QD-NEVPT2's nuclear gradient | #6415 |
| `qd_nevpt2_coupling` | The coupling of two QD-NEVPT2 states | #6416 |
| `dw_qd_nevpt2` | QD-NEVPT2's gradient under dynamic weights | #6417 |

## The third round (#6395)

Each module fills its own section.

### `unequal`

Not built yet (#6401).

### `dynamic`

Not built yet (#6402).

### `dynamic_gradient`

Not built yet (#6408).

### `dynamic_coupling`

Not built yet (#6412).

### `nevpt2`

Not built yet (#6403).

### `nevpt2_response`

Not built yet (#6409).

### `nevpt2_gradient`

Not built yet (#6413).

### `qd_nevpt2`

Not built yet (#6414).

### `qd_nevpt2_gradient`

Not built yet (#6415).

### `qd_nevpt2_coupling`

Not built yet (#6416).

### `dw_qd_nevpt2`

Not built yet (#6417).
