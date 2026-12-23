# `rhf`: the DF-RHF over the crate's core Hamiltonians (#5787)

The crate has no SCF of its own. `tests/rhf.rs` runs
`experimental/host_scf`'s (`fb-host-scf`, a dev-dependency) with each of
its core Hamiltonians as the `core` argument: `T + V`, the molecular X2C
(`x2c_core_hamiltonian`), and `dlu_core_hamiltonian`'s `AtomicX` and
`Dlu`, on water, H2S and HBr in contracted cc-pVDZ. `tests/common` is the
call; `tests/dlu_gradient.rs` and `tests/x2c_gradient.rs` take their X2C
density from it.

**The fitting set is def2-universal-JKFIT**, not cc-pVDZ-JKFIT, which has
no g shell: on Br it misses the exchange by 0.67 hartree, in PySCF as in
the tree (#5792). With def2-universal-JKFIT the total energies are 3.2e-5
(water), 1.4e-5 (H2S) and 4.0e-5 hartree (HBr) from the exact-integral
ones of `reference/x2c.py`.

## The check

Against PySCF's `scf.RHF(mol).density_fit` over PySCF's own core
Hamiltonians (`reference/rhf.py`, `conv_tol` 1e-12, `conv_tol_grad`
1e-10), at `fb_host_scf::rhf`'s bars:

| Quantity | Bar | Largest seen |
|----------|-----|--------------|
| the energy, hartree | 1e-8 | 1.2e-10 (H2S, X2C) |
| D, of its largest element | 1e-6 | 6.7e-10 (H2S, `T + V`) |

## The sizes (not gated)

| Molecule | shift | `AtomicX` − X2C | `Dlu` − X2C |
|----------|-------|-----------------|-------------|
| water | −0.048663 (−0.048663) | −6.07e-7 (−6.07e-7) | +1.74e-5 (+1.75e-5) |
| H2S | −0.960149 (−0.960149) | +8.34e-8 (+8.40e-8) | +2.79e-5 (+2.79e-5) |
| HBr | −24.656749 (−24.656749) | +1.01e-6 (+1.01e-6) | +3.07e-5 (+3.07e-5) |

(hartree; in brackets, over the exact four-centre integrals, the numbers
of `notes/x2c.md` and `notes/dlu.md`.) The fitting error is in J and K,
which do not see the core Hamiltonian, so it cancels in every difference.

## What stays a golden

- The RHF orbitals under `spin_states`' CASCI, with its CI vectors and
  energies: `fb-host-scf` has no CASCI.
- HI's energies: neither JKFIT set carries iodine.
- The exact-integral energies, which this one is compared with above.

## Runs

The cloud container. `reference/rhf.py` 4.6 s on two threads; a rerun
rewrote every file byte for byte. The test 2.3 s in debug on 4 threads,
12 SCFs of 12 to 14 builds each. The manifest optimizes the dependencies
in the debug build, as `experimental/host_scf`'s does.
