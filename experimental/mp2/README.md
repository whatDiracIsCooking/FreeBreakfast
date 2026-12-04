# mp2 — the closed-shell DF-MP2 energy on one GPU

The MP2 correlation energy of a closed-shell DF-RHF that `fb-steps`
converges. It fits over the SCF's own B = L⁻¹ (P|mn), so the aux set is
the run's `[eri] aux_basis`:

```text
E_os = Σ_ijab (ia|jb)² / Δ            E_ss = Σ_ijab (ia|jb)[(ia|jb) − (ib|ja)] / Δ
(ia|jb) = Σ_Q B_Q,ia B_Q,jb          Δ = ε_i + ε_j − ε_a − ε_b
```

`E_corr = E_os + E_ss`. The binary also prints Grimme's SCS energy
(6/5 E_os + 1/3 E_ss). With `--frozen N`, the lowest N occupied orbitals
are left out of the correlation.

## How

`src/lib.rs` writes the run's config and drives the two phases;
`src/device.rs` holds the phases. The config's `output` is unset, so the
run writes nothing to disk and can be repeated beside the same xyz file.

- **B stays on the host.** `fb-steps` gives back the host copy of every
  row of B resident on the GPU, and nothing outside it can read the
  resident rows. So `config` runs a dry setup of the molecule and sets
  `[eri] mem_per_gpu` to `EriStep::least_mem_per_gpu`. That leaves room
  for no row beside the ERI buffer, so the host copy stays whole.
  `df_mp2` refuses a run whose copy went anyway, naming the key. On gly5
  in cc-pVDZ the SCF took the same time at four times the least, a few
  rows resident, as with every row (11.5 s and 11.6 s); at the least
  itself it was not timed.
- **The transform**, one aux batch at a time. A batch's packed rows of B
  go up and are unpacked into the squares B_Q by `fb-integrals-sys`'s
  `packed_gather`, the J/K pass's kernel, with the same tables. Two
  strided-batched gemms then give B_Q,ia = (C_occᵀ B_Q C_vir)_ia. The
  batch comes down and is scattered on rayon into the host's
  naux × nocc × nvir B_ia. Its layout puts each occupied orbital's
  naux × nvir matrix in one contiguous run, so a block of occupied
  orbitals is one slice. After the transform the `fb-steps` run is
  dropped, which frees its device buffers for the next phase.
- **The pair energies**, one occupied block pair I ≥ J at a time. One
  gemm, V = B_Iᵀ B_J, gives every (ia|jb) of the pair,
  (nI·nvir) × (nJ·nvir). V comes down on a fork stream of its own, one
  per buffer parity, while the next pair's gemm runs on the compute
  stream. The host reduces it on rayon over pairs i ≥ j (an off-diagonal
  pair counted twice). B_ia stays whole on the card when it fits beside
  two V buffers, and each block is a slice of it. Otherwise each block is
  uploaded in turn. A V buffer is capped at 256 MiB, which sets the
  block width.
- **Why the reduction is on the host.** The gemm does naux/4 flops per
  byte of V. On a card with the RTX 3080's fp64 rate, that produces V
  about as fast as PCIe moves it, and the host's reduction hides behind
  the next gemm (gly10: 0.75 s of host time in a 41 s phase). A card
  with a full fp64 rate (A100, H100) would want the reduction fused into
  a kernel on the device. That kernel is not written.

## Checked

`tests/reference.rs` holds E_scf, E_os, E_ss and E_corr to 1e-9 Eh
against PySCF's `mp.dfmp2.DFMP2` over the SCF's own fit
(`steps/tests/data/mp2.json`). The reference is written by
`steps/tests/data/mp2_reference.py`, which reads this tree's BSE JSON for both
sets through `tools/emit/scf_reference.py`'s `pyscf_basis`. MP2 is not
stationary in the orbitals, so its error is first order in theirs. A
1e-10 commutator puts that near 1e-10 Eh, and the bar is ten times that.

| Case | Basis / aux | Frozen | ΔE_corr |
|---|---|---|---|
| H2O | cc-pVDZ / cc-pVDZ-JKFIT | 0 | 9e-13 |
| H2O | cc-pVDZ / cc-pVDZ-JKFIT | 1 | 1e-12 |
| NH4⁺ | cc-pVDZ / cc-pVDZ-JKFIT | 0 | 1e-12 |
| CO (f shells reached) | cc-pVTZ / cc-pVTZ-JKFIT | 2 | 5e-12 |

Water is checked twice more with every phase cut narrow: transform
batches of 7 aux rows and energy blocks of 2 occupied orbitals, once with
B_ia resident and once streamed. Both agree to the same digits.

## Measured

RTX 3080, release build, cc-pVDZ / cc-pVDZ-JKFIT, 1s cores frozen:

| Molecule | nocc (active) | nvir | naux | DF-RHF | transform | pair energies | MP2 total |
|---|---|---|---|---|---|---|---|
| gly5 | 59 | 299 | 1861 | 11.5 s | 0.86 s (2 batches) | 2.2 s (10 block pairs) | 3.4 s |
| gly10 | 114 | 579 | 3606 | 94.6 s | 4.4 s (9 batches) | 41.4 s (78 block pairs) | 46.5 s |

The gly10 pair energies are 1.6e13 flops of gemm in 41 s, 0.38 TFLOP/s,
near the card's fp64 peak. The phase is gemm-bound. On this card the
next lever is fp64 throughput, not data movement.

## Build and run

Run on CUDA (the RTX 3080) and on HIP (gfx1200, where the tests pass
6/6 in 2.8 s, energies within 5e-12 of PySCF); nothing in it names a
backend. Cargo by hand, after the CMake project
(`docs/build.md`, "Build and test"):

```bash
cmake --preset cuda && cmake --build --preset cuda   # from the repository root; or hip
cd experimental/mp2
cargo run --release -- --frozen 21 ../../tests/data/gly5.xyz cc-pvdz cc-pvdz-jkfit
cargo test --release -- --include-ignored --test-threads=1
```

`mp2 [--frozen N] [--aux-rows N] [--occ-block N] [--streamed]
[--mem-per-gpu BYTES] XYZ BASIS AUX [CHARGE]` takes the geometry in
Angstrom. `build.rs` puts `build-cuda` (or `build-hip`, or
`FB_RUST_BUILD_DIR`) on the binaries' rpath.

## Not done

- Open shells (UMP2 or RMP2), and an MP2 fitting set other than the
  SCF's. A RIFIT set would need a second three-centre build, which
  `fb-steps` does not offer.
- A device reduction of V, for cards with a full fp64 rate.
- More than one GPU.
- Reading the resident rows of B instead of keeping its host copy. That
  needs a reader in `fb-integrals`, a change in the workspace.
