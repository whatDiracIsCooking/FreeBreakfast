# EOM-CCSD: what was measured

The measurements of EOM-CCSD, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`eom_ccsd.md`](../eom_ccsd.md) carried it on
2026-12-22 at e8ad0741f, its card, commit and its run's date named in
it where the page named them.

## Measured

Benzene (`tests/data/benzene.xyz`) and naphthalene in cc-pVDZ over
cc-pVDZ-JKFIT with the core frozen, 4 roots, `[eom] properties = true`;
release builds of the tree at #3491's `eom_transition` (4eb1cf2b9), one
run each, on one RTX A6000 (card 0, driver 580.196.11, CUDA 13.0) beside
an EPYC (Rome) at the default host threads, the card held for each run
under `devtools/lib.sh`'s `with_gpu_card`, so no test or run that takes
the card's lock shared it.
Naphthalene is [`ccsd.md`](ccsd.md), "Measured"'s idealized acene at two
rings: regular hexagons with C–C 1.40 Å, C–H 1.09 Å, planar. Benzene
correlates 15 occupied orbitals with 93 virtuals over 558 aux functions,
a vector of `o v + o² v²` 15.6 MB; naphthalene 24 with 146 over 884,
98.3 MB. The timings are recorded and held to no bar.

Each run stops every solve after a few iterations, as
[`ccsd.md`](ccsd.md)'s timings do: `[ccsd]` at `energy_tolerance` 1e-3
and `amplitude_tolerance` 2e-2, `[ccsd_lambda] tolerance` 1e-3 and
`[eom] tolerance` 1e-2, since a sigma's cost does not depend on how far
the solve has gone. Benzene was also run converged, at
`examples/eom_ccsd_properties.toml`'s tolerances with `[eom] tolerance`
at its default 1e-6. The config, for naphthalene (the geometry above in
`naphthalene.xyz`; benzene's names `tests/data/benzene.xyz`):

```toml
[molecule]
xyz = "naphthalene.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[scf]
energy_tolerance = 1e-12
commutator_tolerance = 1e-10

[ccsd]
energy_tolerance = 1e-3
amplitude_tolerance = 2e-2

[ccsd_lambda]
tolerance = 1e-3

[eom]
roots = 4
tolerance = 1e-2
properties = true

[eom_transition]
write = true
```

```bash
FB_RUST_BUILD_DIR=build-cuda CARGO_TARGET_DIR=target/cuda-release \
  cargo build --locked --release -p fb-steps --bin free-breakfast
B=target/cuda-release/release/free-breakfast
$B naphthalene.toml --budget-only    # the bytes
source devtools/config.sh && source devtools/lib.sh
CUDA_VISIBLE_DEVICES=0 with_gpu_card cuda $B naphthalene.toml
```

The times are each step's `run` and its scopes from `timing.json`, and
the `ccsd` line of the report. A sigma's phases only enqueue, so its
device time lands in the next host wait: the `ccsd` turn's in its
update's download (the report's "a turn 11.4 ms and its update 244.6 ms"
on benzene), the right sigma's in the next sigma's `phi`. So the `ccsd`
turn below is the turn and its update, a sigma the step's `run` over its
sigmas, and the solver's own work is inside the latter. How the device
time splits between the phases and the solver was read from an Nsight
Systems trace of benzene's run under a build with `fb-core-gpu`'s `tx`
feature, each kernel and copy given to the top-level scope its launch
fell in (`nsys profile -t cuda,nvtx`).

| | Benzene | Naphthalene | Benzene, converged |
|---|---|---|---|
| `ccsd`: iterations; `run`; **a turn** and its update | 4; 1.047 s; **0.256 s** | 4; 11.18 s; **2.769 s** | 17; 4.397 s; **0.257 s** |
| `ccsd_lambda`: iterations; `run`; a turn | 4; 2.880 s; 0.720 s | 5; 39.44 s; 7.887 s | 15; 10.81 s; 0.721 s |
| `eom`: iterations; right sigmas; `run` | 5; 20; 12.85 s | 6; 21; 145.99 s | 15; 58; 37.36 s |
| **A right sigma**, the `run` over the sigmas; against the `ccsd` turn | **0.643 s**; 2.51× | **6.952 s**; 2.51× | **0.644 s**; 2.50× |
| A root, `eom`'s `run` over 4 | 3.213 s | 36.50 s | 9.341 s |
| `eom_left`: iterations; left sigmas; `run` | 4; 16; 11.51 s | 4; 16; 125.32 s | 14; 53; 38.18 s |
| **A left sigma**, the `run` over the sigmas; against the `ccsd` turn | **0.719 s**; 2.81× | **7.833 s**; 2.83× | **0.720 s**; 2.80× |
| `eom_transition` | 0.056 s | 0.325 s | 0.056 s |
| Execute mode, the SCF included | 28.79 s | 323.28 s | 91.21 s |
| Device; pinned; heap: `ccsd` | 558 MiB; 93.2 MiB; 42.7 MiB | 2.90 GiB; 439 MiB; 239 MiB | as benzene |
| `ccsd_lambda` | 822 MiB; 259 MiB; 153 MiB | 3.65 GiB; 881 MiB; 671 MiB | |
| `eom` | 1.57 GiB; 219 MiB; 183 MiB | 9.30 GiB; 1.19 GiB; 929 MiB | |
| `eom_left` | 1.85 GiB; 378 MiB; 213 MiB | 10.23 GiB; 1.59 GiB; 1.02 GiB | |
| `eom_transition` | 114 MiB; 68.0 MiB; 288 B | 692 MiB; 409 MiB; 288 B | |
| The plan: device; pinned; heap | 2.22 GiB; 435 MiB; 623 MiB | 11.34 GiB; 1.81 GiB; 2.94 GiB | |

A step's device and pinned bytes are its scratch, the heap its `Output`,
from `--budget-only`; the plan's device total is the packed scratch,
whose largest is `eom_left`'s, with the outputs, the BLAS workspace and
the ERI's remainder, under a cap of 43.11 GiB. The plan does not depend
on the tolerances.

Benzene's device time, from the trace, a turn or a sigma's mean:

| The `ccsd` turn | | A right sigma | | A left sigma | |
|---|---|---|---|---|---|
| ladder | 153 ms | ladder, the R2 walk and the two-slab walk | 397 ms | Λ's density phase | 248 ms |
| residual | 91 ms | the right phase | 221 ms | Λ's phase | 161 ms |
| the rest | 11 ms | the first-order dress, Φᴿ and the rest | 10 ms | ladder | 153 ms |
| | | | | g1's densities (`lambda1`) | 136 ms |
| Device, a turn | 255 ms | Device, a sigma; the solver's own, the whole solve | 628 ms; 76 ms | Device, a sigma; the solver's own, the whole solve | 698 ms; 56 ms |

What the rows say:

- **Every step is the device's time, at this card's fp64 rate.** The
  trace's kernels and copies are 97 to 98 % of `eom`'s and
  `eom_left`'s `run`, nearly all of it DGEMM; the RTX A6000 runs fp64 at 1/64 of its
  fp32 rate, so these times are far above an A100's (benzene's
  converged `ccsd` here 4.40 s in 17 iterations, on
  [`ccsd.md`](ccsd.md)'s A100 1.19 s in 16).
- **No sigma passes 3× the `ccsd` turn.** The right sigma is 2.5× on
  both molecules and the left 2.8×: the right sigma walks the ladder
  twice, R2 and then the two slabs with the mixed tile, 2.6× the turn's
  one walk, and its right phase forms each intermediate at t and its
  first-order counterpart, 2.4× the residual. The left sigma is a Λ turn,
  within 1 % on both molecules, its four inhomogeneous terms off costing
  nothing measurable.
- **The solver is free beside its sigmas**: the nonsymmetric Davidson's
  own device work, its projections, Gram matrices and
  `hessenberg_qr`, is 0.6 % of `eom`'s device time and 0.5 % of
  `eom_left`'s.
- **The ratio holds with size**: from benzene to naphthalene a turn and
  both sigmas grow by the same factor, 10.8× to 10.9×, so a converged
  naphthalene run would cost its counts of sigmas at about 7 s and 8 s
  each. It was not run: at benzene's converged counts, 58 right and 53
  left sigmas, that is about 14 minutes of `eom` and `eom_left`.
- **`eom_left` holds the plan's largest scratch**, naphthalene's 10.23
  GiB, of which the subspace, V and AV at `space × roots` columns
  each, is 6.29 GB (5.86 GiB), the same in `eom`'s 9.30 GiB.
