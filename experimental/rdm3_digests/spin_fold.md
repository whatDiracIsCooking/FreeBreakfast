# Lever 1: `rdm3` and `trans_rdm3` over the spin-swap triangle

`src/bin/spin_fold.rs` and `kernels/spin_fold.cu` (#4205), run on the one
NVIDIA H100 80GB HBM3 (sm_90, CUDA, the card's lock held) at CAS(10,10)
and CAS(12,12), N_α = N_β, against `fb_ci::rdm`'s builds as the harness
calls them (`reference::rdm3` and `reference::trans_rdm3`, the 64 MiB
`RDM3_TILE_BYTES` tile).

## What it does

Over one string set for both spins, every spin-summed `E_pq` commutes
with the α↔β swap. For a vector of one definite swap parity σ, a
determinant's mirror then has R and L2 equal to its own times σ, and
every digest multiplies the two, so σ² = 1 drops out: a sum over every K
is a sum over the triangle `K_α ≥ K_β` with weight 2 off the diagonal.
This is the identity behind `rdm12`'s `Layout::Symmetric`. The fold holds
it the same way:

- **The gather** (`fb_rdm3_fold_gather`) is `fb_ci_rdm3_gather`'s, term
  for term, with column k of the tile set to triangle element `begin + k`
  (`ci_symmetric.h`'s order). Each off-diagonal column of R and L2 is
  scaled by √2, so each digest of two columns carries the 2. The vectors it
  reads stay in the full layout, so a link to a determinant below the
  triangle reads that determinant as stored.
- **The digests, the consume, fdm2 and the wedge** are `fb_ci::rdm::rdm3`'s
  launches over the folded tile: the same gemms, `fb_ci_rdm3_consume_eri`,
  `fb_ci_rdm3_fdm2` and `fb_ci_rdm3_wedge`. `consume_w` is a copy of
  `fb-ci`'s private helper.
- **`trans_rdm3`'s gemvs** take the other vector packed onto the triangle
  with its own √2 (`fb_rdm3_fold_pack`, once per vector per call), as
  `rdm12`'s packed c completes γ.
- **The refusals**, made on the host before anything is enqueued: two sets
  of different electron counts, a vector with no definite parity
  (`max |c − σ cᵀ| / max |c|` over 1e-12 for both signs), and a bra and a
  ket of opposite parity, whose transition RDMs are zero.

The tile is the 64 MiB tile's, 822 and 399 determinants wide, now taken
over the triangle: 31 878 and 427 350 elements instead of 63 504 and
853 776. `trans_rdm3` holds two packed triangles beyond its scratch,
6.8 MB at CAS(12,12).

## The checks

One run (`spin_fold --size 10 --size 12 --real <decapentaene> --real
<L-RSB>`). Each case is one reference call and one fold call, compared at
1e-10 relative to the tensor's max norm:

| Case | Outputs | Largest error |
|---|---|---|
| CAS(10,10), random even, odd | `rdm3` dm3, f3ca, f3ac | 8.8e-16 |
| CAS(10,10), random (even, ket), (odd, odd) | `trans_rdm3` dm1, dm2, dm3 | 1.1e-15 |
| CAS(10,10), decapentaene π root; it and the random even ket | both builds | 3.3e-15 |
| CAS(12,12), random even, odd | `rdm3` | 3.3e-15 |
| CAS(12,12), random (even, ket), (odd, odd) | `trans_rdm3` | 4.8e-15 |
| CAS(12,12), L-RSB SA2 roots 0 and 1; root 0 to root 1 | both builds | 7.3e-15 |

All 39 compares pass. Every real root is exactly even: its
`max |c − cᵀ|` is 0, since the CASSCF ran in the symmetric layout. At both
sizes the two refusals fire by name: a transition between the even and the
odd vector, and a vector `even + odd` that has neither parity. The bar is
the path bar. A reordered fp64 sum over at most ~10⁶ determinants rounds
near 1e-13, and the run measured at most 7.3e-15.

## Counts and seconds against `baseline.md`

The counts are `rdm3_counts` and `trans_rdm3_counts` over the triangle's
elements at the same scratch. Each phase is its kernels' GPU time in ms
from one `nsys profile -t cuda` run of `spin_fold --size N --profile`
(one folded call of each build), summed by kernel. The gather here
includes the tile's two zero launches, as `fb_ci_rdm3_gather`'s phase in
`baseline.md` does. The digests and the consume are told apart by their
launch counts, as in `baseline.md`. **The call** is `Card::timed` from the
checking run, beside the reference's call from the same process.

| `rdm3`, 64 MiB tile | Counts, CAS(10,10); CAS(12,12) | (10,10) baseline | fold | (12,12) baseline | fold |
|---|---|---|---|---|---|
| The gather of R and L2 | 31 878; 427 350 walked, 39; 1 072 tiles, 2.63; 72.4 GB written | 11.4 | 5.7 | 357.0 | 179.3 |
| The digests | 117; 3 216 gemms | 20.3 | 10.2 | 812.5 | 406.8 |
| The consume, both orders | 4 290; 167 232 gemm launches | 33.1 | 16.6 | 1 530.9 | 766.7 |
| fdm2 and the wedge, once | 4 launches (and the consume's eri copy) | 3.6 | 3.8 | 8.5 | 8.5 |
| Kernels, summed | | 68.4 | 36.2 | 2 708.9 | 1 361.3 |
| **The call**, reference beside it in the run | 12.8; 355.9 GB read back | 79.8 | **41.9** | 3 118.4 | **1 566.3** |

| `trans_rdm3`, 64 MiB scratch | Counts, CAS(10,10); CAS(12,12) | (10,10) baseline | fold | (12,12) baseline | fold |
|---|---|---|---|---|---|
| The gather of R and L2 | 31 878; 427 350, 39; 1 061 tiles, 2.58; 71.4 GB written | 10.6 | 5.3 | 356.2 | 178.6 |
| dm3's digest | 39; 1 061 gemms | 4.3 | 2.2 | 281.4 | 140.9 |
| dm1's and dm2's gemvs | 78; 2 122 | 2.4 | 1.2 | 73.4 | 36.8 |
| The two packs | 2 launches | | 0.004 | | 0.01 |
| Kernels, summed | | | 8.7 | | 356.3 |
| **The call**, reference beside it in the run | 5.15; 142.8 GB read back | 18.1 | **9.1** | 733.7 | **367.8** |

At both sizes every phase that walks the determinants takes half the time
and half the launches. fdm2 and the wedge run once a call and do not
change. The call is 1.99× faster at CAS(12,12) for both builds, and 1.90×
(`rdm3`) and 1.98× (`trans_rdm3`) faster at CAS(10,10), where fdm2 and the
wedge are a larger share. The CAS(10,10) reference `rdm3` call took 80 ms
in this process, against 111.4 in `baseline.md`'s. It is the same build:
the run's first call, at 118 ms, carries cuBLAS's first-use cost. The
speedups use the in-process number. The fold keeps the reference's shape,
so the consume's launch-bound gemms are still 56 % of the kernels' time,
and the gaps between launches are still about 13 % of the call at
CAS(12,12). Levers 3 to 5 target those costs.

The adjoints are not folded here: #4205 covers `rdm3` and `trans_rdm3`.

HIP was not run.
