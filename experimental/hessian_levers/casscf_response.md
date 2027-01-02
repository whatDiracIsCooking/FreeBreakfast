# `casscf_response`: the CP-CASSCF solve over an explicit orbital Hessian

Issue #7858. A CASSCF Hessian solves one coupled-perturbed column for each
of its 3 n_atom coordinates. Today every product of the orbital Hessian H
in that solve is two fitted J/K passes. This prototype
(`src/bin/casscf_response/`) writes H out once at the converged RDMs and
takes the products by gemm. The CI's response, the CI–orbital coupling and
the solver are today's code, unchanged.

**With its build, the matrix takes decapentaene's solve from 71.2 to 5.7 s
at one root and from 84.4 to 11.0 s at an average of two** (RTX 3080), with
the same products and Λ equal to 8e-14 and 2e-13. The build pays for itself
after about 20 columns, under a third of one product of the 69-column
block. At L-RSB the matrix is 14.2 GiB as a square on the card, or 7.1 GiB
as a triangle on the host: it fits an 80 GB card, and it fits the host.

## The matrix

H acts on the packed rotations κ_pq: p active or virtual with q core,
then p virtual with q active. There are N = n_core n_rot + n_act n_vir of
them, n_rot = n_act + n_vir. With

```text
L(pq; rs) = 4 (pq|rs) − (pr|qs) − (ps|qr)
```

and γ over the active orbitals, the part that needs J and K today is

```text
H[ri, sj] = 4 L(ir; js) − 2 Σ_u γ_ru L(iu; js) − 2 Σ_u L(ir; ju) γ_us
H[ri, vt] = 2 Σ_u L(ir; uv) γ_ut
H[vt, wu] = 0
```

for i, j core, t, u active, v, w virtual and r, s active or virtual; a γ
with a virtual index is zero. The rest is one-index terms of h, F^I, F^A,
the generalized Fock matrix and γ, and today's `H_act` over (pp|aa) and
(pa|pa): about n_mo n_act elements a column. Those are put in on the host.

**How it differs from DF-RHF's triangle** (`docs/hessian.md`, "The explicit
orbital Hessian"):

| | DF-RHF's CPHF | Here |
|---|---|---|
| Rotations | virtual × occupied, one class | core–active, core–virtual, active–virtual |
| The active orbitals | none | on both sides of a rotation, so the left and right ranges overlap |
| The two-electron part | L as it stands | L dressed by γ on active rows and columns |
| What else H holds | the ε gaps, a diagonal | one-index terms and `H_act`, off the diagonal too |
| Good for | the SCF point | one set of RDMs: the CI's change stays in the Schur complement |

**What is reused.** L over the core and active orbitals against the active
and virtual ones is what `EriManager::orbital_hessian` already builds, if
it is given the active orbitals twice: n_occ = n_core + n_act and
n_vir = n_rot. Its bound is on the lengths alone, so it takes that C as it
is. On water the H dressed from that public triangle equals this
prototype's (below). `EriManager::orbital_hessian_product` could then take
the product on every GPU. That triangle has (n_occ n_rot)² / 2 doubles
where H's has N² / 2.

## How it is built and applied

1. Transform B into (all | occupied) and (rotating | rotating).
2. One Gram product over the core pairs gives 4 (ir|js) and, its blocks
   transposed, −(is|jr). A second, core pairs against active ones, gives
   the same two for the (core, active) columns. Strided batches add
   −(ij|rs).
3. Dress with γ, then add the one-index terms.

**On the card** H is a square and a product is one gemm. **On the host** it
is its lower triangle cut into trapezoids of at most 32 MiB, each streamed
up once a product and used for its columns and its mirrored rows.

The build here fills the whole square with gemm, 4 q N² flops; the public
triangle's is about 3 q N² and runs on every GPU.

## Counts

n is the AO count, m the MO count, q the aux count, o = n_core + n_act. A
column of today's product is 4 q n² o flops in K, its half-transforms not
counted; over the matrix it is 2 N². Everything is fp64. All *derived*, by
`--counts`:

| | decapentaene CAS(6,6) | L-RSB CAS(12,12) |
|---|---|---|
| n_core, n_act, n_vir; q | 33, 6, 161; 976 | 87, 12, 431; 2578 |
| N | 6,477 | 43,713 |
| H as a square, 8 N² | 0.34 GB | 15.29 GB, 14.24 GiB |
| H as a triangle, 4 N (N + 1) | 0.17 GB | 7.64 GB, 7.12 GiB |
| As the trapezoids kept here | 0.18 GB | 7.66 GB, 7.13 GiB |
| B's two blocks, for the build | 0.28 GB | 5.13 GB |
| The build's other scratch | 0.15 GB | 4.51 GB |
| The build | 1.70e11 flops | 1.89e13 flops |
| A column today, K alone | 6.09e9 flops | 2.87e11 flops |
| A column over the matrix | 8.39e7 flops, 73 times fewer | 3.82e9 flops, 75 times fewer |
| The build against today's columns | 28 | 67 |
| The same in products of the whole block | 0.41 of 69 columns | 0.36 of 186 |

**L-RSB on an 80 GB card** (74.5 GiB). The build's peak is the square, B's
blocks and the scratch: 14.24 + 4.78 + 4.20 = 23.2 GiB. `baseline.md`'s
plan has 8.86 GiB of device outputs and gives `casscf_hessian_response`
42.9 GiB when `[eri] mem_per_gpu` is at the PC-QD product's least, most of
it the ERI buffer. Those and the square are 66.0 GiB. The host alone could
hold it too: 7.1 GiB beside that plan's 31.8 GiB pinned and 43.9 GiB heap.

**L-RSB's solve.** With 186 columns and decapentaene's 27.6 products a
column at two roots (an assumption: no L-RSB CP solve has run), there are
about 5,100 column products. K alone is then 1.5e15 flops today. Over the
matrix the products are 2.0e13 and the build 1.9e13, 38 times fewer
together. From the host each block product streams 7.66 GB, so a block of
columns that takes 40 products streams about 0.3 TB.

## What ran

The RTX 3080, commit b4fa3573e and this branch's prototype, each case once,
on one converged state in one process. `today` is `fb_mcscf`'s `Hessian`.
Bars: a product within 1e-12 of today's, relative to today's largest
element, on a seeded block; every column's unreduced residual within the
solve's 1e-10, by the way's own operator and by today's.

| Case | H against the public triangle's | Product, card; host | Residual today; card; host | The card's and host's Λ by today's operator | Λ off today's, card; host |
|---|---|---|---|---|---|
| H₂O CAS(4,4), one root | 1.5e-16 | 1.4e-15; 1.4e-15 | 4.96e-11, all three | 4.96e-11; 4.96e-11 | 2.9e-13; 2.9e-13 |
| stretched H₂O, two roots, even | 1.5e-16 | 1.3e-15; 1.3e-15 | 5.50e-11, all three | 5.50e-11; 5.50e-11 | 2.4e-14; 2.4e-14 |
| stretched H₂O, two roots at 0.7 and 0.3 | 1.5e-16 | 1.1e-15; 1.1e-15 | 5.85e-11, all three | 5.85e-11; 5.85e-11 | 1.9e-14; 1.9e-14 |
| decapentaene CAS(6,6), one root | not asked | 5.4e-15; 1.1e-13 | 5.91e-11; 5.90e-11; 5.90e-11 | 5.90e-11; 5.90e-11 | 8.2e-14; 2.2e-12 |
| decapentaene CAS(6,6), two roots, even | not asked | 3.9e-15; 1.3e-13 | 7.30e-11, all three | 7.30e-11; 7.29e-11 | 2.0e-13; 3.1e-13 |

Today's operator took no further product of H̃ on any of those Λ. The host's
product is off by more on decapentaene, probably because it uses H's lower
triangle alone, and H there is symmetric only to 4.5e-14 of its largest
element.

Water's average is taken at `examples/casscf_sa_hessian.toml`'s stretched
geometry and its default active space. An earlier run averaged two roots
over the one-root case's orbitals; that reaches a saddle, and today's own
CP solve refuses it, as that example says.

The decapentaene rows. Seconds are the solve's with the matrix's build:

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|
| decapentaene CAS(6,6), one root | today | 162.4 | 71.4 | 0.0 | CP products 1729, blocks 46, product flops 1.10e13 | 71.234 | — |
| | on the card | 320.1 | 418.6 | 0.0 | CP products 1729, blocks 46, build flops 1.70e11, product flops 1.52e11 | 5.672 | 5.4e-15 |
| | on the host | 32.0 | 738.7 | 176.0 | the same, streamed 8.49e9 B | 6.765 | 1.1e-13 |
| decapentaene CAS(6,6), two roots | today | 162.4 | 32.1 | 0.0 | CP products 1901, blocks 111, product flops 1.21e13 | 84.412 | — |
| | on the card | 320.1 | 418.6 | 0.0 | CP products 1901, blocks 111, build flops 1.70e11, product flops 1.67e11 | 10.997 | 3.9e-15 |
| | on the host | 32.0 | 738.7 | 176.0 | the same, streamed 2.05e10 B | 12.770 | 1.3e-13 |

Today's device bytes are B's packed rows and the orbital product's own
store and block, by formula; the J/K call's ring is not in them. The
solver's vectors and the CI's response are the same for every variant and
left out. The host variant's scratch has the whole square in it, since the
prototype builds H on the card and then takes it down; a build by row
batches, as the public triangle's, would not need it.

| Seconds | One root, blocks of 69 | Two roots, blocks of 31 |
|---|---|---|
| The build: B's blocks; the two-electron part; one-index terms | 0.113; 0.542; 0.065 | 0.112; 0.542; 0.062 |
| A block's product: today; card; host | 2.461; 0.012; 0.039 | 1.126; 0.005; 0.021 |
| The solve's orbital products: today; card; host | 66.7; 0.4; 1.4 | 75.2; 0.5; 2.2 |
| The rest of the solve: today; card; host | 4.5; 4.6; 4.6 | 9.2; 9.8; 9.8 |

`baseline.md` has the same solves at 71.24 s (1729 products) and 85.51 s
(1901), of whole Hessians of 91.3 s and 227.1 s. Less what the solve saves,
those would be about 26 s and 154 s (*derived*). At two roots `lxl` (38.3 s)
and `third` (17.4 s) are J/K work of other kinds, which this does not touch.

## Crossover

On the 3080 the build, 0.72 s, is 20 columns of today's product at either
block width: 0.29 of one 69-column product. So the matrix wins within the
first sweep of any Hessian, and even a single Z-vector of 27 products would
about break even. By flops, which count today's K alone, it is 28 columns,
and 67 at L-RSB. A one-column solve there, such as a gradient's Z-vector,
would not pay for the build; a Hessian's would many times over.

## Which conclusion holds on which card

- **Fewer flops and bytes: any card.** Both ways are fp64, so the ratio of
  the orbital products, 73 to 75 times fewer flops, does not come from the
  3080's 1/64 rate.
- **12.6 and 7.7 times faster: the 3080 only.** An A100 has about 20 times
  its fp64 rate. Scaled by that alone, decapentaene's 66.7 s of orbital
  products would be about 3.4 s, beside 4.6 s of CI response that may not
  shrink as much. The solve's gain at that size is then nearer 2 than 12
  (*derived*, not run).
- **At L-RSB's size the flops decide again.** At 1e13 flop/s today's K
  alone is about 150 s, and the build and products over the matrix about
  4 s. The CI's response over 924² determinants is then what is left; it is
  not measured here.
- **The card or the host.** Hold it on the card where it fits. The host's
  triangle costs 1.1 to 1.8 s more here, most of it transfer.

## What NEVPT2's Hessian gains

The NEVPT2 Hessian runs the same CP solve, so the matrix serves it
unchanged. By count, H₂CO in cc-pVTZ takes 357 CP products at one root and
328 at a QD state, against a build of about 15 columns' flops
(N = 729, *derived*). But `casscf_hessian_response` is only 0.7 to 0.8 s
of those 32.5 to 183.4 s runs, 2.2 % at most, so the gain there cannot
show. At L-RSB the solve is the CASSCF's own, about 5,100 column products,
and saves the same 1.5e15 flops of K. A matrix kept from the CP step could
also serve the Z-vectors, 22 products at one root and 84 over the four at a
QD state, which would not pay for a build on their own.

## For a port

- Build by `EriManager::orbital_hessian` with the active orbitals given
  twice, dress by γ and add the one-index terms; keep it on the card where
  the plan has room, else on the host.
- `RelaxedHessian` holds `fb-mcscf`'s concrete `Hessian`, so it needs an
  operator it can be given in its place.
- Not tried: fp32 sweeps, several GPUs, dynamic weights, RASSCF.

## What is today's code here

`relaxed_hessian`, `zvector` and `orbital_pairs` in the prototype's
directory are symbolic links to `mcscf/gpu/src`'s files. They are written
over `fb-mcscf`'s concrete `Hessian` and partly private, and compiled here
against this binary's `hessian.rs` instead. So the explicit solve and
today's run the same solver, the same stops and the same CI response, and
only the orbital product differs. A change to those files reaches this
binary; the numbers here are at the commit named. `active_hessian` is
copied from `mcscf/gpu/src/hessian/build.rs` and `Rotations` from
`mcscf/gpu/src/third_derivative.rs`, both at b4fa3573e. Dynamic weights
are refused.

## Running it

```bash
export FB_RUST_BUILD_DIR=$PWD/build-cuda
(cd experimental/hessian_levers && \
  cargo build --locked --release --bin casscf_response)
B=experimental/hessian_levers/target/release/casscf_response
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$B"
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$B"' --decapentaene 1'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$B"' --decapentaene 2'
$B --counts
```
