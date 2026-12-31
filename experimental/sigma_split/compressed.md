# A singlet's sigma over its pivot determinants, against today's

The gemm bounds a sigma ([`README.md`](README.md)), and it runs over every
packed determinant. A singlet has fewer free coefficients than that. This
prototype runs D and the gemm over that many rows and reads the rest through
an exact integer interpolation (milestone 146, #7121).

## The verdict

**The kernel pays: at CAS(12,12) a sigma is 1.61× faster on the RTX 3080 and
1.74× on the gfx1200, from 1.887× fewer gemm flops, with σ within 1.3e-15 of
the library's. It is right on singlets alone, so a solver over it keeps its
vectors there, as the CI's Davidson does.**

| What | Verdict |
|---|---|
| The product, on a vector that is a singlet | Port: 5.267 → 2.792 Gflop a vector at CAS(12,12), 18.34 → 11.41 ms on the 3080 and 20.68 → 11.92 ms on the gfx1200, scratch 322 → 202 MiB |
| The product inside the Davidson | In the crates (#7758): 1.53× cold and 1.49× warm at CAS(12,12) on the 3080, 1.14× and 1.09× at CAS(10,10), within a sweep of today's count ([`casscf.md`](../../docs/measured/casscf.md), "The CI's sigma over the pivots") |
| The product inside the response's CG | Not settled here; [`averaged.md`](averaged.md) counts the sweeps, a go, and says what the crates now average. Both solvers preconditioned by each determinant's own diagonal (`ci/gpu/src/solver.rs`, `mcscf/gpu/src/relaxed_hessian.rs`), which takes a singlet out of the singlets, and there this product is wrong, not approximate. It needs a preconditioner equal over a spatial configuration. What settles it: the sweeps a solve takes with the diagonal averaged over each configuration, against today's. At CAS(12,12) the port loses once they grow by more than the ratios above |
| An orthonormal CSF transform each side of the gemm | No port: its own flops take the saving to 1.37× at CAS(12,12) and 1.30× at CAS(10,10), counted, not built |

## The port

`Sigma::apply_singlets` (`ci/gpu/src/sigma.rs`, #7756) is the product over
`fb_ci::singlets`' tables, which `fb_ci::solver`'s Davidson applies to a
solve kept in the singlets (#7758). It differs from the
prototype in one place: σ at the pivots goes straight to their elements of σ,
and `fb_ci_put_back` gives the rest, so there is no expansion kernel and no
column for σ at the pivots.

Medians of 100 alternated, synced calls in one process, one run, RTX 3080
(CUDA). The gfx1200 was not run.

| Library → port | CAS(10,10), 1 root | 2 roots | CAS(12,12), 1 root | 2 roots |
|---|---|---|---|---|
| σ, ms | 0.916 → 0.765 | 1.623 → 1.345 | 18.420 → 11.640 | 37.086 → 23.170 |
| Ratio | 1.20× | 1.21× | 1.58× | 1.60× |
| Scratch, MiB | 27.0 → 16.4 | 27.0 → 16.4 | 321.6 → 200.5 | 321.6 → 200.5 |
| σ's error, relative | 5.7e-16 | 7.1e-16 | 1.2e-15 | 1.2e-15 |

The errors are the device tests' (`ci/gpu/tests/sigma_device.rs`).

## The count

The issue's 1.89× is the packed determinants over the CSFs at CAS(12,12). It
is already against `Layout::Symmetric`, the layout the library runs, not the
full one. It holds for S = 0 only: the packed triangle holds every even S.

| | CAS(10,10) | CAS(12,12) |
|---|---|---|
| Full determinants | 63 504 | 853 776 |
| Packed determinants, the library's rows | 31 878 | 427 350 |
| Singlet CSFs, the prototype's rows | 19 404 | 226 512 |
| Packed / CSFs: the gemm's flops, today's over the prototype's | 1.643 | 1.887 |
| The gemm, Gflop a vector: today → prototype | 0.196 → 0.120 | 5.267 → 2.792 |
| An orthonormal transform of D and back of G, Gflop | 0.031 | 1.056 |

The transform's row is dense blocks, a configuration each, of its packed
determinants by its CSFs, on D's P columns and G's P + 1.

## How

The determinants of one spatial configuration, k orbitals open, carry a
singlet's coefficients as `± f(w)`: w the open orbitals' spins, and f one of
`C(k, k/2) − C(k, k/2 − 1)` couplings. Those are fixed by f at as many
**pivots**, the ballot words, `f(w) = Σ_p R[w, p] f(p)`. R is an integer
matrix that depends on k alone. Up to k = 12 its entries are at most 9 in
size, and a packed determinant is read through 2.0 pivots on average at
CAS(10,10) and 2.7 at CAS(12,12).

`E_vw` keeps the spin, so every column of D and of G is a singlet when c is:

1. **Gather**: D at the pivots alone, from the packed c.
2. **Gemm**: the library's, over the pivots' rows.
3. **Scatter**: σ at the pivots. A link that lands on another determinant
   reads G through R as it goes, so G is never held whole.
4. **Expand**: σ everywhere, from the pivots through R. One column.

Nothing is atomic. `src/singlet.rs` builds the tables on the host (0.09 s at
CAS(12,12)), and `kernels/compressed.cu` holds the three kernels.

## Measured

Medians of 100 alternated calls in one process a card, one run each. σ is
timed whole, and the parts by the same scopes as `README.md`'s, so the parts
carry a drain each. The scatter has the expansion in it.

### RTX 3080 (CUDA)

| Library → prototype | CAS(10,10), 1 root | 2 roots | CAS(12,12), 1 root | 2 roots |
|---|---|---|---|---|
| **σ, ms** | 0.822 → 0.674 | 1.640 → 1.344 | 18.337 → 11.415 | 36.685 → 22.842 |
| **Ratio** | **1.22×** | **1.22×** | **1.61×** | **1.61×** |
| Gemm, ms | 0.659 → 0.496 | 1.318 → 0.992 | 14.821 → 7.869 | 29.646 → 15.739 |
| Gather, ms | 0.107 → 0.076 | 0.214 → 0.153 | 2.164 → 1.766 | 4.331 → 3.521 |
| Scatter, ms | 0.049 → 0.106 | 0.099 → 0.212 | 1.030 → 1.625 | 2.060 → 3.274 |
| Zero, ms | 0.023 → 0.015 | 0.046 → 0.031 | 0.391 → 0.211 | 0.780 → 0.423 |
| Gemm, GFLOP/s | 298 → 241 | 298 → 241 | 355 → 355 | 355 → 355 |
| σ's error, relative | 9.7e-16 | 1.3e-15 | 8.4e-16 | 9.5e-16 |

### gfx1200 (HIP, the RX 9060 XT)

| Library → prototype | CAS(10,10), 1 root | 2 roots | CAS(12,12), 1 root | 2 roots |
|---|---|---|---|---|
| **σ, ms** | 0.767 → 0.548 | 1.470 → 1.046 | 20.679 → 11.919 | 41.270 → 23.780 |
| **Ratio** | **1.40×** | **1.41×** | **1.74×** | **1.74×** |
| Gemm, ms | 0.637 → 0.396 | 1.238 → 0.770 | 15.483 → 8.273 | 30.905 → 16.523 |
| Gather, ms | 0.098 → 0.077 | 0.191 → 0.151 | 3.455 → 2.041 | 6.904 → 4.075 |
| Scatter, ms | 0.077 → 0.146 | 0.150 → 0.286 | 1.255 → 1.522 | 2.513 → 3.035 |
| Zero, ms | 0.043 → 0.037 | 0.085 → 0.074 | 0.811 → 0.337 | 1.614 → 0.663 |
| Gemm, GFLOP/s | 308 → 302 | 317 → 311 | 340 → 337 | 341 → 338 |
| σ's error, relative | 9.7e-16 | 1.3e-15 | 1.1e-15 | 1.1e-15 |

### Launches and bytes, one root (two are twice)

| Library → prototype | CAS(10,10) | CAS(12,12) |
|---|---|---|
| Launches | 4 → 5 | 13 → 11 |
| The gemm's operands, GB | 0.028 → 0.017 | 0.537 → 0.285 |
| Gather, GB | 0.046 → 0.028 | 0.862 → 0.457 |
| Scatter and expansion, GB | 0.016 → 0.014 | 0.297 → 0.271 |
| Zero, GB | 0.014 → 0.009 | 0.267 → 0.141 |
| Tables (lists and R), GB | 0.031 → 0.045 | 0.574 → 0.750 |
| Scratch, MiB | 27.0 → 16.6 | 321.6 → 202.3 |

- **The scatter gets dearer**, 1.6× on the 3080 at CAS(12,12), at about the
  same bytes: each link reads a row's word and R's entries first.
- **CAS(10,10) gains less on the 3080** because its gemm runs at 241 GFLOP/s
  over 19 404 rows, against 298 over 31 878. Why was not looked into.

## Its domain

- **The vectors are seeded singlets**: a free draw at each pivot, the rest by
  R, normalized. The library's own σ of them is the reference, so the
  agreement checks the pivots, the signs and R as well as the kernels.
- **`README.md`'s vectors are outside it.** They are even under the spin swap
  but carry S = 2, 4, … too, and on them the prototype's σ is wrong by more
  than its own size (2.4 and 4.6 relative), as it must be.
- S = 0 of a CAS with `N_α = N_β` alone. Another spin has its own pivots,
  and a restricted space its own rows; neither was built.

## Running it

As `README.md`'s, with `compressed` for `split`:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda target/cuda/release/compressed'
```

It exits 1 when a σ is past 1e-10 relative of the library's.
