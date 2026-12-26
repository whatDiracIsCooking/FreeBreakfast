# The carried step on HIP

The carried step of [`workstation.md`](workstation.md)'s stand-ins on the
gfx1200 (RX 9060 XT, 16 GB), against the RTX 3080's same runs (#7115). Before
this page no run of these harnesses had used HIP since the ports of
milestones 90 to 121. The row tables, a column a card, are in
`workstation.md`, [`workstation_walks.md`](workstation_walks.md),
[`workstation_rhs.md`](workstation_rhs.md) and
[`workstation_solves.md`](workstation_solves.md).

- **The runs:** the whole path (`converged`, `earlier`, `previous`, `step`,
  `cold`) made on the gfx1200 from its own `converged`, not carried from the
  3080's. One run each, one hold of the card's lock a run, the release binary
  at f1f255547, the 3080's commit.
- **One run was made twice.** The L-RSB geometry's first `step` failed the
  ledger's own line: its unnamed host time was 1.013 s, against 1 s. 0.504 s
  of it was the zero of E[W] backwards' outputs, which `scopes_5410.patch`
  gives a row. The `step` here is a second run, at f1f255547 with that patch,
  which only adds trace scopes; its rest rows are 0.507 s. The first run is
  kept as `runs/lrsb-cas8/hip/step-unscoped`. Its gradients and coupling
  pass the bars below too (8.4e-11 hartree/bohr, 1.1e-9).

## The numbers agree

The gfx1200 against the 3080, the bars #4969's: 1e-6 hartree/bohr on both
states' gradients, 1e-6 of the largest component on the coupling, its sign
aligned.

| System | Run | Max \|Δg\|, hartree/bohr | Coupling, relative | Max \|ΔE\|, hartree (not gated) |
|---|---|---:|---:|---:|
| Decapentaene CAS(10,10) | `cold` | 4.3e-10 | 2.8e-9 | 5.2e-12 |
| | `step` | 1.1e-9 | 3.2e-10 | 2.0e-11 |
| The L-RSB geometry, CAS(8,8) | `cold` | 1.6e-10 | 7.1e-10 | 9.8e-12 |
| | `step` | 8.5e-11 | 1.2e-9 | 1.4e-12 |
| PSB3 CAS(6,6) | `cold` | 4.9e-12 | 3.8e-10 | 1.4e-12 |
| | `step` | 4.7e-11 | 8.1e-10 | 1.7e-12 |

`ledger.py table` exits 0 for each system with the gfx1200 column in. The
solvers walk the same way on both cards: every `step` has the same macro
iterations, Hessian products, J/K passes and Z-vector products, and the
Z-vector sigmas differ by one, on decapentaene and the L-RSB geometry.

## The claims

The gfx1200's default cap is 11.65 GiB, the 3080's 4.8 GiB, or 8000 MiB
written for the L-RSB geometry. Each `step`'s grants:

| Claim, in rank order | Decapentaene, 3080 | gfx1200 | The L-RSB geometry, 3080 | gfx1200 |
|---|---:|---:|---:|---:|
| `EriRows` | whole | whole | whole | whole, 2.71 GiB |
| `LambdaCore` | whole | whole | 41 of 89 | whole, 2.72 GiB |
| `BMoCorners` | whole | whole | none | whole, 1.48 GiB |
| `BMoWhole` | whole | whole | none | none |
| `GammaStores` | 178 of 200 | whole | none | none |
| `LambdaRest` | none | whole | none | none |

PSB3's claims are whole on both cards. At the L-RSB geometry the next claim,
`BMoWhole`, is one unit of 5.40 GiB, which the cap no longer holds, so every
rank after it is given nothing: `finish` is strict. 0.9 GiB of the cap is
left ungranted.

## The seconds, not gated

| `step` | 3080, s | gfx1200, s | Ratio | Blocked in a sync, 3080 | gfx1200 |
|---|---:|---:|---:|---:|---:|
| Decapentaene | 27.2 | 37.7 | 1.39 | 82 % | 93 % |
| The L-RSB geometry, CAS(8,8) | 692.4 | 827.6 | 1.20 | 93 % | 80 % |
| PSB3 | 6.1 | 9.6 | 1.58 | 72 % | 81 % |

The largest rows of the L-RSB geometry's `step`:

| Row | 3080, s | gfx1200, s | Ratio |
|---|---:|---:|---:|
| The class walks backwards | 306.0 | 353.8 | 1.16 |
| The derivative pass | 93.0 | 107.0 | 1.15 |
| The CASSCF | 49.1 | 86.3 | 1.76 |
| The state's right-hand sides | 53.6 | 67.9 | 1.27 |
| E[W]'s walk forward | 51.5 | 49.0 | 0.95 |
| The Lagrangian's Z-vector | 40.8 | 42.6 | 1.04 |
| h_PQ's right-hand sides | 29.2 | 37.2 | 1.28 |
| h_PQ's Z-vector | 24.5 | 25.6 | 1.05 |
| H̃'s point | 11.6 | 22.5 | 1.94 |

- **Holding B's corner rows did not make the walks faster.** The 3080 spends
  217 s of its walks in waits inside fetches of B. The gfx1200 copies those
  rows on the card and waits 0 s there, but takes 354 s over the same walks.
  The two cards differ in more than the claims, so this does not split the
  3080's 217 s. It does say the fetch rows are no measure of the bus.
- **Compare classes, not rows.** The same work moves between rows with the
  grants: Srsi's reverse is 137 s on the 3080 and 171 s here, and Sijrs' 139 s
  and 145 s, though their "own" rows differ a hundredfold.
- **Sijrs' reverse holds 100 s of host time outside any sync here**, against
  5 s on the 3080. It is most of why the gfx1200's step is only 80 % blocked.
  #4104 saw the same signature on this card when a full device queue made the
  host wait in its enqueues. That this is the same is not shown here.

## The other backend's build

`CROSS_CHECK_BACKEND=HIP devtools/cross-backend-check.sh`, with this branch's
kernel libraries: `cross-backend-check: PASS (HIP compiles: the kernel
libraries with preset hip)`. No run failed, wedged or gave a wrong number, so
no reproducer is filed.

## Verdict

| Row | Verdict |
|---|---|
| The carried step on the gfx1200 | works: every gradient and coupling is the 3080's within 1.1e-9 and 2.8e-9. Nothing to port |
| Its speed | not gated: 1.2 to 1.6 times the 3080's seconds a step |
| Sijrs' 100 s of host time | not settled here: a count of its launches against the queue's depth would settle it (#7114's utilisation samples, on this card) |
| Full L-RSB on the gfx1200 | not run: it plans at the default cap (`workstation.md`) |
