# `step_tolerances`: the carried step against its solver tolerances

Milestone 91, #4852, and #4927's τ = 1e-6 row. A dynamics step needs the
QD states' PC-QD-NEVPT2 gradients and their coupling to the accuracy the
integrator uses, not to the binary's defaults. This directory runs run 0 of `step_redundancy`'s
carried step (`[gradient] root = 0`, `[nac] states = [0, 1]`, PC,
`quasi_degenerate = true`, `sync_stages = true`) at five `[casscf]
response_tolerance` values, 1e-10 to 1e-6 with `conv_tol_grad` at the step's
own value (1e-6 with `[nevpt2_response] symmetry_gate = false`, the
Lagrangian's symmetry gate off, every other row with it on), and at four
`conv_tol_grad` values, 1e-8 to 1e-5 with
`response_tolerance` at its default, 1e-10. It shows how far each one
moves the gradient and the coupling, and what each one saves. It changes no
workspace crate.

| File | What |
|---|---|
| `tolerances.py` | Runs the sweeps (`run`) and writes the table (`table`). Standard library only |
| [`tolerances.md`](tolerances.md) | The table, the verdict and the acceptance lines |

The points are `step_redundancy`'s: decapentaene's carried step
(`converged.toml`, run here into `runs/decapentaene/converged`, then
`moved.xyz`), and L-RSB's MD step with `--lrsb <dir>`. The two sweeps share
one run, `response_tolerance` 1e-10 at the step's `conv_tol_grad`, so a
system takes eight runs.

## Running it

Build the CMake project and the release binary at the repository root
(`step_redundancy/README.md`, "Running it"). Then, under the card's lock:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  python3 experimental/step_tolerances/tolerances.py run [--lrsb .temp/nevpt2/rsb/sim]'
python3 experimental/step_tolerances/tolerances.py table [--lrsb .temp/nevpt2/rsb/sim]
```

`run` skips a run that is already in `runs/` (gitignored). `table` exits 1
when one of decapentaene's acceptance lines fails. L-RSB's rows are not
gated.

## What the table holds

Each row is compared with its sweep's tightest run. The gradient's error is
its largest |Δ| in hartree/bohr. The coupling's error is its largest |Δ|
over its own largest element. A state's phase is free from one run to the
next, so the coupling's sign is aligned to the reference's first. The row
also gives the QD energies' |Δ| and, for the three Z-vectors (the state's
Lagrangian, h_PQ's, and d^CAS + d^PT2's), the products of H̃ (the probes'
among them), the J/K passes (the `contract` scopes under the Z-vector
scopes) and the sigmas of the two solves whose log line counts them. Last
come the CASSCF's macro iterations, the probe's ρ and the seconds.

**The verdict line** names the loosest `response_tolerance` and the
loosest `conv_tol_grad` whose gradient error is at or under 1e-6
hartree/bohr and whose coupling error is at or under 1e-6 relative. The
1e-6 hartree/bohr is a chosen number, a stand-in for what a 0.5 fs
integrator needs, not a result. The whole table is printed so that another
bar can be read off it.

## The acceptance bar

The gradient is linear in the Z-vector λ: the λ term is λ · b^x, b^x the
derivative right-hand side of coordinate x. A solve stopped at a true
residual r leaves λ off by at most ‖r‖ / μ_min, μ_min H̃'s smallest
eigenvalue. So at `response_tolerance` τ the gradient moves by at most
τ ‖b^x‖ / μ_min. Decapentaene's acceptance holds each row's largest |Δg|,
against the τ = 1e-10 run, to that bar:

- **μ_min** is the probe column's Rayleigh quotient ρ, from its debug line
  (`fb_mcscf::zvector`'s "The block solve", 2.). ρ is an upper bound on
  H̃'s smallest eigenvalue that the probe drives down to it, so the bar it
  gives is the tighter side.
- **‖b^x‖** is not printed by the binary, so `run` measures it. It runs one
  CASSCF per coordinate at the τ = 1e-10 run's point, moved 0.01 bohr, and
  started from that run's orbitals and CI. Its first macro iteration's ‖g‖
  is the CI-relaxed orbital gradient there: 0.01 ‖b̃^x‖ to first order,
  with the CI rows taken out as H̃ takes them out. The point's own ‖g‖ is
  under the step's `conv_tol_grad`, 1e-4 of the difference. The bar takes
  the largest over the 3N coordinates.

The tightest run's QD energies must also equal `step_redundancy`'s
`redundancy.md` run 0 within 1e-10 hartree. Not gated: the `conv_tol_grad`
rows (no bound by analysis, since they move the point), the L-RSB rows and
the seconds.

## The verdict (decapentaene, one H100)

From [`tolerances.md`](tolerances.md), against the 1e-6 bars:

- **`response_tolerance` 1e-6**, run with `[nevpt2_response]
  symmetry_gate = false`, is the loosest that holds. With the gate on the
  binary refuses it: the Lagrangian's symmetry gate finds X^L's
  active–active block asymmetric by 2.7e-8, past its 1e-8 (#4921). With the
  gate off the gradient moves by 3.5e-8 hartree/bohr and the coupling by
  5.5e-8 relative. The three Z-vectors take 69 products of H̃ instead of 88,
  and 145 J/K passes instead of 183: 2.31 s against the 1e-9 row's 3.03 s.
- **`response_tolerance` 1e-7** is the loosest with the gate on. The
  gradient moves by 6.2e-9 hartree/bohr and the coupling by 1.5e-8
  relative, in 73 products and 153 J/K passes (2.53 s). So 1e-6 saves 4
  products, 8 J/K passes and about 0.2 s more than 1e-7, at the price of
  the gate.
- Every response row is far inside its conditioning bar τ ‖b^x‖ / μ_min.
  That bar is 5.2 τ here (‖b^x‖ 1.128, ρ 0.2179), and the error is 0.004
  to 0.012 of it (0.007 at 1e-6), since Cauchy–Schwarz on λ · b^x is a
  loose bound.
- **`conv_tol_grad` 1e-5** holds too, with the gradient 1.3e-8 and the
  coupling 1.8e-7 relative from the 1e-8 run. The carried CASSCF takes 4
  macro iterations at 1e-5, 1e-6 and 1e-7 alike, so the looser value saves
  under 0.1 s here. At 1e-8 it takes 5.
- The tightest run's QD energies equal `redundancy.md`'s to 6.8e-13
  hartree.

The seconds are not gated. The τ = 1e-10 run's Z-vectors took 4.36 s, the
others 2.3 to 3.1 s. It is the sweep's first run, straight after the
converged one, and the `conv_tol_grad` 1e-8 run, the same Z-vector work,
took 3.08 s, so the savings above are read against the 1e-9 row.

L-RSB's rows were not run (about 30 minutes of the card): its inputs are
on the VM, and `run --lrsb` adds them.

One H100 80GB HBM3 (CUDA), the card's lock held with no other process on
it, `[resources] host_compute_threads = 6`, every row and the b^x runs
from one release binary built at d760125dd. HIP was not run.
