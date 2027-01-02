---
name: test
description: >-
  Run this repo's two suites the right way and interpret the result honestly —
  the workspace's tiers (tier 4 on a card: the push gate, devtools/test.py push,
  or by hand devtools/test.py pr over the uncommitted tree; tiers 1 to 3:
  devtools/test.py link-free, CI's) and the Python tier (pytest, fast/slow
  split) — pick the tier, use the right worker count for host vs container,
  and ALWAYS audit what skipped before calling a run green.
  Use when the user asks to run tests, check a change, or verify an edit.
---

# Running tests, and trusting the result

The one rule that matters: **a green run is meaningless until you read the skip
list.** Tests that need a tool or a device the environment lacks skip
*silently*, so "all passed" can mean "the tests that would have caught this
never ran." Always pass `-rs` and read the reasons, and read tier 4's skip
list. On a bare host that is the *normal* case here — the whole toolchain
lives in the GPU image.

## Two suites, and neither covers the other

| | the workspace (cargo) | `tests/pytest/` |
|---|---|---|
| Runner | `cargo test` via `devtools/test.py` (`link-free`: tiers 1 to 3; `push` / `pr`: tier 4) | `pytest` |
| Tests | each crate's cases; device cases `#[ignore = "tier 4: needs a GPU"]` | the Python-side suite: tooling, references, the live BSE download test |
| Needs | cargo; tier 4 also cmake, the GPU toolkit and a card | a venv |
| Gated by | CI's `link-free` (tiers 1 to 3) and the push gate (tier 4, a push touching the workspace) | CI's `test` |

**Which one a change needs is not negotiable by convenience.** A change to
the workspace is verified by its cargo tiers and by nothing else. **The C++ tree is
not on main** (#2074): it lives on at the `cpp-final` tag, whose own `devtools/test.py pr --cpp` builds and tests it.
Say which suite you ran.

## The gates: `devtools/test.py`

`devtools/test.py` is the one entry point, a subcommand per gate
(`docs/testing.md` "Gates", whose table says which check lives where). Each
check has one enforcing home: CI runs lint, `cargo-lint`, tiers 1 to 3
(`link-free`) and the fast pytest set; `push`, what `git push` runs, is
tier 4 alone, the one gate on a card. `pr` is no gate: push's tier 4 by
hand, over `origin/main...HEAD` and the uncommitted tree, for a check
before the commit. Nothing requires it; a PR quotes the push gate's log.

```bash
devtools/test.py pr                        # tier 4 (if the workspace changed), `auto` preset
devtools/test.py pr --preset default       # pin the CUDA card for tier 4
devtools/test.py pr --preset hip           # pin the HIP card
devtools/test.py pr --all                  # tier 4 over every crate that links
devtools/test.py pr -j 8                   # parallel compile jobs (BUILD_JOBS)
devtools/test.py push --dry-run            # whether a push runs tier 4, and over which crates
devtools/test.py link-free                 # tiers 1 to 3, as CI's link-free job runs them
devtools/test.py cargo-lint                # cargo fmt --check + clippy + cargo check on every member (CI's lint)
```

**`test.py` always makes the slow cases return at once** (it exports
`FREE_BREAKFAST_FAST_TESTS=1`; `docs/testing.md` "Slow cases"), and
libtest counts such a case passed: the `slow cases skipped` line beside each
count says so. There is no flag on `test.py` that turns them back on.

```bash
devtools/test.py nightly                   # origin/main, nothing skipped
```

The **nightly** is the un-skipped run of pytest and the cargo half (tiers 1
to 4): a timer on
this box runs it on a clean checkout of `origin/main` and records it on
`metrics` (`docs/testing.md` "The nightly"). By hand it tests `origin/main`,
not your branch (`--rev` names another commit).

### Which card: `auto`

The default preset is **`auto`** (`CMAKE_PRESET` in `devtools/config.sh`).
Several sessions usually test at once and one backend passing is normally
enough, so `auto` picks the live card no other run holds, then the lowest
load (max of compute % and VRAM %), and prints why:

```
gpu: auto -> hip (hip) [ cuda=load:97%,vram:31%,held hip=load:0%,vram:2%,free ]
```

A card counts as live only if its device nodes and compiler both exist, so in
the single-backend `cuda`/`hip` containers `auto` is just that backend. Tier
4 builds the CMake project for that backend (`build-cuda` or
`build-hip`), and its tests then hold the WHOLE card (the `GPU_LOCK_DIR`
locks `with_gpu_card` in lib.sh takes; `test.py` takes the same files with
`fcntl.flock`): **one run per card**, because two runs sharing the 10 GB 3080
ran it out of memory and bought no speed. It waits, printing why and how many runs are ahead (the
waiters take the card in the order they asked), while
another run holds the card, and then while the card's VRAM is at or above
`GPU_FOREIGN_VRAM_PCT` (20%) -- memory held by something that takes no lock,
such as a binary run by hand. That second wait ends when the reading drops or
the card has sat idle for a minute; on a card whose idle reading is over 20%,
set `GPU_FOREIGN_VRAM_PCT` above it (`docs/testing.md`, "Reading a gate's
run"). Build a hand run with `--no-run` before taking the card. Compute load
never makes a run wait. The two cards never block each other.

**Report the preset the run resolved to**, not `auto` — the
`test.py pr PASS  rev=…  preset=…` line and the log name carry it. Pin a
backend with `--preset` when it matters: a change touching a `.cu` needs
**both** `--preset default` and `--preset hip` (or
`devtools/cross-backend-check.sh` for the side you did not run), because nvcc
passes code that clang rejects.

Run it **inside the container**, which is where the toolchain is:

```bash
devtools/devcontainer.sh shell -c 'devtools/test.py pr'
```

Things that will bite:

- `CMAKE_CUDA_ARCHITECTURES=native` queries a live device **at configure time**.
  No GPU, no `build-cuda`.
- With no device visible, tier 4 lists every device case as skipped and the
  gate still passes. Read `tier 4 skipped N case(s) (<why>)` before calling
  it verified, exactly as with `pytest -rs`.
- Every `pr` run tees to `.slow-tier-reports/pr-<stamp>-<rev>-<preset>.log`
  (`push-…-tier4.log` for the push gate, `nightly-…` for the nightly;
  `link-free` to `target/link-free.log`) and `pr` appends its PASS/FAIL line to `summary.log`. Quote the log
  path when reporting a failure; it has the compiler diagnostics that the
  summary does not.

## The Python tier: pick the tier

The fast/slow split is the spine of this repo's tooling — the fast marker
expression lives in `devtools/config.sh` (`FAST_TEST_ARGS`), not in
`pyproject.toml`, so an explicit `pytest -m slow` still works.

```bash
pytest -m "not slow" -n auto -rs          # the iteration loop — default to this
pytest -m "not slow" -n auto -rs -k name  # narrower
pytest -m slow -n auto -rs                # the expensive tier alone
pytest -n auto -rs                        # everything: what the nightly runs
```

**Default to the fast tier** unless the user specifically asked for the
expensive one. Before running the whole suite, check what it costs — a slow
tier is slow by construction.

## Host vs container — the worker count differs

- **Host:** `pytest -m "not slow" -n auto -rs` from the repo root.
- **Container:** `devtools/devcontainer.sh test` runs the config's `TEST_CMD`
  with `-n $JOBS -rs` and the fast marker inside. `JOBS` defaults to 8 rather
  than `auto` on purpose — several worktree containers each claiming every core
  is how a box ends up thrashing — and every config value honours an
  environment override, so give a concurrent run its own count on the *host*
  side of the call:

  ```bash
  JOBS=4 devtools/devcontainer.sh test        # -> pytest -n 4 -rs -m "not slow"
  devtools/devcontainer.sh test -k some_test  # extra pytest args pass through
  ```

  Passing your own `-m` suppresses the fast marker (which tier runs is then
  your call); anything else is appended after the defaults.

  `JOBS` bounds pytest and nothing else. To bound the *container* — so a
  concurrent run in another worktree cannot steal the cores, and a timing
  number means something — pin it with `CPUSET`/`CPUS` on `up`; see the
  `devbox` skill.

The container runs *more* tests than the host, and that is the whole point
here: cases that need a tool only the image has skip on a laptop, so a clean
host run routinely has that coverage missing rather than passing.

## The second marker: `gpu`

`pyproject.toml` declares two markers, and only one of them is part of the
tier split:

- `slow` — the tier boundary. Minutes-long, big machine, compiler, GPU or
  network.
- `gpu` — needs a device. These skip on any host without `nvidia-smi`, silently
  unless you passed `-rs`. **This is the marker that makes a laptop run look
  green.**

## After the run: audit the skips, then the workers

1. **Read the `-rs` skip reasons.** Separate the expected ones (a test
   reporting a measurement, a case that does not apply here) from "that
   toolchain is absent and its coverage did not run" — and say the latter
   explicitly rather than claiming the change is verified.
   `devtools/doctor.sh` reports the whole tool list in one command (the
   `doctor` skill turns each of its findings into a fix).

2. **If you interrupted a container run, check for orphaned workers.** Killing
   `devtools/devcontainer.sh test` on the host kills only npx — the pytest
   master and its xdist workers keep running inside at 100% CPU, and nothing
   tells you; the next run just comes out slower and you measure *that*:

   ```bash
   devtools/devcontainer.sh shell -c "ps -eo pid,pcpu,cmd --sort=-pcpu | head"
   ```

   `pkill -f pytest` reaches only the master (a worker's command line is a bare
   `python3 -u -c import sys;...`), so kill the workers **by PID**.

## What to report

Say **which suite** ran, which tier of it, how many passed, and what skipped and
why. "N passed, M skipped — all M because <tool> is absent, so <what that
covers> was not verified here" is an honest result; "all green" on the same run
is not.

And say what did *not* run at all. A pytest-only result on a change to
the workspace should be reported as exactly that: "the Python tier passes; the
cargo tiers did not run here (no cargo on this host), so the change is
unverified." That sentence is the difference between a useful report and a
misleading one.
