# Testing strategy

This is the test infrastructure around `rust/` and the Python tooling: the
gates, how to read their runs, the nightly and its records. `rust/`'s own
test design, its tiers and what each crate's cases may assume, is
`rust/docs/testing.md`; this page is the machinery that runs it.

**The C++ tree is not tested from here.** It lives on at the `cpp-final` tag
(README.md, "Building the C++ tree"), and that tag's own `devtools/test.py pr
--cpp`, configs and containers build and test it, as they did on the day it
was frozen. Main's gates have no C++ half (#2075): `--cpp` and the options
that acted on the C++ build are argparse errors, not flags that do nothing.

## Gates

A gate is named by **when it runs**, not by what it contains.

| Gate | When | Runs | Budget |
| --- | --- | --- | --- |
| `push` | `git push`, by pre-commit's pre-push stage | the Python half when the push touches `.py`, the cargo half when it touches `rust/` (and then not the Python half for those paths). Python: the fast set. Cargo: tiers 1 to 3, then tier 4 of the affected crates (clippy and rustdoc, then their tests on the card) | under 5 min on a busy card |
| `pr` | by hand before opening a PR; `milestone-run` requires it | Cargo: tiers 1 to 3, then tier 4 of the affected crates (`--all`, every crate's), when `origin/main...HEAD` or the uncommitted tree touches `rust/` (`--only cargo`, whatever it touches). Python: the fast set | under 5 min on a busy card |
| `nightly` | a timer on this box | everything, unskipped: the whole pytest suite, and the cargo half as `pr --only cargo --all` with its slow cases (#1459) | none; it has the night |

**The single-backend rule holds for all three.** A gate runs on one card, and
which one is printed in its result line. No gate runs both backends unless
asked. The nightly is **CUDA**, because production numbers are CUDA and
because an unattended HIP run on the gfx1200 can wedge the card (#477).
`devtools/cross-backend-check.sh` is the by-hand cover for the other backend:
a compile of rust/'s kernel libraries through clang `-x hip`, which is the
one portability hole a single-backend run cannot see. Run it whenever a
change touches a `.cu`.

**A path under `rust/` fires the cargo half and nothing else**, whatever it
is: Rust, a `.cu`, its own CMake project, a doc, its one `.py` (a by-hand doc
tool). The Rust rebuild is not Python the tree tests (`CARGO_FILES` in
`devtools/test.py`; `devtools/rust-bindings.py` fires it too, beside the
Python half, since `fb-device-check` runs it). A path under `src/` fires
nothing. The cargo half is tiers 1 to 3 of `rust/docs/testing.md`, "What
runs when", and needs no card: `cargo test`, in debug so every contract is
on, over the workspace members that build without any native library, then
`cargo doc` with warnings denied over the same members. The list is not
written down: a member qualifies when no package in its own `cargo tree`
(normal, dev and build edges) declares `links`, which `wwr-sys` and every
kernel library's `-sys` crate do. No member links a library only through a
default feature (`fb-doc-check` holds that), so one feature set serves. It
builds in `rust/target/link-free`, prints each test binary's counts, and
skips, exit 0, where cargo is absent.

**Tier 4, the tests on a card, follows once tiers 1 to 3 pass.** It builds
`rust/`'s own CMake project for the backend of the gate's preset
(`rust/build-<backend>`, configured the first time), then, in
`rust/target/<backend>` with `FB_RUST_BUILD_DIR` set, over the affected
crates that link the library: each changed file's crate and its reverse
dependents, read from `cargo metadata`, less those whose graph declares
no `links` (their tests ran in tier 3). A module's `kernels/`
select its own `-sys` crate and that crate's dependents, `rust/docs/` none, and any other file
under `rust/` outside every crate selects them all, `clippy.toml` and the
workspace `Cargo.toml` (its `[workspace.lints]`) among them; `pr --all`
does too. First `cargo clippy --all-targets -- -D warnings` over those
crates, before the card is taken: `cargo-lint` (below) cannot build a crate
that links, so this is the one gate of the workspace lints
(`undocumented_unsafe_blocks`, `missing_panics_doc`, `missing_docs`,
`clippy.toml`'s `disallowed_methods`, …) on them. It prints `tier 4 clippy:
ok (Ns)`, or `tier 4 clippy: FAILED` with the lint's tail, and a failure
runs no test. Next `cargo doc --no-deps` over the same crates with
`RUSTDOCFLAGS=-D warnings`, still before the card: the tiers-1-to-3
`cargo doc` documents only the link-free members, so this is the one gate of
rustdoc's lints (a broken or redundant intra-doc link, #1593) on the crates
that link. It prints `tier 4 rustdoc: ok (Ns)`, or `tier 4 rustdoc: FAILED`
with rustdoc's tail, and a failure runs no test either. Then, holding that
card, `cargo test` over the same crates, one test thread. A device case is
declared on the case, `#[ignore = "tier 4: needs a GPU"]`, so a plain
`cargo test` lists it as ignored with that reason. The gate asks wwr
(`wwr_get_device_count`, in a child, under the lock) whether it sees a
device, passes `--include-ignored` only if it does; a case that needs a
second device, `#[ignore = "tier 5: needs two GPUs"]` on a `tier5_` function,
runs only if it sees two, and with one is skipped by that name
(`--skip tier5_`) and listed by a second, build-free `--list` call. After the
counts it prints one list, `tier 4 skipped N case(s) (<why>)`, every case
that did not run with its binary and reason, or `tier 4 skipped: none`. No
device visible is a skip, exit 0; a failing case fails the gate. Where cmake
is absent, tier 4 is skipped whole with a line saying so.
`rust/docs/testing.md` "Selecting GPU tiers in cargo" has the rule.

At commit, a change under `rust/` runs `devtools/test.py cargo-lint`: `cargo
fmt --check`, and `cargo clippy --all-targets -D warnings`, over the
link-free members only; CI's `lint` job runs it too. A crate that links is
linted by tier 4. `rust/Cargo.lock` is tracked, and every one of those cargo
calls but `cargo fmt` passes `--locked`, so a manifest change committed
without its lock update fails the gate, loudly, as `uv sync --frozen` does
for `uv.lock`.

## Acceptance criteria: one run, a bar from analysis

This applies to every issue's `## Acceptance`, every test's assertion, and
every flake fix. Comp-chem packages validate the same way.

- **One run against a fixed bar set by analysis.** The algorithms are
  deterministic. The only run-to-run variation on a GPU is the order of atomic
  sums, which is bounded, at about √N·ε. So a bar comes from that bound, a
  solver tolerance, or a conditioning estimate, written down where the bar is
  set. It never comes from a spread measured over repeats.
- **No repeat counts, ever, as acceptance.** That rules out "N consecutive
  passes", "passes 20 times" and "replay 50×". A pass streak is neither
  necessary nor sufficient: a race that fails 1 run in 30 passes 20 runs in a
  row about half the time, and a correct fix needs no streak to show it.
- **Repeated runs are for diagnosis only.** Rerunning a flaky case until it
  fails, to capture a failing instance or its input, is legitimate. It
  belongs in the investigation, and its numbers go in the PR as evidence. It
  never goes in Acceptance.
- **A flake fix is accepted like any other fix.** Find the cause by analysis,
  usually of a captured input. Then assert the fix in one run on that input,
  for example a unit test feeding the captured matrix, plus the suite that
  flaked, plus unchanged goldens.
- **Criteria must be necessary and sufficient.** Drop a check that another
  check implies, and list what was dropped under "Not gated (implied: …)", so
  nobody re-adds it. Close any gap where every check could pass on a wrong
  result.
- **If the bar can't be met, report the numbers. Never move the bar.**

## The entry point: `devtools/test.py`

`devtools/test.py push`, `pr` and `nightly` (#981, #985), and `cargo-lint`.

```bash
devtools/test.py push       # what the pre-push hook calls
devtools/test.py pr         # before a PR
devtools/test.py nightly    # what the timer calls (#985)
```

`devtools/test.py --help` lists every flag. The ones worth knowing:

```bash
devtools/test.py push --dry-run              # which halves this push would run
devtools/test.py nightly --dry-run           # the night's phases, nothing run
devtools/test.py pr --preset hip             # pin a card
devtools/test.py pr --only cargo --all       # the cargo half, every crate's tier 4
```

- **`push` dispatches on the diff.** It reads the pushed range from
  pre-commit's `PRE_COMMIT_FROM_REF...PRE_COMMIT_TO_REF` (by hand,
  `origin/main...HEAD` and, when the tree is dirty, its staged, unstaged and
  untracked non-ignored files, with a line saying so (#1502); a submodule is
  its own path, never the files in it), runs the Python half when a `.py`
  changed and the cargo half when a path under `rust/` did, and runs nothing
  for a docs-only push. The hook in `.pre-commit-config.yaml` is `always_run`
  with no `files:` filter, so the dispatch is written down once, in
  `test.py`. A push of a whole history carries no range, and runs both
  halves; so does a range git cannot read under the hook (a shallow clone),
  with a line saying so. By hand, a range it cannot read (no `origin/main`)
  exits 2 and names the fetch that fixes it.
- **`pr` runs the fast pytest set** (`FAST_TEST_ARGS` over `PREPUSH_PATHS`,
  the same set `push` runs), after the cargo half when the branch touches
  `rust/`. It logs to `.slow-tier-reports/pr-<stamp>-<rev>-<preset>.log` and
  appends its result line, `test.py pr PASS  rev=…  preset=…  stamp=…`, to
  `summary.log`. `push`'s cargo half logs to `push-<stamp>-<rev>-cargo.log`.
  `rev` is `+dirty` when tracked files differ from HEAD (lib.sh `tree_rev`).
- **The preset names the card.** A `GPU_HIP_PRESETS` name (`hip`) is the HIP
  card, any other (`default`) the CUDA one; tier 4 builds `rust/build-hip` or
  `rust/build-cuda` for it. **Report the preset the run resolved to**, not
  `auto`. `auto` picks the least-loaded live card and prints
  `gpu: auto -> <preset> (<backend>) [ <each card's load> ]`.
- **Standard library only.** It is the push hook on the host and in the
  container, so it must run under a bare `python3`, with neither `.venv` nor
  `/opt/venv` present. It still finds pytest through `VENV_PATHS` to run the
  Python half, as the shell tools' `find_tool` does.
- **`devtools/config.sh` stays the one home of its values.** `test.py` reads it
  by evaluating it in bash and reading back the variables it needs, so a value
  is never written down twice, and an environment override (`BUILD_JOBS=8`)
  still wins as it does for every shell tool.
- **lib.sh's functions are called, not copied:** `gpu_auto_preset`,
  `tree_rev` and `gpu_card_mem` run in bash.
- **The card lock is shared with the shell tools.** `with_gpu_card` in
  `devtools/lib.sh` holds `flock(1)` locks under `GPU_LOCK_DIR`. `test.py`
  takes the same files with `fcntl.flock`, which is the same kernel lock, so a
  `test.py` run and a `kernel-compile-watchdog.sh` run still exclude each other.

## Reading a gate's run

**A green run means nothing until you know what skipped.**

- Cargo: tier 4 prints every case that did not run, with its reason, in one
  list after its counts (`tier 4 skipped N case(s) (<why>)`). With no device
  visible, every device case is in it and the gate still passes: read the
  list, not the PASS.
- Python: always pass `-rs`. Without it the suite looks identical on a GPU box
  and a laptop. Both gates pass it.
- `FREE_BREAKFAST_FAST_TESTS` makes a slow cargo case return at once
  (`rust/docs/testing.md`, "Slow cases"); libtest counts it passed, and the
  `slow cases skipped` line beside each count says so. Both gates set it, and
  no flag turns it off; `test.py nightly` is the un-skipped run, and it
  unsets it.
- **A card can be enumerated and still run nothing**, in which case wwr sees
  no device and tier 4 ignores every device case. The AMD one wedges with
  `amdgpu` still bound and the KFD node still listing it, while HIP returns
  `hipErrorNoDevice`; `devtools/doctor.sh`'s `gpu devices` section reads the
  PCI device's runtime-PM state and warns rather than reporting the card `ok`,
  on both sides of the host/container split. The cause is host-side (a reboot
  fixes it), so believe doctor over the enumeration.
- **A card can also wedge mid-run** (gfx1200, #477): every process on it
  spins in a HIP sync and prints nothing. When a gate hangs in a device case,
  suspect the card before the case, and rerun the gate on the other backend.

**The card is held for tier 4's tests**, by the lock files under
`GPU_LOCK_DIR` (`with_gpu_card` in `devtools/lib.sh` for the shell tools,
`fcntl.flock` on the same files in `test.py`). A relative `GPU_LOCK_DIR` sits
under the main checkout and an absolute one is used as given, so a worktree
container can name the shared directory directly (`GPU_LOCK_DIR=/home/...`)
rather than climbing to it with `../`. A gate waits, saying so, while
another run holds the card, and then while the card's VRAM is at or above
`GPU_FOREIGN_VRAM_PCT`, which is memory held by something that takes no lock.
Compute load never makes it wait. The two cards never block each other.

## The nightly

**Today (#985):** `devtools/test.py nightly`, run on this box by a systemd user
timer, `devtools/systemd/free-breakfast-nightly@.timer`.

1. **Check out `origin/main` clean** in `NIGHTLY_WORKTREE`
   (`.claude/worktrees/nightly` under the primary checkout), after a
   `git fetch origin`. It is a detached worktree, made on the first night. Each
   later night resets it: tracked changes and untracked files go, in the
   submodules too, and ignored files stay, so the build directories are still
   warm. It never runs in the primary checkout, which may be mid-edit.
   `--rev` tests another commit.
2. **Run that checkout's own `test.py`**, so what runs is the code under test,
   not whatever the primary checkout has. Everything below is that run.
3. **Run the whole pytest suite**, `slow` included, with no
   `FREE_BREAKFAST_FAST_TESTS`.
4. **Run the cargo half** (#1459), as `pr --only cargo --all` runs it but with
   no `FREE_BREAKFAST_FAST_TESTS`, so the slow cases run
   (`rust/docs/testing.md` "Slow cases"): tiers 1 to 3, then every crate's
   tier 4 (its clippy and rustdoc, then its tests on `--preset default`'s
   card, under its lock; a held card is waited for, never shared).
   Its counts, per test binary and in total, go to the log beside a
   `slow cases run` line for each `cargo test`; its totals and the count of
   tier-4 cases that did not run go onto the summary line, those cases each
   named with its reason just above it; and every case either `cargo test`
   reported goes into the record (see "Metrics"). Its failure fails the
   night.
5. **Record the run** (see "Metrics"), pass or fail.
6. **File the night's issue** ("Failures open an issue" below): a failure
   opens or comments on it, a pass closes it.

It logs to `<primary>/.slow-tier-reports/nightly-<stamp>-<rev>-default.log`,
with pytest's report in `<log>.results/`, and appends
`test.py nightly PASS  rev=…  preset=default  mode=nightly  stamp=…  cargo=P/F/I  cargo-skipped=N  metrics=…`
to `summary.log`, with `issue=…` after it when the night filed one. `cargo=`
is the cargo half's passed, failed and ignored over both its `cargo test`
runs (libtest counts a slow case as passed either way; the `slow cases run`
lines say it ran). `cargo-skipped=` is how many tier-4 cases did not run,
which is 0 unless wwr saw no device; the `cargo tier 4 skipped:` lines
printed just above the summary name each. `mode=nightly` names the log
(`nightly_stale.py` rebuilds its path from it). The exit status is the first
failing phase's. `devtools/test.py nightly --dry-run` prints the phases and
what each runs, and fetches and runs nothing. A `--rev` run's summary line
carries `ref=REF`, so it is never mistaken for the timer's night.

### How to tell it ran

A passing night makes no noise, and neither does a night that never ran: the
box off at 02:30, the combined devcontainer down, a broken unit (#1120's exited
127 in 6 ms). The signals, cheapest first:

- **The summary line**, the newest `test.py nightly` line in
  `<primary>/.slow-tier-reports/summary.log`.
- **The `metrics` record**, its `metrics=` commit on the box's local `metrics`
  branch ("Metrics" below).
- **systemd, on the host:** `systemctl --user list-timers "$unit.timer"` for
  the last and next fire, and
  `journalctl --user -u "$unit.service" --since yesterday` for what it did.
- **The `nightly` issue**, which is opened only by a night that ran and failed.

**The staleness check** (#1127, `devtools/nightly_stale.py`) reads the first of
these for you. `devtools/doctor.sh` reports it under `nightly`, and
`test.py push` and `pr` print it as one `WARNING nightly:` line at the end, and
never fail on it. It warns when the newest timer night, any result, is older
than `NIGHTLY_STALE_HOURS` (36, `devtools/config.sh`), or is a FAIL, and says
"no nightly has run here" when there is none but the timer is installed. Lines
with `ref=`, or the C++ tree's old `run=reduced`, do not count. With no line
and no timer unit, a VM or another box not meant to run the nightly, it is a
note, not a warning. On the host, doctor also shows the timer's last and next
trigger, and the service's last result when it is not `success`; in the
container there is no systemd user manager, and it says so.

- **It reads the primary checkout's** `summary.log`, from any worktree, since
  that is where the nightly writes it. A worktree's own reports directory holds
  only its `pr` runs.
- **A night's time is its log's mtime**, the end of the run, where the log is
  still there, else its `stamp=` as local time. The host and the container keep
  different time zones, and the mtime means the same in both.

### Installing the timer (host only)

The timer is a systemd **user** unit on the **host**: the container has no
systemd user session. The service enters this checkout's **combined**
devcontainer with `devtools/devcontainer.sh --combined shell -c`, because the
toolchain lives there. It never starts or rebuilds the container: if it is not
running, `shell` refuses, naming `up`, and the night fails loudly. Both units
are templates whose instance is the primary checkout's path, so nothing in them
names a machine or a user. From the primary checkout, on the host:

```bash
systemctl --user link "$PWD/devtools/systemd/free-breakfast-nightly@.service"
systemctl --user link "$PWD/devtools/systemd/free-breakfast-nightly@.timer"
unit="free-breakfast-nightly@$(systemd-escape --path "$PWD")"
systemctl --user enable --now "$unit.timer"
loginctl enable-linger "$USER"     # run with nobody logged in
systemctl --user list-timers "$unit.timer"
```

- **A first run by hand**, to see it work before it runs unattended:
  `systemctl --user start "$unit.service"`, then
  `journalctl --user -u "$unit.service" -f`.
- **It fires at 02:30** local time (`OnCalendar`). A night missed while the box
  was off is not caught up at boot (`Persistent=false`).
- **The service runs a login shell** (`bash -l`), for the `PATH` that finds
  `npx`, the devcontainer CLI. `TimeoutStartSec=16h` is a backstop only.
- **Stopping the unit stops the CLI, not the run:** `devcontainer exec` is an
  attach, and the run carries on in the container.
- **After editing a unit**, `systemctl --user daemon-reload`. To remove it,
  `systemctl --user disable --now "$unit.timer"`.

### Failures open an issue

**Today (#986):** the nightly's last step, `devtools/nightly_issue.py`, run
through `gh`.

- **A failed night opens an issue** labelled `nightly`, titled
  `Nightly fails on origin/main`, and creates the label first where the
  repository has none. When an open `nightly` issue already has that exact
  title, the night **comments on it instead**, so a failure that persists
  stays one issue. Open issues are *listed*, not searched: GitHub's search
  index lags, and the next night must find this one's issue.
- **The body** carries the summary line, the commit, the host, the **metrics
  commit** (the record's, on the box's local `metrics` branch), the log's path,
  the phases that failed, the **failing cases** (the record's `fail` cases),
  and a **log excerpt**, the log's tail, where a phase says why it stopped.
  GitHub caps a body at 65,536 characters; the excerpt gives way first.
- **The next green night comments that it recovered, and closes the issue.**
  The failure after that opens a new one.
- **Only a night of `origin/main` files**, by default. A run of another rev
  files nothing unless given `--issue-title`, so a by-hand `--rev` run never
  writes to the repository by surprise. A checkout that cannot be made (the
  fetch, a bad rev) files from the outer half, since no inner half runs.
- **An issue that cannot be filed fails the night**, as `issue=FAILED` on the
  summary line, like a record that could not be written: `gh` missing,
  unauthenticated (it reads `GH_TOKEN`), or refused.

**A nightly failure is a blocker,** like any other test failure on main. It gets
fixed on main first, and any work it paused is rebased onto the fix.

## Metrics

**Today:** `devtools/metrics.py` (#982), the recorder, and
`devtools/test.py nightly` (#985), which records every night as `nightly`.

Every night appends one JSON record, on one line, to the orphan branch
`metrics`. The branch shares no history with `main`, never appears in a diff,
and is never merged. It is written through its own worktree by `test.py`,
never by hand. Records go into one file per month, `runs/YYYY-MM.jsonl`
(the month the run started), so no single file grows without bound.

- **The worktree** is `METRICS_WORKTREE` in `devtools/config.sh`,
  `.claude/worktrees/metrics` under the primary checkout, so every worktree
  records through the one copy. The first record makes it: on the local
  `metrics` branch, else one tracking `origin/metrics`, else a new orphan.
  `git worktree add` writes under the common git directory and into the new
  worktree, and never into `main`'s tree or index.
- **The branch is local to this box.** Nothing pushes it yet.
- **`host` is the machine, not the hostname** (`host_name` in `metrics.py`):
  `METRICS_HOST` in `devtools/config.sh` when set, else the board's vendor and
  name from `/sys/class/dmi/id` (`board_vendor`, `board_name`; else
  `sys_vendor`, `product_name`), else the hostname where there is no DMI. The
  hostname inside the devcontainer is the container's id, which changes at
  every `rebuild` (#982's first record carries one), and `/etc/machine-id`
  there is the image's. DMI is world-readable in the container and reads the
  same as on the host, so every record from this box carries one name, through
  rebuilds and from either side, with nothing passed in. Two machines with the
  same board would share it, which is why `METRICS_HOST` exists; set it on a
  cloud VM, whose DMI names only its instance type.
- **A record is committed with `git commit-tree` and `git update-ref`**, not
  `git commit`: the hooks in the common git directory are `main`'s
  pre-commit hooks, which have no config on a data branch. Two runs
  appending at once are serialised by `metrics.lock` in the common git
  directory.
- **Where the cases come from:** pytest writes `--junitxml`
  (`junit_family=xunit1`, which carries each case's file) into
  `<log>.results/` beside the night's log, and the cargo half reads its cases
  from each `cargo test`'s own output.

A record, schema version 1:

| Field | Meaning |
| --- | --- |
| `schema` | `1` |
| `kind` | `nightly`. The series also holds the C++ tree's `weekly` (its clean-build night) and `manual` (`test.py pr --record`) records |
| `started`, `finished` | UTC, ISO 8601 |
| `host` | the machine (`METRICS_HOST`, else its board from DMI); comparisons only ever use one host's records |
| `commit` | the full SHA that was tested |
| `backend`, `preset` | as the gate printed them |
| `gpu` | `name`, `driver` (version), `vram_mib`; `null` where the vendor tool cannot say |
| `toolchain` | `clang`, `cmake`, and `nvcc` or `hipcc`: versions, the compilers' read from `rust/build-<backend>`'s own configure |
| `build` | `null`. The C++ tree's records carried its build here: `mode`, `launcher`, `jobs`, `seconds`, and a clean build's per-file `files` |
| `cases` | per test case: `name` (the pytest node id, or for a cargo case its binary's package and source and the libtest path, `fb-core-arena tests/plan.rs::case`), `binary` (`pytest`, or `cargo <package> <source>`, a doc-test's `cargo <crate> doc-tests`), `status` (`pass`, `fail`, `skip`; a cargo case reported ignored is `skip`), `seconds` (`null` for a cargo case: libtest's stable output times no case). From pytest's JUnit XML and the nightly's cargo tests (libtest's output, each binary's package from the compiler-artifact messages of `--message-format=json-render-diagnostics`). The C++ tree's records also carry its gtest cases, with their `slow` |
| `result` | `pass` or `fail` |

**Only this box's records form a timing series.** Times from different
hardware are not comparable, so every record carries its host, and anything
that reads the series filters on it.

Recording the toolchain and the driver means a step in a series is either a
code change or a recorded environment change, never a mystery.

## What stays out of scope

- **`.github/workflows/ci.yml`** runs lint, `cargo-lint` and the fast pytest
  tier. Nothing server-side builds rust/'s CMake project or runs a device
  test: getting the toolchain image and a card onto a runner is its own
  project.
- **A HIP nightly**, and the sanitizers on a schedule (`rust/docs/testing.md`
  has the planned weekly run).
