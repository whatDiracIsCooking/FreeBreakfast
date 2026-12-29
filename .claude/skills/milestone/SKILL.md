---
name: milestone
description: >-
  Two modes over one GitHub milestone. `create` turns a plan — a roadmap/design
  .md, or the current conversation — into a milestone plus a DAG of issues,
  each scoped to a single PR, wired with native "blocked by" dependencies and
  labelled (area + wave-N) so independent issues can be worked in parallel.
  `run` executes an existing milestone end to end without the user: read its
  issue DAG, fan out one subagent per ready issue (each in its own
  .claude/worktrees/ worktree, building and testing on a GPU card), merge
  their PRs one at a time, file failures and the follow-ups its acceptance
  needs into the milestone as more issues (labelled by kind, with a growth
  line on the milestone), and keep launching until it is done. Use when
  the user asks to "make a milestone", "break this into issues", "plan out
  the work as issues", or invokes `/milestone run <N>` / asks to "complete /
  execute / ship this milestone with subagents". Requires gh + GH_TOKEN.
  Creating issues is outward-facing — `create` drafts and confirms first;
  invoking `run` is the merge grant for that milestone's PRs.
---

# `/milestone create` · `/milestone run` — plan → DAG of issues → merged PRs

Two halves of one milestone's life. `create` does the decomposition; `run`
executes it with subagents. They share the issue body format: the `## Depends
on` lines `create` writes are exactly what `run` reads back as the DAG, and
what `run` writes into the issues it files along the way.

## Picking the mode

- `/milestone create [path/to/plan.md]` → **Part A**. No path means "the plan
  is this conversation".
- `/milestone run <milestone URL|#N|N> [max=N] [threads=N] [both] [dry-run]` → **Part B**.
- **No mode word.** A `.md` path or no argument at all → `create`. A milestone
  URL or number → the user almost certainly means `run`, but running is a
  merge grant, so ask in one line before starting rather than inferring one.

Both halves need `gh` with a token: `gh auth status` first. The container
gets `GH_TOKEN` only when the host exported it before the container was
created.

---

# Part A — `create`: plan → milestone → DAG of PR-sized issues

Take a plan and turn it into one GitHub milestone whose issues each map to a
single PR, wired into a dependency DAG so the independent ones can run at once.
The hard part is not the `gh` calls — it is the decomposition. Do that well,
show it, then create.

## A1. Get the plan

The input is one of:

- **A file** — `/milestone create path/to/plan.md` (a design doc, proposal, or
  roadmap). Read it in full.
- **The conversation** — no path. Reconstruct the plan from what has been
  discussed and decided in this session. If the discussion is thin or
  ambiguous, say so and ask for the file rather than inventing scope.

Extract two things: the **overall goal** (becomes the milestone) and the
**discrete pieces of work** (become the issues). If the plan is one
undifferentiated wall, your job in A2 is to cut it up; if it already has
sections/steps, use them as the starting seams but re-check their size.

## A2. Decompose into PR-sized issues

Each issue must be addressable by **one coherent, reviewable PR**. Calibrate:

- **Too big** if the sizing list below fires, if you cannot state the PR's
  diff in a sentence or two, if it touches unrelated subsystems, or if a
  reviewer would have to context-switch mid-review. Split it.
- **Too small** if it cannot stand as its own commit with its own test/check —
  a one-line tweak that only makes sense bundled with its neighbour. Merge it
  up.
- **Just right**: one bounded change, an independently statable acceptance
  check, a named set of files/modules it will touch. That usually means one
  module and its test, landing as one rebase-merged PR.

**The sizing list.** Apply it to every drafted issue, here at `create`;
B2 runs the same list again as a re-check before each launch, and cites
this one rather than keeping a copy. Size by the context an agent must
hold, not only by the 60-minute budget (rule 5 below). Split an issue when
it carries more than one of these:
- an independent derivation piece or module;
- a reference generator, or a new machinery inside one, that no ported
  `cpp-final` test covers;
- acceptance cases that each need their own code path (another system,
  another weight regime), unless they are a ported module's C++ test;
- a refusal set or a capacity path (a walk under a cap) beside the main
  feature.

Split it, too, when one evaluation of its checks, timed and multiplied, is
past about 15 minutes. When nothing can be timed yet (the code does not
exist), estimate from the nearest existing test of the same kind, and name
that test in the draft (A4), so the estimate can be checked.

A ported module whose C++ test covers its reference generator and its cases
is one issue: cut a port at the C++ file and test-file boundaries, never
finer (rule 4 below). Every cut the list asks for is made by rules 1–6
below.

**Where to cut, and what checks each piece.** These rules hold at `create`
and for every split during a run (B2); the splitter's brief carries them.

1. **Cut on a function boundary, each piece with a check from a fixed
   list.** A piece is a function, or one term of one, never part of a
   function body. Its acceptance uses one of:
   - **(a)** a tangent against a central difference of an existing forward
     function (an exact stencil where the piece is polynomial in the step);
   - **(b)** an adjoint by the dot-product test ⟨Jᵀw, v⟩ = ⟨w, Jv⟩ against
     an existing tangent;
   - **(c)** a Hessian-vector product by symmetry ⟨a, Hb⟩ = ⟨b, Ha⟩ plus a
     second difference of the scalar;
   - **(d)** a ported `cpp-final` test, ported with its module.

   If no item applies, the cut is in the wrong place: move it. Never file a
   piece that lands without its own check. (An adjoint with "no clean FD of
   its own" still has (b): a tangent beside it gives J v.)
2. **Seeded random inputs by default.** A piece's check runs at seeded
   random inputs unless the piece relies on stationarity (a response, a
   multiplier, a 2n+1 term). Only then does it need a converged, canonical
   or physical point.
3. **Physical-point harnesses come first, filed once.** File one infra
   issue in an early wave that builds every converged or canonical
   reference point the milestone's stationarity-dependent pieces need. It
   is filed here at `create`; a run files it on the first split that needs
   one only when `create` could not see the need (B2's re-check). A run
   never discovers such points piece by piece as run-failures.
4. **A port follows the source tree's seams.** When the plan ports a module
   from `cpp-final`, cut at the C++ file and test-file boundaries, and make
   each issue's acceptance its ported C++ test (d). Finer cuts are for new
   derivations, where nothing upstream proves the maths. Plumbing and
   sizing bugs are caught by an end-to-end check against a carried golden,
   not by finer pieces.
5. **Size by context, not only by time.** The 60-minute agent budget (B4)
   stays, but a ported module whose C++ test covers its reference cases and
   code paths is one issue however many cases that test has (the sizing
   list). A body that needs paragraphs of split decisions to explain
   its cut is a sign the cut is wrong.
6. **Name the check.** Each issue's Acceptance names its check by letter,
   `(a)`–`(d)`, and says whether it runs at seeded random inputs or at the
   harness's point (rule 3).

Write each issue with a consistent body so a future implementer (or subagent)
needs nothing else:

```
## Scope
<one-PR change, stated as the diff it will produce>

## Depends on
- #<n>   (or: "None — ready to start")

## Acceptance
- <the check that proves it done: a test name, a benchmark, a build;
  for a piece of a derivation, its check (a)–(d) and its inputs>

## Files / area
<paths or package the PR will touch>
```

**Acceptance is one run against a fixed bar set by analysis**
(`docs/testing.md`, "Acceptance criteria"):
- **Name each bar and where it comes from:** a rounding bound, a solver
  tolerance, or a conditioning estimate.
- **Never a repeat count:** not "N consecutive passes", not "replay N×", not a
  spread measured over repeats. That holds for flake issues too. Their
  acceptance is a one-run test on the captured failing input, plus the suite
  that flaked. Rerunning to catch a failure belongs in Scope, as diagnosis,
  never in Acceptance.
- **Necessary and sufficient:** list checks that others imply under
  "Not gated (implied: …)".

An issue that **produces numbers** for a result (a reproduction, a table, a
timing to be quoted) gets a one-line `## Runs` section saying how they are
made: all on CUDA, one card, for the whole set. Gated quantities are often
assembled across runs, a row from each backend puts a cross-backend
difference inside them, and a bare `fbf` run has no stall
watchdog to catch a gfx1200 wedge. Put the same line in the milestone
description; a subagent reads its issue, not the milestone.

Where a design choice can make an outcome independent of GPU count by
construction, prefer it to a multi-GPU test of the outcome: this box has
one card per backend, so such a test never runs at the gate.

Settle the design questions here, in Scope, rather than leaving them for the
implementer: `run` works without the user, so a question left open becomes
a decision an agent makes alone (B4.2).

**Count what a rule covers.** When the plan states a rule to apply rather
than a list of changes ("every run body moves out", "every step test is
wrapper-only"), the issues are the things the rule covers, and they are
counted here: list the files, bodies or cases it reaches and cut them by
the sizing list above. When they cannot be counted before a measurement (a
classification script, a timing table), file the measuring issue in wave 0
and give the rest as a **range** ("40 to 70 issues once #<m>'s table
exists"), named in the draft and the milestone description. Pieces written
later from that table are **enumerated** (B5), not growth. A milestone of
12 issues that became 74 was a rule applied to code nobody had counted, not
a run that sprawled; the draft should have said so.

## A3. Wire the DAG — maximise what can run in parallel

Add an edge **A → B** only when B genuinely cannot start until A lands — B
imports A's new symbol, builds on a file A creates, or asserts against an
interface A defines. Do **not** add edges for mere preference of ordering; a
spurious edge serialises work that could have run at once.

Then compute **waves** (topological layers): wave 0 = every issue with no
unmet dependency, wave 1 = issues whose deps are all in wave 0, and so on.
Wide-and-shallow beats deep-and-narrow — if everything chains off one root,
look for a smaller shared prerequisite to split out so the rest fan out. The
wave map is what you show the user and what tells them what to start today.

Two same-wave issues that would rewrite the same module, or both regenerate
kernels under `*/kernels/`, are one issue or need an edge: fix it here rather
than leaving `run` to serialise them.

## A4. Draft, then get approval — do not create yet

Creating issues is public and awkward to undo. Present the whole plan first:

- the **milestone** title + one-line description;
- its **expected size**: the issue count, or, for a scope counted by a
  measurement (A2), the count now, the range and the issue that fixes it;
- a **wave table** — for each issue: proposed title, its wave, its `depends on`
  set, its labels, a one-line scope, and its check (`(a)`–`(d)`, seeded or
  the harness's point); where the sizing list's 15-minute trigger was
  estimated rather than timed, the existing test it was estimated from;
- any **labels to be created** (new area labels, a `wave-N` beyond the ones
  that exist), with description and colour;
- call out the **wave-0 set** explicitly: "these N can be started in parallel
  immediately."

Get a clear go-ahead (or edits) before any `gh` write. If the user tweaks the
cut, revise the table and re-confirm.

## A5. Create the milestone

No `gh milestone` subcommand exists — use the API. Capture the number.

```bash
gh api repos/{owner}/{repo}/milestones \
  -f title="<milestone title>" \
  -f description="<goal + the wave map, in markdown>" \
  --jq '.number'
```

Put the wave map in the description (markdown renders on the milestone page) so
the DAG is visible without opening every issue. End it with the **growth
line**, which `run` keeps current (B5):

```
Growth: created 21 (range 40–70) · split-prelaunch 0 · split-midrun 0 · enumerated 0 · run-failure 0 · run-follow-up 0 · outside 0
```

## A6. Make sure the labels exist

Every issue gets labels, and `gh issue create --label` fails on one that does
not exist — so create the missing ones first. Two kinds:

- **`wave-N`** — exactly one per issue, its wave from A3. `wave-0` …
  `wave-4` already exist; add a higher one only when the DAG is that deep,
  following the same pattern:

  ```bash
  gh label create wave-5 --description "Milestone wave 5" --color "<hex>"
  ```

- **Area labels** — one or more per issue, naming the subsystem it touches
  (`scf`, `pipeline`, `ci`, `coulomb`, `exchange`, `density-fitting`, …, plus
  the stock `bug` / `enhancement` / `documentation` where they fit). Reuse
  what exists — `gh label list --limit 200` — before inventing a near
  duplicate. A new subsystem gets a new label with a one-line description
  naming its module, e.g. `--description "The SAD crate (sad)"`.

Create only the labels the approved draft listed.

## A7. Create the issues in topological order

Create dependencies **before** dependents, so every blocker already has a real
number when its dependent is created. Each issue carries three things that
encode the graph:

- the body's `## Depends on` lines — the **source of truth**, which Part B
  reads and which survives any tooling;
- native **"blocked by"** links (`--blocked-by`), which GitHub shows in the
  issue sidebar as *Blocked by* / *Blocking* and on project boards — set them
  on every issue with dependencies, matching the body exactly;
- its **labels** (`wave-N` + area).

```bash
gh issue create \
  --title "<title>" \
  --milestone "<milestone title>" \
  --label "wave-1,scf" \
  --blocked-by 12,14 \
  --body "$(cat <<'EOF'
## Scope
...
## Depends on
- #12
- #14
## Acceptance
...
## Files / area
...
EOF
)"
```

Keep a title→number map as you go so later issues can reference earlier ones.
Notes:

- `--milestone` takes the milestone **title**, which must match what A5
  created. It is `-m, --milestone name` — a bare number is not accepted.
- A wave-0 issue has no `--blocked-by` and `None — ready to start` in its
  body.
- `--blocked-by` takes issue numbers or URLs, comma-separated. It needs a
  recent gh: check that `gh issue create --help` lists it (the container's
  gh does; a distro gh such as Ubuntu 24.04's 2.45 does not). Without it, add
  each link after creation through the REST API. That endpoint wants the
  blocker's **database id**, not its number:

  ```bash
  id=$(gh api repos/{owner}/{repo}/issues/<blocker> --jq .id)
  gh api -X POST repos/{owner}/{repo}/issues/<n>/dependencies/blocked_by \
    -F issue_id="$id"
  ```

- A forgotten or wrong link is fixed in place:
  `gh issue edit <n> --add-blocked-by 12` / `--remove-blocked-by 12`.
- `--parent <n>` makes a **sub-issue** — a parent/child tree, not a
  dependency. Use it only when the relationship really is containment, never
  in place of `--blocked-by`.

Verify the graph before reporting. For every issue, the native list must equal
the body's `Depends on` set:

```bash
gh api repos/{owner}/{repo}/issues/<n>/dependencies/blocked_by --jq '[.[].number]'
```

Fix any mismatch with `gh issue edit`.

## A8. Report

Finish with the milestone URL and a short wave summary: which issues (by number
now) are in each wave, and the explicit **"ready now"** list — the wave-0
issues with no blocker. That is the answer to "what can we work on
simultaneously."

## Undo, if it came out wrong

Issue creation is reversible only by hand, so this is the escape hatch:

```bash
gh issue delete <number> --yes                                   # per issue
gh api -X DELETE repos/{owner}/{repo}/milestones/<number>        # the milestone
```

Deleting the milestone does **not** delete its issues — they just detach.
Remove the issues first if the whole plan is being scrapped. Deleting an issue
drops its blocked-by links with it. Labels from A6 stay behind; delete a new
one (`gh label delete <name> --yes`) only if nothing else uses it.

---

# Part B — `run`: milestone DAG → merged PRs

Part A turns a plan into a DAG of PR-sized issues; this half **executes** one.
You are the **orchestrator**: you schedule, create worktrees, review, file
issues, merge and tear down. Subagents implement one issue each, ship a PR
with their own test run reported in it, and **hand it back without merging**.

**Invoking `/milestone run` is the merge grant** — for PRs that close an issue
in *this* milestone (including the issues the run files into it, B5), opened
by *this* run's subagents, once the gates in B6 are green. It does not cover
any other PR, `--admin`, or merging red. If the auto-mode classifier still
blocks a merge, park that PR (B5) and report its green link; do not work
around the block.

Run it **inside the devcontainer** — the toolchain only exists there — and
from the `combined` variant if you want both cards (`cuda` and `hip` see one
each). Everything below runs from the main checkout root.

## The user is not there

Assume nobody answers until the run ends. Never stop to ask, and never leave
a problem as a note for later: every problem becomes either an issue in this
milestone that the run itself resolves, or an entry in the final report's
**needs you** list. The milestone is done when its issues are closed — the
ones `create` made and the ones the run filed — so the run may end longer
than it started. B5 says what gets filed and where; B4.2 says what an agent
decides on its own.

## Arguments

- **Milestone** — a URL (`…/milestone/<N>`), `#N`, or a bare number. The
  number is all you need.
- **`max=N`** — the most subagents in flight at once. Default **4**. Every
  agent builds the CMake project (WarpWraps' modules and the kernel
  libraries) and its crates in its own worktree, and a module build is
  memory-hungry per job, so the box, not GitHub, is the limit: past ~4, warn
  in the status line that builds will thrash and GPU runs will queue, then
  honour the number given.
- **`threads=N`** — the CPU threads all agents share, `T` in B4.1. Default:
  `nproc`, or a quarter of `free -g`'s available GiB when that is less (a
  module build is memory-hungry per job), minus what other sessions'
  builds are using (`uptime`).
- **`both`** — require every PR that touches the workspace to pass tier 4
  on **both** cards: the push gate on its card, and `devtools/test.py pr`
  by hand on the other (`--preset default` = CUDA, `--preset hip` = HIP).
  Without it, **one backend suffices**: each agent's push gate runs tier 4
  on its card, and the other backend gets only `cross-backend-check.sh`'s
  compile check (when a `.cu` is touched) — **nothing on the server builds
  the CMake project or runs a device test**. Use `both` only when the user
  asked for it. An issue whose Scope or Acceptance names a backend, or both,
  overrides the default for that issue alone: launch it on that card, or
  give it both runs.
- **`dry-run`** — do B1–B2, print the schedule, and stop. No worktree, no
  agent, no `gh` write.

## B1. Read the milestone and rebuild the DAG

```bash
gh api repos/{owner}/{repo}/milestones/<N> --jq '{title,state,open_issues,closed_issues}'
gh issue list --milestone "<title>" --state all --limit 200 \
  --json number,title,state,body,labels
```

`--milestone` wants the **title**, not the number. For each issue, take its
blockers from the `## Depends on` lines in its body — this repo's source of
truth — plus the native "blocked by" links set to match. If someone added a
native link later, it counts too:

```bash
gh api repos/{owner}/{repo}/issues/<n>/dependencies/blocked_by --jq '.[].number'
```

Then classify every issue:

- **done** — closed.
- **ready** — open, every blocker closed, and no open PR already references it
  (`gh pr list --search "<n> in:body" --state open --json number,headRefName`).
- **resumable** — open, with an open PR whose head branch is `issue-<n>-*`
  *and* a local `.claude/worktrees/issue-<n>-*` checkout. An earlier run died
  or was compacted mid-flight: adopt it. A PR whose body reports a passing
  run goes straight to B6. Otherwise give a fresh agent the existing worktree
  and PR ("finish PR #M") instead of a new branch. An open PR not opened by a
  run of this skill is someone else's: leave it alone and report it.
- **blocked** — some blocker still open. A blocker in the milestone is
  scheduled like any other issue. An open blocker *outside* the milestone is
  either pulled in (B5's rule: it is a failure the milestone's acceptance
  needs fixed) or, if it is not, parks that branch of the DAG.
- **parked** — labelled `needs-user` by an earlier run (B5). Skip it and its
  dependents.

A cycle, or an issue with no `Acceptance` section, is the one thing that
stops the run before it starts: a malformed DAG has no order to guess. Report
it and stop.

## B2. Show the schedule, then start

Print the wave table (issue, title, blockers, state), the ready set, `max`,
the live cards, the thread budget `T`, and whether `both` is on. On
`dry-run`, stop here. Otherwise start without waiting for a reply — the invocation was the go-ahead. An issue that looks bigger
than one PR is split by you, not asked about: file the pieces into the
milestone (B5), wire them, and close the original as superseded with a
comment naming them.

**Re-check every issue's size before its agent launches.** `create` already
sized every issue by A2's sizing list, so this is a re-check, and it should
rarely fire. Right before dispatch, read the issue's Scope and Acceptance
again against that same list (A2, "The sizing list"), for the three cases
`create` could not settle:
1. an issue whose size depended on an earlier wave's outcome: a
   measurement, a design decision, a harness's shape;
2. an issue that `main`'s merges have changed since it was created;
3. an issue `create` got wrong.

When the list fires, keeping the original issue with its trimmed scope is
fine. Write the cut into both bodies, and make the trimmed issue refuse the
split-off case by name until the split-off lands. Splitting after an agent is
hours in is the failure the list is for; a re-check that fires often says
`create` sized badly, and the growth line's `split-prelaunch` shows it (B5).

**Every cut is A2's rules 1–6.** A piece is a function or one term of one,
never part of a body, and its check is one of A2's (a)–(d): a tangent
against a central difference, an adjoint by the dot-product test against an
existing tangent, a Hessian-vector product by symmetry plus a second
difference, or a ported `cpp-final` test. A cut where none applies is in the
wrong place, so move it; never file a piece that lands without its own
check. Checks run at seeded random inputs unless the piece relies on
stationarity; the first split that needs a converged or canonical point
files the milestone's one physical-point harness issue in an early wave,
covering every such point the milestone needs (unless `create` already
filed it), and every later piece uses it. A cut whose explanation runs to
paragraphs of decisions is a sign it is wrong.

**The splitter does the cut, not you.** Writing a split means reading the
design pages, the old body and its neighbours, and drafting bodies. That is
context the orchestrator needs for the rest of a long run. So you only
judge size, from the Scope and Acceptance, and you spawn one general-purpose
subagent per split. Its brief carries:
- the issue number;
- the cut you want, or the worker's SPLIT report verbatim;
- the milestone's title and the run's rules file;
- the check list and the inputs rule, verbatim: "Cut on a function
  boundary: a piece is a function or one term of one, never part of a
  body. Each piece's acceptance is one of (a) a tangent against a central
  difference of an existing forward function, exact stencil where the
  piece is polynomial in the step; (b) an adjoint by the dot-product test
  ⟨Jᵀw, v⟩ = ⟨w, Jv⟩ against an existing tangent; (c) a Hessian-vector
  product by symmetry ⟨a, Hb⟩ = ⟨b, Ha⟩ plus a second difference of the
  scalar; (d) a ported `cpp-final` test, ported with its module. If none
  applies, move the cut. Checks run at seeded random inputs unless the
  piece relies on stationarity (a response, a multiplier, a 2n+1 term);
  only those use the milestone's physical-point harness issue, which you
  file once, in an early wave, if it does not exist. A port is cut at the
  C++ file and test-file boundaries only."

The splitter:
- cuts by A2's rules 1–6, and when the cut it was handed fails them (a
  piece with no check from the list, a port cut finer than its C++ files),
  moves the cut and says so;
- settles the design questions the cut exposes by the docs (where an issue
  and a design page disagree, the page holds);
- files the pieces in Part A's body format (B5's bound applies), with the
  decisions and the cut written into every body it touches;
- when the SPLIT report names a `wip/<n>` branch, gives each piece whose
  code is on it one line under `## Files / area`: "Partial work:
  `origin/wip/<n>`, commits <sha…>; fetch and start from it (cherry-pick
  or read), it is not reviewed". A piece the branch carries nothing for
  gets no line. That line is what B6, B7 and the `worktree` sweep search
  for to know which pieces cite the branch;
- wires `## Depends on` and the native blocked-by links, including every
  downstream issue the cut affects;
- writes no code.

Every issue it files carries a split label (B5): `split-prelaunch` for a
cut made by the re-check above, `split-midrun` for one answering an agent's
SPLIT (B4.2). Its first line names
the issue it was cut from and, where the cut applies a rule of the plan or
a design page, that section, so a large cut reads as the plan's and not the
agent's. It replies with one line per new issue,
`#<n> <title> — check (a|b|c|d), <seeded random | harness #<h>>`, then one
line per decision and the piece to launch first. Record that reply in the
rules file, and keep it out of your own reasoning beyond that.

## B3. Pre-flight, once

```bash
git fetch origin main --quiet && devtools/worktree.sh sync
devtools/doctor.sh                       # container side? flock present?
nvidia-smi -L                            # CUDA card alive?
rocminfo | grep -m1 gfx                  # HIP card alive? (gfx1200 here)
```

B5 parks an issue with the `needs-user` label; create it if `gh label list`
lacks it:

```bash
gh label create needs-user --description "Parked by a milestone run: needs the user" --color d93f0b
```

and the five that say why a run made an issue (B5), each created if
missing:

```bash
gh label create split-prelaunch --description "Milestone run: a piece cut before its agent launched" --color c5def5
gh label create split-midrun    --description "Milestone run: a piece cut from an agent's SPLIT" --color c5def5
gh label create enumerated      --description "Milestone run: written from a measuring issue's table" --color c5def5
gh label create run-failure     --description "Milestone run: a failure an agent hit" --color f9d0c4
gh label create run-follow-up   --description "Milestone run: a follow-up an agent named" --color fef2c0
```

GPU commands from Bash need `dangerouslyDisableSandbox` to see either device —
without it both cards look dead. A `nvidia-smi` that says `Failed to
initialize NVML` means the CUDA card dropped out of the container; `rocminfo`
listing only the CPU agent means the amdgpu DKMS module is not loaded on the
host, and a `rocminfo` that fails with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`
while the KFD node still lists the card means it is wedged in runtime-PM error
— `doctor.sh` warns on that one by name. None is fixable from here.

**Check each card before B4 hands it out.** Read doctor's `gpu devices`
section, not the enumeration: the gfx1200 can be listed by `rocminfo` and
still run nothing (a host reboot fixes it; nothing in the container does).
A card that fails the check is not assigned to any agent. The run goes on
with the cards that pass, and says so in every status line and in the
final report.

Then make and warm the **pool** (B4.1): `max` worktrees
`.claude/worktrees/pool-<k>`, each bound to one live card, in turn, so the
agents share every live card evenly (`pool-1` the 3080, `pool-2` the gfx1200, `pool-3` the 3080, …; every one
on the live card when only one passed). A pool worktree that already exists
from an earlier run is reused: bring it to a clean `origin/main` as B4.1's
teardown does. Each new one, one at a time:

```bash
git worktree add --detach .claude/worktrees/pool-<k> origin/main
git -C .claude/worktrees/pool-<k> submodule update --init --recursive
```

and each is built for its card, the CMake project and every crate's test
binaries, with tier 4's own build directory, target directory
and environment (`devtools/test.py`'s `cargo_tier4`), so an agent's first
gate compiles only what its issue changed. `<backend>` is `cuda` for the
3080 (`--preset default`) and `hip` for the gfx1200; `<J>` is `T / max`
here (B4.1). Run the warm builds in the background, all at once (they take no
card lock), and launch B4.1's first agents as each lands:

```bash
cd .claude/worktrees/pool-<k> && cmake --preset <backend> \
  && cmake --build --preset <backend> -j <J> \
  && FB_RUST_BUILD_DIR=$PWD/build-<backend> FREE_BREAKFAST_FAST_TESTS=1 \
     CARGO_TERM_COLOR=never cargo test --locked -j <J> \
       --target-dir target/<backend> --workspace --no-run
```

That is the cost a pool pays once instead of per issue: a fresh
`git worktree add` plus its submodule update takes 1 to 5 minutes, and a
cold build 5 to 25 on a loaded box. Its price is disk: a warm `target/`
reaches 30 to 90 GB, and a 916 GB disk fell to about 110 GB free under
four agents. Check `df -h .` first: the pool wants about 90 GB per
worktree above the **disk floor** (150 GB free, B4.1's watchdog), and
gets fewer worktrees, so a lower `max`, when there is not that much.

The live cards decide what can run. With both dead, or one dead under
`both`, no issue touching the workspace can pass its tier 4: run the
Python/tooling issues, park the rest, and put the dead card first in
**needs you**.

## B4. Dispatch loop

While any issue is ready or in flight:

1. **Launch** `min(max − in_flight, |ready|)` ready issues. **The
   milestone's issues take every slot first.** An issue the run filed
   outside the milestone (B5) launches only into a slot no milestone issue
   can take, because none is ready, and only when its files are disjoint
   from every milestone issue ready or in flight. An outside issue's own
   follow-ups are filed or noted, never worked in this run. Each goes into
   an idle worktree of the **pool** B3 built, never a new one: the idle
   one whose card holds the fewest in-flight agents. **You** switch it, one
   at a time, so parallel agents never race on `git fetch` or the ref lock:

   ```bash
   git fetch origin main --quiet
   git -C .claude/worktrees/pool-<k> switch -c <wt> origin/main
   git branch --unset-upstream <wt>
   git -C .claude/worktrees/pool-<k> submodule update --init --recursive
   ```

   The submodules are not optional even for a docs-only issue: the push gate
   configures the CMake project, and an empty `deps/WarpWraps` fails it.
   `<wt>` is the branch, `issue-<n>-<slug>`; the checkout stays
   `.claude/worktrees/pool-<k>`, and that path is the agent's worktree
   wherever this skill says `.claude/worktrees/<wt>` (B1's resumable
   check included: `git worktree list` names the pool worktree holding
   `issue-<n>-*`). Its `build-<backend>/` and `target/<backend>/` carry
   over from the last issue, so the first gate builds only what changed.
   Don't use the Agent tool's `isolation: "worktree"`: it lives elsewhere
   and tears itself down, which removes the checkout you need for a
   rebase.

   **Teardown, after the merge.** A pool worktree is never removed: it
   replaces B6's `git worktree remove` step. Check it is clean, put it back
   on a clean `origin/main`, and drop the branch (`-D`, because the rebase
   merge gave `main` a different SHA). `git clean -fd` leaves the ignored
   build and target directories, which are the point of the pool:

   ```bash
   git -C .claude/worktrees/pool-<k> status --porcelain --ignore-submodules=none
   git fetch origin main --quiet
   git -C .claude/worktrees/pool-<k> switch --detach origin/main
   git -C .claude/worktrees/pool-<k> clean -fd
   git -C .claude/worktrees/pool-<k> submodule update --init --recursive
   git branch -D <wt>
   ```

   A parked issue keeps its pool worktree until it is resumed or the run
   ends; the pool then has one fewer, and B7 leaves it standing like any
   parked worktree. Also hand each agent:

   - **its card**, the card of its pool worktree: `--preset default` for
     the 3080 (CUDA), `--preset hip` for the gfx1200, on every build, test
     and gate, and `CMAKE_PRESET=<preset>` on its push, which otherwise
     cold-builds the other backend. That is `<preset>` in the prompt, in
     place of `auto`. With two agents in flight each has its own card;
     past two, agents on one card take turns under its lock. A run's test
     phase holds its whole card (`with_gpu_card`, lock files under
     `GPU_LOCK_DIR` in `devtools/config.sh`), one run per card, since
     sharing the 3080 ran it out of memory; compiles hold no lock. A gate
     holds a card for about two minutes, a force-push after a rebase as
     long as the branch's first push: it selects over the branch's
     commits not on `origin/main`, never `main`'s merged ones. A timed run that must be on CUDA (a
     bench, a timing record) moves to the 3080 by `--preset default`,
     which waits for that card's lock; tell an agent on the gfx1200 so
     when its issue times something. Under `both`, the agent's card takes
     the push gate and `test.py pr` by hand the other. On a box with
     several cards of one backend (the 4×A6000 VM), the tooling reads card
     0, so pin each agent on every build, test and push:
     `CUDA_VISIBLE_DEVICES=<k> GPU_LOCK_DIR=<main>/.sccache/gpu-locks/card<k>
     GPU_FOREIGN_VRAM_PCT=101` (tier-5 multi-card cases then cannot run).
     The box's nightly timer holds the 3080 for ~80 minutes: launch into a
     gfx1200 pool worktree rather than queue behind it.
   - **the files it owns.** Two agents editing the same module conflict on
     every merge, and so do two that change what `tools/emit/` emits: the
     units are no files of the tree, but both rewrite lines of
     `integrals/kernels/emitted.sha256`, which `devtools/emit-kernels.py
     --update-manifest` resolves on the rebase, never a hand merge.
     Partition the work so each in-flight agent owns
     disjoint files — different modules, different kernel classes — and say
     which explicitly in its prompt, together with **the siblings' lists**,
     so it knows what not to touch. A file several issues each append to
     (a BLAS wrapper module's macro lines, say) gets one named owner per
     in-flight pair. If two ready issues cannot be partitioned, launch them
     in sequence, not together.

     Grant up front what agents otherwise stop for, each time costing a
     round trip: a test outside the partition that pins an old name or an
     exact layout the issue changes ("exact-match updates in tests the
     siblings do not own"), and the doc clause plus its `docs/rules.md` row
     when the code needs a pattern the design page already describes but
     does not list for this site. An issue written before a crate or path
     moved needs the new paths spelled out in the prompt.
   - **a thread share** `J`, its part of the thread budget `T`
     (`threads=N`). Start from `T / agents in flight`, then weight it by how
     well the issue's work parallelizes: more for wide builds (a kernel
     family, a crate most others depend on) and PySCF generators, less for
     a leaf crate, about 2 for docs or Python. The shares in flight sum to at
     most `T`: with `T = 24`, four alike get 6 each; a kernel issue, two
     crate issues and a docs issue get 10, 6, 6 and 2. When few issues are
     ready, the agents running get the idle threads. After a launch or a
     hand-back, `SendMessage` each agent whose share changed; it applies
     from its next command. `J` goes on every command: `BUILD_JOBS=<J>` on
     gates and pushes (without it each takes `config.sh`'s 12), `-j <J>` on
     cargo and cmake, `-n <J>` on pytest, `OMP_NUM_THREADS=<J>` on
     generators. An OOM-killed compiler surfaces as a bare
     `ninja: build stopped`: lower `T`. When the user gives each agent its
     own count (say 8), use that.

   Then spawn a **background** subagent with the prompt in "Subagent prompt"
   below, its `subagent_type` picked by the issue's area labels. Each agent's
   own instructions carry its side's rules and checks, so the prompt does
   not restate them:
   - `devops` when every area label is a tooling one: `test-infra`, `ci`,
     `nightly`, `documentation` (a docs-only issue in the tooling's docs);
   - `rust` when any label names a crate's area (`scf`, `integrals`,
     `recipes`, `core`, `rust`, a method's label), the crate side leading
     an issue that spans both;
   - `general-purpose` for anything neither covers (`experimental/`, a
     `tools/` generator's chemistry). Read the issue's "Files / area" when
     the labels are unclear: `devtools/`, `tests/pytest/`, CI and the
     containers are `devops`'s, the crates `rust`'s.

   Record
   `issue → {wt, pool worktree, card, J, agent id, files}`.

   Keep the run's standing rules in one **rules file** in the scratchpad
   (`<scratchpad>/m<N>-rules.md`) that every prompt points to, and grow it as
   the run teaches something — a new grant, a hotspot, a hook quirk — rather
   than lengthening each prompt. Parallel agents share the scratchpad, which
   is also why every log name carries its issue number.

   After the **first** launch, start the watchdog: a `CronCreate` at
   `7,22,37,52 * * * *` that checks each in-flight agent's worktree (a live
   `test.py` process, new commits, the newest log's mtime, open PR checks),
   prints the status line, and deletes itself when nothing is in flight. The
   agent panel's timers freeze while an agent waits on its own background
   shell, so a working agent and a hung one look the same without it. It
   also reads `df` on the checkout's disk: below the **disk floor**, 150 GB
   free, it deletes `target/*/debug` in the idle pool worktrees (never one
   an agent is in), and no issue launches until the disk is back above it.
   That is the only cleaning a pool worktree gets.

2. **Wait for notifications**; never poll on a short timer. When an agent
   reports:
   - **"PR #M ready"** → B6. Merges are serial: if one is in progress,
     queue this one. Read its report and PR body for follow-ups first (B5).
   - **"STUCK: <reason>"** → never just mark it and move on. Sort it by B5:
     a failure becomes a fix issue that blocks this one; a missing piece
     outside the agent's partition becomes an issue in the milestone; only
     what B5 calls **needs-user** parks it. Keep its worktree: once the
     blocker merges, `SendMessage` the agent (or a fresh one, "finish
     #<n>") to rebase onto it and carry on. When the blocker is one more
     agent could hit (a flake, a broken hook), tell every in-flight agent
     who owns it — two agents once fixed the same flake in parallel.
   - **"SPLIT: <done, left, proposed cut, questions>"** → the issue is too
     big for one PR, and nothing is blocking it. Hand it to a **splitter**
     (below) with the agent's report verbatim, its `wip/<n>` branch and
     commit-to-piece lines included. When the splitter replies, send the
     agent the first piece, in the same worktree, which holds only that
     piece's work. Record `wip/<n>` in the rules file beside the pieces
     that cite it, for B6 and B7.

     **Where a split's partial work goes.** Code the agent had started for
     the *later* pieces is committed to a branch `wip/<n>` (`<n>` the
     issue being split) and pushed to `origin`, always with `--no-verify`:
     `git push --no-verify origin wip/<n>`. On `origin`, because a run on
     a cloud VM ends with `devtools/vm.sh down` and the instance's
     termination, and a milestone paused on one machine resumes on
     another. `--no-verify`, because the pre-push gate would run tier 4 on
     half-done code and post a `tier4` failure nobody claims is done; CI
     runs only on PRs and `main`, so a `wip/*` push triggers nothing else.
     The repository is public: the branch is visible, which is acceptable
     for unreviewed work in progress, and its name says what it is. An
     agent with nothing started for a later piece pushes no branch.
     **Who deletes it, and when:** you, in B6's merge step once every
     piece citing it is closed, and in B7 at the end of the run; the
     `worktree` skill's sweep by the same rule on any machine. Every
     deletion removes both copies:

     ```bash
     git push --no-verify origin --delete wip/<n>
     git branch -D wip/<n>             # wherever a local copy exists
     ```

   Agents do not ask: a design or naming question the issue left open is
   decided by the agent, by the docs and the surrounding code, and stated in
   the PR under **Decisions**. Collect those for the final report. STUCK is
   for what the agent cannot get past, not for what it would like
   confirmed. Two calls are made by rule, not asked:
   - **Slower than the bar.** A feature whose acceptance says "no slower
     than the parent" and benches slower ships behind an option, default
     **off** (the default path equal to the parent's), documented with the
     bench. A new failure or divergence is still a failure.
   - **Proved, not exhausted.** New capability ships once its basic
     function is proven at the issue's bar; full ladders, per-class timing
     tables and tuning are a follow-up (B5), not more of this PR.

3. **Watch for stragglers.** The budget is about **60 minutes** of an
   agent's own work after its first build. Past it, ask what it is running;
   if it is beyond its acceptance bar, tell it to ship and name the extra as
   a follow-up. A blocking wait delays `SendMessage`: kill the long-running
   child process so the message lands. A PR whose checks are done but whose
   agent is still waiting is usually waiting on the lock behind a sibling's
   tier 4, or on a check that never runs on that PR — nudge it. Use
   `TaskStop` on one that has already handed back.

**Status line.** After every launch, merge, filed issue or park, print one
line — `merged #301 → PR #310 (3/9 done, +2 filed: split-midrun 1, run-failure 1) · launched #305 [hip] ·
in flight: #302 [cuda] #305 [hip] · parked: none` — naming each in-flight
agent's card, and a card B3 found dead (`· gfx1200 down: one card`), so the
user can follow a long run without reading the transcript.

## B5. Filing issues — the milestone grows, within a bound

Everything the run finds is filed at once, the moment it is found — not
batched for the end, never only mentioned in a PR body or a report. What
goes where:

| Found | Filed | Kind label | Wiring |
|---|---|---|---|
| A piece of an issue's own scope cut before its agent launched: a splitter's cut from B2's re-check | **In** the milestone | `split-prelaunch` | Blocks that issue, or replaces it. |
| A piece of an issue's own scope found while its agent ran: a splitter's cut of an agent's SPLIT (B4.2), or a change outside the agent's partition that its issue needs | **In** the milestone | `split-midrun` | Blocks that issue, or replaces it. |
| A piece written from a measuring issue's table (A2's range) | **In** the milestone | `enumerated` | As the table says. |
| A test failure, including a pre-existing flake an agent hit on its gate | **In** the milestone, `bug` + area label | `run-failure` | Blocks the issue whose agent hit it. Give the fixer its own worktree and slot; it may not loosen a tolerance or move a ratchet. |
| A follow-up an agent names ("follow-up", "Remaining", "not done here") whose need it quotes from an original issue's **Acceptance** line | **In** the milestone, unless the tripwire below has fired | `run-follow-up` | Blocks nothing (its parent is usually closed) — it holds the milestone open. |
| Outside the acceptance, and one of: a wrong result or a failing check; a cost with a measured number that leads its profile; a counter-example to a doc rule | **Outside** the milestone | `run-failure` or `run-follow-up` | None. Worked only in an idle slot (B4.1), and listed in the final report. |
| Anything else an agent names: an idea, a capability nobody asked for, a cleanup, an untested path with no failure | **Not filed** | — | One line in the final report's **noted, not filed** list, with the PR that named it. |
| Something only the user can do: a host action, a dead or wedged card, a ROCm or driver problem, a token or permission, a decision the docs genuinely cannot settle | `needs-user` label on the affected issue, with a comment saying exactly what is needed | — | The issue and its dependents are **parked**; the rest of the DAG goes on. |

"The milestone's goal needs it" is not a reason to file in: an agent can
argue it for nearly any follow-up. Only a quoted Acceptance line is.

**Search before filing.** `gh issue list --search "<two or three key terms>"
--state all` first: a finding already filed (open or closed) gets a comment
there, not a second issue.

Check an agent's finding before filing it: a reported doc "drift" has been a
misread more than once. A small follow-up in the same files as an issue not
yet started is folded into that issue's body (and Scope) instead of filed —
it keeps the queue short. Edit an issue body through a file
(`gh issue edit <n> --body-file …`), never an inline string, which breaks
on apostrophes.

**The bound.** An issue filed into the milestone must trace to an original
issue's acceptance or to a failure the run hit, and says which in a first
line: `Filed by the milestone run for #<n>: <why>`. A follow-up of a filed
follow-up goes **outside** the milestone. That keeps the growth tied to "what
the plan promised works", not to everything the work turned up.

**The growth line.** Every issue the run files carries one kind label from
the table, and after each filing you update the growth line A5 put at the
end of the milestone description (edit the description through a file and
`gh api -X PATCH repos/{owner}/{repo}/milestones/<N> -F description=@<file>`).
A milestone created before this rule gets the line on the run's first
filing, with `created` the number of issues at that point. A line that
still carries the old single `split` field keeps it, frozen at its count,
and gains `split-prelaunch 0 · split-midrun 0` beside it on the run's first
filing; every later cut counts in the two new fields. The line is how
anyone reads, without opening an issue, whether the milestone is converging:

- `split-prelaunch`, `split-midrun` and `enumerated` are the plan's own
  scope, cut finer or counted late. They converge by construction and are
  never capped. The two split counts say where the cut happened: a high
  `split-prelaunch` is `create`'s sizing missing what the re-check caught
  (B2), a high `split-midrun` is a cut nobody saw until an agent was in
  it.
- `run-failure` and `run-follow-up` filed **in** are the only growth that
  can go on without end.

**The tripwire.** When `run-failure` plus `run-follow-up` filed in the
milestone pass a quarter of `created`, the run stops filing follow-ups in:
from then every follow-up goes by the outside rows of the table, and
failures still go in, since they block an issue. Say so in the next status
line and as the first entry of **needs you**, with the list, so the user
can decide whether the milestone has outgrown its plan. The run does not
stop.

A filed issue uses Part A's body format and wiring (A2, A7): `## Depends on`
in the body matching native `--blocked-by` links, a `wave-N` label one past
its deepest blocker's. Making it block an existing issue is the reverse
link:

```bash
gh issue edit <blocked> --add-blocked-by <new>
```

and the blocked issue's `## Depends on` gains the line (`gh issue edit
<blocked> --body-file …`), so the body stays the source of truth.

## B6. Review and merge — one PR at a time

Merge **sequentially**, never in parallel and never with `--auto` — you need
to see `main` move before deciding the next merge. Before each merge, check:

```bash
gh pr view <M> --json mergeable,body,files,commits
gh pr checks <M> --required --watch          # lint, link-free, test
```

- the PR closes its issue: `gh pr view <M> --json closingIssuesReferences`
  lists `<n>` (agents have left `Closes #<n>` out — add it to the body);
- `mergeable` is `MERGEABLE` and the required checks are green. Those are
  `ci.yml`'s lint (with `cargo-lint`), `link-free` (tiers 1 to 3) and fast
  pytest jobs — they say nothing about the crates that link, or any device
  case;
- the head carries the push gate's `tier4` status (`gh pr checks`), and
  the body has `Closes #<n>` and, under *What was run*, that status's
  description quoted with the gate's `tier 4 skipped …` list (or, where
  the agent's token could not post it, its `test.py push PASS … ran=tier4
  preset=…` line and tier 4's counts) — one card, or **both** under
  `both` or when the issue asks for both (the other card's by
  `test.py pr`). A tier 4 whose device cases
  were all ignored ("no device visible") is not a GPU test, however green;
  a push gate that said `ran=none` on a PR touching the workspace ran
  nothing; `cross-backend-check.sh` exit 2 is not a pass;
- a `.cu` in `files` comes with a `cross-backend-check.sh` result (or both
  presets run);
- no tolerance was loosened and no ratchet moved to get green, and no new
  negative control is racy: an "assert it fails" test must lose by
  construction, or a spurious pass breaks every later gate;
- a path only one backend executes (a CUDA-only probe, say) actually ran on
  that backend. If the agent's card was the other one, run that PR's gate
  on the card yourself before merging.

A check that fails here is not a stop: send it back to the agent with what
is missing, or, when it is a failure, file it (B5).

**Rebuild on the fresh main before merging any PR that touches the workspace.**
Text mergeability is not enough: a symbol another PR moved or renamed does not
show up as a conflict, and nothing on the server builds the crates that link.
Decide "main has moved" by `git merge-base --is-ancestor origin/main
origin/<branch>`, **never** by `gh pr view --json baseRefOid`, which reports
main's current tip rather than the branch's parent — an orchestrator once
read it, skipped the rebuild, and landed a combination nobody had built. If
it has moved (it will have, after any earlier merge in this run), **choose
the re-check by what landed**. Several sessions merge to `main` at once, so a
full gate after every move turns into a queue of ~20-minute retries:

1. **No overlap.** The new commits touch no crate in the PR's crates'
   dependency closure, in either direction (check with
   `git log <old base>..origin/main --stat` against `cargo tree`). Then
   `gh pr update-branch <M> --rebase` rebases it on the server, and CI's
   rerun plus the merge are all it needs: no GPU run.
2. **Overlap, but no call.** They change a crate the PR builds next to.
   Rebase locally, then run `cargo clippy --locked --all-targets -D warnings`
   and a test build (`cargo test --no-run`) over the overlapping crates,
   with no card. That takes 2–3 minutes and catches a moved symbol, a
   grown type or a changed signature. Then merge through
   `gh pr update-branch <M> --rebase` and CI's rerun; the local rebase was
   only for the build.
3. **A call.** The new commits use something the PR changed (grep them for
   the PR's changed public names), or the PR's code calls something they
   changed. Rebase and push, and the push gate is the check:

```bash
git -C <wt> fetch origin main && git -C <wt> rebase origin/main
git -C <wt> push --force-with-lease
```

**The push gate is the check.** A push touching the workspace runs tier 4
over the pushed head's commits not on `origin/main` (`docs/testing.md`,
"Gates", the range rule): the PR's own crates and their reverse
dependents, built on the `main` it was rebased onto, which is the rebased
combination. A crate only `main` changed is selected when it depends on
one of the PR's, and otherwise not: its own merge tested it. CI reruns
tiers 1 to 3 on the new head. Never run `test.py pr` on top of it,
or rerun anything solely because of a rebase.

The cost of 1 and 2: a failure only a runtime run of the combination
would show can reach `main` without a GPU run. For disjoint work that is
unlikely, and the nightly catches it, or the next PR's push gate that
selects those crates; file what it finds. If a
textual conflict stops the server rebase, resolve it locally (a registry
row each side changed: keep both) and apply 2 or 3 by the same test.

A Python- or docs-only PR skips the rebuild; the required checks cover it.
Docs-only is not pytest-free: `docs/testing.md` is pinned by pytest
(`test_test_py.py`, `test_metrics.py`), so its PR needs the fast tier.

**The other card, for cross-call or bitwise assertions.** A PR run on one
backend only that adds an assertion of repeatability (bitwise, or across two
calls) gets an orchestrator-side run of just those cases on the other card
before merging: `devtools/test.py pr --preset hip` (or
`--preset default`), on a card **no agent holds** — never borrow an agent's
card. An agent once assumed rocBLAS was bitwise-repeatable without checking.
This is the one other-card run; every other merge rests on one backend.

**After every push, before merging:**
- wait until `gh pr view <M> --json headRefOid` shows the pushed SHA — a
  force-push has failed to reach the PR head, and the merge was then refused
  as out of date;
- the required checks are not registered at once, and `gh pr checks
  --watch` exits with "no checks reported": wait a few seconds and re-run
  it before reading that as green. Checks seen before the push belong to
  the old head;
- CI sometimes never fires for a PR: if nothing registers, `gh run list
  --branch <wt>` tells slow from absent, and a fresh push triggers it.

**If `gh` starts answering 401** mid-run, the container's baked `GH_TOKEN`
has gone stale. Keep working as a local stack (each issue's branch on the
one before, landed in order later), and put the fix in **needs you**: on the
host, `docker exec -i -u ubuntu <ctr> env -u GH_TOKEN gh auth login
--with-token <<< "$GH_TOKEN"`, after which every `gh` and push runs as
`env -u GH_TOKEN …`.

Then `gh pr merge <M> --rebase` — the repo's convention, because it keeps the
noreply author on `main`'s commit, which `--squash` re-authors. **Never
`--delete-branch`**: it tries a local `git checkout main`, which fails because
`main` is held by the primary checkout. The server deletes the remote branch
on merge.

**Send the merge and the pushes as bare Bash calls**: `gh pr merge <M>
--rebase` on its own, and `git -C <wt> push …` (`--force-with-lease`
included) on its own, from the main checkout, with no `cd … &&`, no `;`
chain and no trailing `sleep`. `.claude/settings.json` allows `gh` and
`git`, but an allow rule only applies when every command in the call
matches one; a chained call falls through to the auto-mode classifier,
which refuses merges and force-pushes whatever was said in chat.

**Conflicts.** Each merge moves `main`, so a later sibling can still conflict
despite the partition. Two cases:

- **A pure list or registry conflict** (both sides appended an entry — a
  `CMakeLists.txt` source list, a README table, a `docs/rules.md` row) →
  resolve it yourself in the PR's worktree during the rebase above, keeping
  both sides, then `devtools/format.sh --check` and the push.
- **Anything else** — crate code, a test, or any **generated kernel** under
  `*/kernels/` → send it back to the agent that wrote the PR
  (`SendMessage` resumes it with its context): rebase, resolve, **regenerate**
  kernels with the FelizJueves emitters rather than hand-merging emitted text,
  rerun the suites the resolution touched, push (the push gate covers the
  rest), re-report.

**After each merge:**

- confirm it merged (`gh pr view <M> --json state` reads `MERGED`) and the
  issue closed (`gh issue view <n> --json state`);
- tear the worktree down. A pool worktree is not removed: B4.1's
  teardown puts it back on a clean `origin/main` instead. Any other worktree
  an agent built in has initialised `deps/WarpWraps`, so plain `remove`
  refuses — check it is clean first, then force (see the `worktree` skill):

  ```bash
  git -C .claude/worktrees/<wt> status --porcelain --ignore-submodules=none
  git worktree remove --force .claude/worktrees/<wt> && git branch -D <wt>
  ```

  `-D`, because the rebase merge gave `main` a different SHA;
- `devtools/worktree.sh sync` so local `main` follows;
- if the merge unblocks a paused agent's issue, resume it (B4.2);
- if the closed issue cites a `wip/<m>` branch (its `## Files / area`
  "Partial work" line, B4.2), check the other pieces that cite it
  (`gh issue list --search '"wip/<m>" in:body' --state all --json
  number,state`, and issue `<m>` itself). When every one is closed, merged
  or not planned, delete both copies in this same step, before the status
  line records the merge:

  ```bash
  git push --no-verify origin --delete wip/<m>
  git branch -D wip/<m>             # if a local copy exists
  ```

  and add `· deleted wip/<m>` to the status line;
- print the status line, recompute **ready**, and go back to B4.1.

## B7. Finish

When no milestone issue is ready or in flight, the run is finishing: launch
nothing new, outside issues included. Outside agents already in flight
finish, and their PRs merge by B6; the outside issues not started are the
next run's queue, listed under **filed outside**.

- if every issue is closed — original and filed — close the milestone
  (`gh api -X PATCH repos/{owner}/{repo}/milestones/<N> -f state=closed`) and
  delete the watchdog cron;
- report one line per issue: `#n → PR #M merged [cuda|hip|both]`, marking
  the ones the run filed and what they trace to, or **parked** naming what
  it waits on. Then, in this order:
  - **needs you** — every `needs-user` item, with exactly what is needed;
  - **decisions** — every design or naming call an agent or you made in the
    user's place, with its PR, so each can be reversed cheaply;
  - **growth** — the final growth line, and whether the tripwire fired;
  - **filed outside** — the issues filed outside the milestone, worked or
    not;
  - **noted, not filed** — B5's last row, one line each with its PR;
  - **wip branches** — every `wip/*` still on `origin`
    (`git ls-remote --heads origin 'wip/*'`), each with the open pieces
    that cite it (B6's search). Before reporting, delete (both copies, as
    in B6) every one whose citing pieces are all closed; one whose pieces
    are still open is kept and listed;
  - what deviated: rebases that needed the gate, conflicts you resolved,
    card fallbacks, the backend no run covered.

Leave the worktrees of parked issues standing, and say where they are. If the
milestone stays open, leave the state a resuming session needs as a comment
on each parked issue (what was tried, the worktree, the decision wanted), not
only in this report.

## Subagent prompt

Fill in `<…>`. Keep it self-contained — the agent has none of your context.
`<preset>` is the agent's card, its pool worktree's (B4.1): `default` for
the 3080, `hip` for the gfx1200. Under `both`, give
the two runs `--preset default` (CUDA) and `--preset hip` (HIP) and drop the
fallback line, and the same for an issue that names both backends.
`<J>` is the agent's thread share from B4.1. `<email>` is
`git log -1 --format=%ae origin/main`, the GitHub noreply address.

```
Resolve GitHub issue #<n> (<title>) in this repo. Read it first:
`gh issue view <n>` — its Scope, Acceptance and Files / area sections are your
spec. Your worktree already exists at <abs path to .claude/worktrees/<wt>>, on
branch <wt>, forked from origin/main — EnterWorktree {"path": …} into it and
do not create another.

Read CLAUDE.md (its "Working on the crates") and docs/ before writing a
crate. Keep the public surface small: no helper type, alias or template just
to remove repetition. Before writing a helper or a constant, check the crates
for one that already exists, and use it under its own name.

Nobody will answer a question during this run. Decide design and naming
yourself, by the docs and the surrounding code, and state each decision in
the PR under "Decisions". Reply STUCK only for what you cannot get past.

Rules:
- You commit, push and open the PR yourself. Do NOT merge and do NOT tear
  down the worktree. Your job ends at an open PR with your own run reported
  in it. Then reply exactly: "PR #<M> ready" + one line naming the preset,
  card, and cargo and pytest pass/skip counts, + one line per follow-up you
  left undone (or "follow-ups: none"). A follow-up your issue's acceptance
  needs quotes the Acceptance line it serves; one that is a wrong result or
  a measured cost gives the number; name the rest plainly, as ideas.
- Read <scratchpad>/m<N>-rules.md first and again whenever told it changed:
  it holds this run's grants and lessons.
- Budget: about 60 minutes of your own work after the first build. If you
  can see the issue will not fit, or you are at about 3× the budget without
  green, stop. Push nothing half-done to your own branch, and reply
  "SPLIT:" with what is done and green, what is left, a proposed cut into
  issues on function boundaries, each piece with its check (a)–(d) from
  the milestone skill's A2, and any design question the cut exposes. That
  is not STUCK. If you have partial work for the LATER pieces, commit it
  (one commit per piece where you can) to a branch `wip/<n>` and push it
  with `git -C <wt> push --no-verify origin wip/<n>` — always
  --no-verify here, the one exception to the rule below: the gate would
  run tier 4 on half-done code. Name the branch and each commit's piece in
  the SPLIT report, then leave your worktree holding only the first
  piece's work (it comes back to you). Stop at
  the issue's acceptance bar; name anything beyond it as a follow-up rather
  than doing it. A timing run is 3–4 SCF iterations, never a full
  convergence. Slower than a "no slower" bar → ship it behind an option,
  default off, with the bench in the PR; that is not STUCK.
- CPU: your share is <J> threads until the orchestrator sends another. Put
  it on every command: BUILD_JOBS=<J> on test.py and git push, -j <J> on
  cargo and cmake, -n <J> on pytest, OMP_NUM_THREADS=<J> on Python/PySCF
  generators. Never run two heavy builds at once.
- GPU: siblings share your card, one run at a time. Build first, then hold
  the card for the run only. test.py and the push gate take its lock
  themselves; put every other GPU process (a hand-run device test,
  fbf, a bench) under
  `bash -c '. devtools/lib.sh && with_gpu_card <cuda|hip> <cmd>'`. A number
  measured without the lock does not count.
- Waiting for the card is not idle time. Start GPU runs in the background
  and meanwhile read, think, edit, build, or draft the PR body. One limit:
  do not change what the queued run will read. A gate (push or test.py pr)
  runs cargo again once it holds the card, so until it finishes, leave this
  worktree's workspace files alone and draft further edits in the
  scratchpad. A hand-run test on a copy of the built binary leaves you free
  to edit and rebuild.
- CI runs lint (with cargo-lint), tiers 1 to 3 (`link-free`) and the fast
  pytest tier; nothing on the server builds the crates that link or runs a
  device case. The push gate's tier 4 on your card is the only evidence the
  PR works on a GPU. Never claim a check passed that you did not see.
- Changes in the workspace: the push gate is your GPU run. `git push` runs
  `devtools/test.py push`, tier 4 of the affected crates on your card (its
  last line is "test.py push PASS  rev=… ran=tier4 preset=…"); run the push
  in the background with its output in a file and wait for its exit
  notice; never wait in a sleep or pgrep loop. The gate posts a `tier4`
  status on your head; quote its description (or, if its "push: status"
  line says it was not posted, that line and the PASS line with tier 4's
  counts) and the "tier 4 skipped …" list in the PR. While iterating,
  `BUILD_JOBS=<J> devtools/test.py pr --preset <preset>` runs the same
  tier 4 over your uncommitted tree; nothing requires it, and never run it on top of
  the push. `devtools/test.py link-free` runs tiers 1 to 3 as CI does, if
  you want them before CI.
  Bash needs dangerouslyDisableSandbox to see the GPU. With --preset auto the
  run prints "gpu: auto -> <preset> (<backend>)" with each card's load and
  whether another run holds it; quote that preset in the PR. Tier 4's tests
  take the whole card (the GPU_LOCK_DIR locks) and say it is waiting while
  another run holds it or its VRAM is taken — that is expected, not a hang.
  If tier 4 reports "no device visible", your card is down (nvidia-smi -L /
  rocminfo) — rerun on the other preset and say so in the PR. If the issue
  touches code the slow cases validate, also run them unskipped: run the
  affected crates' cargo test by hand without FREE_BREAKFAST_FAST_TESTS.
  One backend is enough unless the issue says otherwise.
  Say in the PR which backend you did NOT run. If you touched a .cu, also run
  devtools/cross-backend-check.sh (exit 2 means it could not run — not a
  pass).
- Python changes: pytest -m "not slow" -n <J> -rs, and read the skip reasons.
- Name every scratch or log file you write in the shared scratchpad
  issue<n>-… : sibling agents share it, and a bare tier.log gets overwritten.
- Before committing: devtools/format.sh --check (devtools/format.sh fixes) and
  devtools/cmake-lint.sh if you touched CMake.
- If a suite fails — yours or one that was already failing — or passing would
  mean loosening a tolerance or moving a ratchet, stop and reply
  "STUCK: failure: <test, preset, the failing output's key lines>". Do not
  fix a failure outside your issue's scope, and do not open a PR around it:
  the orchestrator files it and resumes you once the fix merges.
- Acceptance is one run against a bar set by analysis (docs/testing.md,
  "Acceptance criteria"). Never add or claim a repeat count ("N consecutive
  passes", "replay N×") as evidence a fix works. Rerun a flaky case only to
  capture a failing input, and report those runs as diagnosis.
- Commit and push with `git -C <abs worktree path> …`, authored as the noreply
  address (`git -c user.email=<email> commit`), never a personal one. Never
  --no-verify (except the SPLIT's `wip/<n>` push above), never
  CLAUDE_ALLOW_MAIN_EDITS. End the commit message with the
  Co-Authored-By line from your system reminder.
- Open the PR with `gh pr create --body-file <file in your scratchpad>`, with
  `Closes #<n>`, under "What was run" the preset(s), card, and cargo and
  pytest pass/skip counts, and under "Decisions" each call you made that the
  issue left open.
- You own these files and ONLY these: <the agent's partition>. Siblings are
  working in parallel: if you need to change a file outside your partition,
  reply "STUCK: outside partition: <file, what change>" instead. A golden-data
  row in a crate's tests/data/README.md belongs to the agent that adds the data.
  If a rebase conflicts in `integrals/kernels/emitted.sha256`, run
  `devtools/emit-kernels.py --update-manifest` rather than hand-merging it.
- Rebase onto origin/main right before you push: the push gate's tier 4
  tests your branch's crates and their dependents on that main, for a
  push touching the workspace.
- When you were given a card, push with its preset:
  `BUILD_JOBS=<J> CMAKE_PRESET=<preset> git -C <wt> push …`. The push gate's
  tier 4 otherwise takes `auto`, the least-loaded card, which may be your sibling's.
```
