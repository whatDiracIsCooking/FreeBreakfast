---
name: worktree
description: >-
  Create and clean up lightweight git worktrees under .claude/worktrees/ for
  isolated, throwaway work (a spike, a parallel agent, a risky refactor). Use
  when the user asks to make, list, or remove a worktree in .claude/worktrees,
  wants an isolated checkout without touching main, or asks to sweep/clean up
  worktrees whose branches have already been merged into main — including the
  teardown that `/pr full` runs after its merge. NOT for the repo's
  container-backed sibling worktrees — those are devtools/worktree.sh (see
  "When NOT to use" below).
---

# Worktrees under `.claude/worktrees/`

These are **lightweight, disposable** worktrees: a second checkout of this repo
on its own branch, living inside `.claude/worktrees/<name>/`. That path is
git-ignored by a tracked line in `.gitignore`, so the checkout itself is never
committed. They get **no devcontainer, no named volumes, no build image** — that
is exactly what makes them cheap to create and tear down.

Run every command from the **main checkout root**
(`…-root/main`), not from inside a worktree.

## Create — and enter with the EnterWorktree tool

Creation is a two-step: lay the worktree down with `git worktree add`, then
**always switch the session into it** with the `EnterWorktree` tool
(`{"path": ".claude/worktrees/<name>"}`). Do not stop after the `git` command
— a worktree the session is not inside is a checkout nobody is using.

```bash
# New branch <name>, forked from current HEAD:
git worktree add .claude/worktrees/<name>

# Fork from an explicit start-point (branch, tag, or SHA):
git worktree add .claude/worktrees/<name> <start-point>

# Branch name different from the directory name:
git worktree add .claude/worktrees/<dir> -b <branch> <start-point>
```

Then:

```
EnterWorktree {"path": ".claude/worktrees/<name>"}
```

`git worktree add .claude/worktrees/foo` creates branch `foo` at the directory
`.claude/worktrees/foo`. If a branch named `foo` already exists, that bare form
fails — attach it instead with `git worktree add .claude/worktrees/foo foo`.

Heads-up before forking: `add` starts from **local** HEAD, which may be behind
`origin`. If main is stale (common right after a PR merges), refresh first with
`devtools/worktree.sh sync`, then create. `sync` locates whichever checkout has
`main` on it, so it works from inside one of these worktrees too — but it
fast-forwards `main` **in that other checkout**, not the branch you are on.

Notes on the tool half:

- `EnterWorktree {"name": "<name>"}` (no prior `git worktree add`) also works
  for the simple case — it creates the worktree *and* enters it in one call.
  But its base ref follows the `worktree.baseRef` setting (default `fresh` =
  `origin/<default-branch>`), not local HEAD, and it cannot take an explicit
  start-point or a branch name different from the directory — use the
  two-step form whenever those matter.
- To leave, use `ExitWorktree` (`action: "keep"` to preserve the checkout,
  `"remove"` to delete it) — but only when the user asks. Worktrees entered
  via `path` are never deleted by `ExitWorktree`; clean those up with the
  commands below.
- To hop into an already-existing worktree, the same
  `EnterWorktree {"path": …}` call is the way in.

### Initialise the submodule before building

`git worktree add` checks out the tree but **not** its submodules, so
`deps/WarpWraps` (and `deps/FelizJueves`) start empty, and tier 4 of the
gates configures the CMake project, which needs them. Initialise them
before a gate that touches the workspace; a docs-only or Python-only worktree never
needs them.

```bash
git -C <wt> submodule update --init --recursive
```

Once the submodule is initialised, removing the worktree needs
`--force`; see "Clean up" below.

## List

```bash
git worktree list                    # all worktrees, their HEADs and branches
git worktree list --porcelain        # machine-readable
```

## Clean up

```bash
# Remove the checkout (refuses if it has uncommitted changes):
git worktree remove .claude/worktrees/<name>

# Discard uncommitted changes and remove anyway:
git worktree remove --force .claude/worktrees/<name>

# Clear stale bookkeeping for any hand-deleted worktree dirs:
git worktree prune
```

Then delete the branch — **never silently lose commits**:

```bash
git branch -d <name>    # refuses an unmerged branch (safe default)
git branch -D <name>    # force-delete; only after confirming the work is saved
```

If `-d` refuses, the branch has commits not merged anywhere. Do **not** reach
for `-D` reflexively: surface it to the user (or push the branch / open a PR)
before discarding.

### A worktree with an initialised submodule needs `--force`

Once `git submodule update --init` has run in a worktree, a plain
`git worktree remove` always refuses, however clean the checkout is:

```
fatal: working trees containing submodules cannot be moved or removed
```

That is a git limitation, not a sign of uncommitted work. But `--force` also
throws away uncommitted work, so check before using it. Check the submodule
too: a bare `status --porcelain` can miss changes or commits inside it,
depending on `diff.ignoreSubmodules`/`status.submoduleSummary` config.

```bash
git -C .claude/worktrees/<name> status --porcelain --ignore-submodules=none
```

Empty output means nothing tracked or untracked is pending, in the worktree or
in `deps/WarpWraps` (including commits made inside the submodule). Ignored
files such as build output are not counted, and `--force` deletes them along
with the checkout. Only then:

```bash
git worktree remove --force .claude/worktrees/<name>
```

## Sweep worktrees already merged into main

When asked to clean up merged worktrees, sweep every entry under
`.claude/worktrees/` and remove the ones whose work is already in main.
`origin/main` is the truth, not local `main` — fetch first:

```bash
git fetch origin main --quiet
```

Then, for each worktree directory `wt` (from `git worktree list --porcelain`,
paths under `.claude/worktrees/` only):

0. **Never sweep `nightly` or `metrics`.** They are tooling's, not work:
   `NIGHTLY_WORKTREE` (`test.py nightly`'s clean checkout, detached at
   `origin/main`, so it reads as merged, with the warm build in it) and
   `METRICS_WORKTREE` (the `metrics` branch). Both are in `devtools/config.sh`.

1. **Skip if dirty.** `git -C "$wt" status --porcelain --ignore-submodules=none`
   non-empty means uncommitted work, in the worktree or its submodule. Leave it
   alone and report it.
2. **Classify the branch tip** (`git -C "$wt" rev-parse HEAD`):
   - *Merged:* `git merge-base --is-ancestor <tip> origin/main` succeeds.
   - *Rebase-merged:* not an ancestor, but every commit is patch-equivalent
     to something upstream — `git cherry origin/main <branch>` prints only
     `-` lines. (PRs here are rebase-merged, which replays them under new
     SHAs, so this is the usual case; an older squash merge reads the same;
     `gh pr list --state merged --head <branch>` is a second confirmation.)
   - *Unmerged:* anything else — leave it alone and report it.
3. **Remove merged ones:**

```bash
git worktree remove .claude/worktrees/<name>
git branch -d <name>              # merged: -d succeeds
git branch -D <name>              # rebase-merged: -d refuses because the
                                  # SHAs differ; -D is safe *after* step 2
                                  # confirmed the patches are upstream
```

If `remove` refuses with `working trees containing submodules cannot be moved
or removed`, use `--force`. Step 1 has already shown the worktree is clean,
submodule included (see "A worktree with an initialised submodule needs
`--force`" above).

4. **Sweep `wip/*` branches, local and `origin`.** A milestone run's SPLIT
   leaves a split's partial code on `wip/<n>` (`<n>` the issue that was
   split; the `milestone` skill, B4.2), pushed to `origin` so another
   machine can pick it up — so this sweep, on a fresh clone or a VM, also
   finds branches another machine left. List both sides:

   ```bash
   git branch --list 'wip/*'
   git ls-remote --heads origin 'wip/*'
   ```

   A `wip/*` branch is never "unmerged work to keep forever" and is never
   classified by step 2: its commits are not meant to land as they are.
   For each `wip/<n>`, find the issues the splitter named for it, the ones
   whose body carries its "Partial work: `origin/wip/<n>`" line, plus issue
   `<n>` itself:

   ```bash
   gh issue list --search '"wip/<n>" in:body' --state all --json number,state
   gh issue view <n> --json state
   ```

   When every one is closed (merged or not planned), delete both copies;
   otherwise keep it and report it with its open issues:

   ```bash
   git push --no-verify origin --delete wip/<n>   # --no-verify: no gate on a delete
   git branch -D wip/<n>                          # if a local copy exists
   ```

   A local `wip/*` checked out in a worktree is that worktree's business
   (steps 1–3); delete the branch only once that worktree is gone.

Finish with a one-line-per-worktree report: removed (merged), removed
(rebase-merged), kept (dirty), kept (unmerged), and one line per `wip/*`
branch: deleted (local, `origin`, or both), or kept (open: #…). Never remove a dirty or
unmerged worktree during a sweep, even with `--force` — that is a user
decision, not a cleanup. The submodule refusal is the only case where a
sweep uses `--force`, and only on a worktree that step 1 showed is clean.

## `/pr full` — ship, then tear the worktree down

`/pr full` is the `pr` skill's end-to-end form: land the work *and* reclaim the
worktree it ran in. The `full` argument is what asks for the teardown — a bare
`/pr` lands the PR and leaves the worktree standing for more commits, while
`/pr full` adds the cleanup below as its final step. Never tear a worktree down
on a bare `/pr` unless the user asks.

After the merge (the `pr` skill's steps 1–6), if the session ran inside a
`.claude/worktrees/` worktree:

1. **Move out first.** `ExitWorktree {"action": "keep"}` — you cannot remove a
   checkout the session occupies, and `keep` returns to the main checkout
   without deleting anything (worktrees entered via `path` are never removed by
   `ExitWorktree`, so this is only a move-out, not the teardown).
2. **Remove it** from the main checkout, exactly as "Sweep … merged into main"
   above: the branch is merged or rebase-merged, so `git worktree remove` then
   `git branch -d <name>` (`-D` after a rebase merge, since the SHAs differ).
   If the session initialised the submodule to build, `remove` needs `--force`.
   Run the `--ignore-submodules=none` status check from "Clean up" first.

If the branch did *not* merge — the `pr` skill stopped before merging (its
"When NOT to merge" cases) — there is nothing to reclaim: leave the worktree in
place and say so. `full` cleans up a *shipped* worktree, never an unmerged one.

## When NOT to use this skill

This repo has a **second, heavier** worktree system for full container-backed
development: `devtools/worktree.sh add|rm <name>`, which puts worktrees in
**sibling** directories under the repo root (`…-root/<name>`, not
`.claude/worktrees/`) and manages a devcontainer, three named volumes, and a
per-worktree build image for each. That is the **`devbox`** skill — use it when
the user wants to run the full test suite, a toolchain that only exists in the
image, or anything else needing the project's container.

**But that steer is host-only.** `worktree.sh add` drives `docker` to stand up
a sibling devcontainer, so it can only run from the host — from **inside** the
devcontainer there is no host docker daemon and the repo root is not writable,
and the attempt fails with a misleading `<root> is not writable by ubuntu (uid
1000)` (a permissions error, not "wrong environment"). So when the session is
inside the container, this lightweight `.claude/worktrees/` layout is not just
the cheaper choice — it is the **only** one available, regardless of what the
task needs. See CLAUDE.md's "Worktrees" section.

Use **this** skill only for the lightweight `.claude/worktrees/` layout — quick
isolated checkouts, agent scratch space, no container.

## Docker leftovers (rare)

Plain `git worktree remove` on a `.claude/worktrees/` entry leaves no docker
state, because these worktrees never build a container. But if one somehow did
(e.g. someone ran `devcontainer.sh up` inside it), reconcile with:

```bash
devtools/worktree.sh gc --dry-run   # report orphaned containers/volumes/images
devtools/worktree.sh gc             # prune them (prompts first; --yes skips)
```

`gc` explicitly knows about `.claude/worktrees/` entries and cleans up anything
none of the live worktrees owns.
