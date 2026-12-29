"""The shell half of docs/style.md: which scripts shellcheck lints, strict
mode in every script that is run, and a reason on every `shellcheck
disable` (#7294).

shellcheck's findings over the tree are CI's `lint` job's, not this
module's: it holds the rules shellcheck has no finding for, and that the
hook and the job lint one selection with uv.lock's shellcheck.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
# How many lines that are neither blank nor a comment may precede the `set`.
_STRICT_WITHIN = 15
_STRICT = re.compile(r"^set -euo pipefail(\s+#.*)?$")
# The one weaker form: no -e, with the reason on the line.
_KEEPS_GOING = re.compile(r"^set -uo pipefail\s+# no -e: \S")
_SOURCED = "# sourced, not run"
_DISABLE = re.compile(r"#\s*shellcheck\s+disable=")
_DISABLE_WITH_REASON = re.compile(r"# shellcheck disable=SC\d{4}(,SC\d{4})*\s+# \S")


def _env() -> dict[str, str]:
    # Without the caller's GIT_*: a pre-push hook exports GIT_DIR (#694).
    return {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }


def _config() -> dict:
    return yaml.safe_load((_ROOT / ".pre-commit-config.yaml").read_text())


def _hook() -> dict:
    hooks = {h["id"]: h for repo in _config()["repos"] for h in repo["hooks"]}
    return hooks["shellcheck"]


def _linted_scripts() -> list[str]:
    """The tracked files the `shellcheck` hook is handed over the whole
    tree: its `files` less its `exclude` and the config's."""
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=_ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    hook = _hook()
    files = re.compile(hook["files"])
    excludes = [re.compile(_config()["exclude"]), re.compile(hook["exclude"])]
    return [
        path
        for path in tracked
        if files.search(path) and not any(e.search(path) for e in excludes)
    ]


def _strict_mode_error(text: str) -> str | None:
    """Why a script's text breaks the strict-mode rule, or None."""
    code = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not code and stripped == _SOURCED:
            return None
        if not stripped or stripped.startswith("#"):
            continue
        code += 1
        if code > _STRICT_WITHIN:
            break
        if _STRICT.match(stripped) or _KEEPS_GOING.match(stripped):
            return None
        if stripped.startswith("set -"):
            return f"`{stripped}` is not `set -euo pipefail`"
    return (
        f"no `set -euo pipefail` in its first {_STRICT_WITHIN} lines of code, "
        f"and no `{_SOURCED}` line above them"
    )


def _reasonless_disables(text: str) -> list[int]:
    """The line numbers of each `shellcheck disable` with no reason on it."""
    return [
        number
        for number, line in enumerate(text.splitlines(), 1)
        if _DISABLE.search(line) and not _DISABLE_WITH_REASON.search(line)
    ]


def test_shellcheck_lints_every_tracked_script_by_the_locked_tool() -> None:
    """The hook's selection is every tracked `.sh` outside the submodules
    and experimental/, CI's `lint` runs that hook over the tree, and the
    shellcheck both find is uv.lock's."""
    scripts = _linted_scripts()
    for known in ("devtools/lib.sh", "docker/build.sh", ".devcontainer/post-create.sh"):
        assert known in scripts, known
    assert all(s.endswith(".sh") for s in scripts)
    assert not [s for s in scripts if s.startswith(("deps/", "experimental/"))]
    hook = _hook()
    assert hook["language"] == "system"
    assert "find_tool shellcheck" in hook["entry"]
    assert '-x "$@"' in hook["entry"]
    assert "stages" not in hook
    ci = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    lint = ci.split("\n  lint:\n", 1)[1].split("\n  link-free:\n", 1)[0]
    assert "uv run pre-commit run shellcheck --all-files" in lint
    assert '\nname = "shellcheck-py"\n' in (_ROOT / "uv.lock").read_text()
    for repo in _config()["repos"]:
        assert "shellcheck" not in repo["repo"], repo["repo"]
    rc = (_ROOT / ".shellcheckrc").read_text().splitlines()
    assert "source-path=SCRIPTDIR" in rc


def test_the_shellcheck_hook_fails_on_a_finding_and_without_its_tool(
    tmp_path: Path,
) -> None:
    """The hook's entry, run as pre-commit runs it, fails on a planted
    finding, and with no shellcheck to find it fails with a line that says
    so: a missing tool is never a pass."""
    entry = shlex.split(_hook()["entry"])
    bad = tmp_path / "bad.sh"
    bad.write_text('#!/usr/bin/env bash\nset -euo pipefail\necho $1\nrm -r "$2"/*\n')
    run = subprocess.run(
        [*entry, str(bad)],
        cwd=_ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert "SC2086" in run.stdout
    # A PATH with what lib.sh needs to be sourced and nothing else.
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("bash", "git", "dirname"):
        (tools / tool).symlink_to(shutil.which(tool))
    env = {"PATH": str(tools), "VENV_PATHS": str(tmp_path / "no-venv")}
    run = subprocess.run(
        [*entry, str(bad)],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert "shellcheck not found" in run.stderr


def test_every_run_script_is_strict() -> None:
    """Each linted script opens with `set -euo pipefail` within its first
    lines of code, or says it is sourced; the planted texts show the rule
    fails what it should."""
    strict = "#!/usr/bin/env bash\n# What it does.\nset -euo pipefail\necho hi\n"
    assert _strict_mode_error(strict) is None
    # Planted: no `set` at all, a weaker one, and one that comes too late.
    assert _strict_mode_error("#!/usr/bin/env bash\necho hi\n")
    assert _strict_mode_error("#!/usr/bin/env bash\nset -e\necho hi\n")
    assert _strict_mode_error("#!/usr/bin/env bash\nset -uo pipefail\necho hi\n")
    late = "".join(f"v{i}=1\n" for i in range(_STRICT_WITHIN))
    assert _strict_mode_error(f"#!/usr/bin/env bash\n{late}set -euo pipefail\n")
    in_time = "".join(f"v{i}=1\n" for i in range(_STRICT_WITHIN - 1))
    assert _strict_mode_error(f"{in_time}set -euo pipefail\n") is None
    # Planted: the marker exempts a sourced file, from its header alone.
    sourced = f"#!/usr/bin/env bash\n{_SOURCED}\n#\n# Settings.\nNAME=x\n"
    assert _strict_mode_error(sourced) is None
    assert _strict_mode_error(f"#!/usr/bin/env bash\nNAME=x\n{_SOURCED}\n")
    assert _strict_mode_error("#!/usr/bin/env bash\n# Sourced by a.sh.\nNAME=x\n")
    # Planted: without -e only with the reason on the line.
    keeps_going = "set -uo pipefail # no -e: a failing probe is a finding\n"
    assert _strict_mode_error(keeps_going) is None
    assert _strict_mode_error("set -uo pipefail # no -e:\n")

    scripts = _linted_scripts()
    errors = {
        path: error
        for path in scripts
        if (error := _strict_mode_error((_ROOT / path).read_text()))
    }
    assert not errors, errors
    # The exemptions are what docs/style.md says they are.
    marked = [p for p in scripts if f"\n{_SOURCED}\n" in (_ROOT / p).read_text()]
    assert marked == ["devtools/config.sh", "devtools/lib.sh"]
    no_e = [
        p
        for p in scripts
        if any(
            _KEEPS_GOING.match(line) for line in (_ROOT / p).read_text().splitlines()
        )
    ]
    assert no_e == ["devtools/doctor.sh"]


def test_every_shellcheck_disable_carries_its_reason() -> None:
    """A `# shellcheck disable=SCxxxx` has its reason after a second `#`
    on the same line; a planted reasonless one is found."""
    assert _reasonless_disables("a=1\n# shellcheck disable=SC2034\nb=2\n") == [2]
    assert _reasonless_disables("  # shellcheck disable=SC2016,SC2029 #\n") == [1]
    assert _reasonless_disables("#shellcheck disable=SC2034 # read by x\n") == [1]
    reasoned = "# shellcheck disable=SC2016,SC2029 # expands on the VM\n"
    assert _reasonless_disables(reasoned) == []
    assert _reasonless_disables("# shellcheck source=./lib.sh\n") == []
    found = {
        path: lines
        for path in _linted_scripts()
        if (lines := _reasonless_disables((_ROOT / path).read_text()))
    }
    assert not found, found
