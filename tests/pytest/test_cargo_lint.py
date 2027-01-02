"""devtools/test.py cargo-lint (docs/testing.md, "Gates"): CI's clippy and
its check of the shipped build, over every member and linking nothing. It
builds nothing: cargo is test_test_py.py's stand-in."""

from __future__ import annotations

from pathlib import Path

import pytest
import test_test_py
from test_test_py import gates

# The stand-in cargo, a fixture of this file's cases too.
fake_cargo = test_test_py.fake_cargo


def test_cargo_lint_lints_every_member_under_the_doc_only_switch(
    fake_cargo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cargo-lint's clippy covers the crates that link too: under
    FB_RUST_DOC_ONLY=1 their build scripts link nothing, and a check build
    never links, so CI's runner lints the whole workspace."""
    seen = test_test_py._cargo_envs(monkeypatch)
    assert gates.cmd_cargo_lint() == 0
    calls = fake_cargo.read_text().splitlines()
    assert "clippy --locked --workspace --all-targets -- -D warnings" in calls
    assert [(c, e.get("FB_RUST_DOC_ONLY")) for c, e in seen] == [
        # The format's toolchain, asked for its rustfmt and then run.
        (f"+{gates.pinned_nightly()}", None),
        (f"+{gates.pinned_nightly()}", None),
        ("clippy", "1"),
        ("check", "1"),
    ]


def test_a_lint_error_fails_cargo_lint(
    fake_cargo: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_CARGO_CLIPPY_RC", "101")
    assert gates.cmd_cargo_lint() == 101


def test_cargo_lint_checks_the_shipped_build(
    fake_cargo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cargo-lint also checks the libraries and binaries alone: clippy's
    --all-targets turns on the dev-dependencies' `test-support` features, so
    a library's call of a test build's item (`Ledger::lease`) fails this
    command and no other of the gate. It runs in clippy's target directory,
    and its failure is the gate's."""
    monkeypatch.setenv("FAKE_CARGO_CHECK_RC", "101")
    assert gates.cmd_cargo_lint() == 101
    calls = fake_cargo.read_text().splitlines()
    envs = Path(f"{fake_cargo}.env").read_text().splitlines()
    assert calls[-1] == "check --locked --workspace --lib --bins"
    assert calls[-2].startswith("clippy ")
    assert envs[-1] == envs[-2]
