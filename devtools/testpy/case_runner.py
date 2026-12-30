"""The case runner: each cargo test binary under devtools/case_runner.py, its
environment, and the peaks it measures.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from .shared import (
    REPO_ROOT,
)

# The nightly's runner (case_runner.py): each test binary's case times and
# peak RSS. How often Peaks samples the cards' memory while tier 4's tests
# hold the card: a peak shorter than this can fall between two samples.
CASE_RUNNER = REPO_ROOT / "devtools" / "case_runner.py"


CASE_RUNNER_LOG = "FB_CASE_RUNNER_LOG"


# The share of case_runner.py's deadline past which the nightly warns of a
# test binary, by the leg's backend (docs/testing.md, "The nightly"): the
# CUDA leg's leaves the gfx1200 its worst measured ratio to the 3080, the
# HIP leg's the card's own margin.
CASE_RUNNER_SHARE = "FB_CASE_RUNNER_SHARE"


NEAR_DEADLINE = {"cuda": 0.35, "hip": 0.75}


SAMPLE_SECONDS = 1.0


def case_runner_env() -> dict[str, str]:
    """The environment that runs each test binary under case_runner.py,
    which times each case. Cargo splits a runner on spaces, and quotes
    nothing."""
    return {runner_var(host_triple()): f"{sys.executable} {CASE_RUNNER}"}


class Peaks:
    """The nightly's peaks, for its record (docs/testing.md, "Metrics"):
    the largest resident set of any test process, which case_runner.py
    (cargo's runner, `runner()`) writes one line per process for to
    `rss_log`, and each card's largest memory use, sampled every
    SAMPLE_SECONDS by `sampling()` (metrics.device_memory) while tier 4's
    tests hold the card. A card's use is the card's, every process's: the
    tests hold their card whole, and a card no run holds shows what else
    uses it."""

    def __init__(self, backend: str, rss_log: Path, metrics: ModuleType) -> None:
        self.backend = backend
        self.rss_log = rss_log
        self.metrics = metrics
        self.cards: dict[int, dict] = {}

    def runner(self) -> dict[str, str]:
        """The environment that runs each test binary under case_runner.py,
        its peak RSS logged and its leg's share of the deadline named."""
        return {
            **case_runner_env(),
            CASE_RUNNER_LOG: str(self.rss_log),
            CASE_RUNNER_SHARE: str(NEAR_DEADLINE[self.backend]),
        }

    def start(self) -> list[str]:
        """One reading of each card as tier 4's tests take it, a line a
        card for the log: what another tenant holds is in it, so a night
        on a contended card names itself."""
        cards = self.metrics.device_memory(self.backend)
        lines = []
        for card in cards:
            used, total = card["used_mib"], card["total_mib"]
            name = f" ({card['name']})" if card["name"] else ""
            free = f", {total - used} MiB free of {total} MiB" if total else ""
            lines.append(
                f"card {card['index']}{name} at tier 4's start: {used} MiB used{free}"
            )
        return lines or ["no card's memory read at tier 4's start"]

    def sample(self) -> None:
        for card in self.metrics.device_memory(self.backend):
            seen = self.cards.setdefault(
                card["index"],
                {
                    "index": card["index"],
                    "name": card["name"],
                    "peak_mib": 0,
                    "total_mib": card["total_mib"],
                },
            )
            seen["peak_mib"] = max(seen["peak_mib"], card["used_mib"])

    @contextmanager
    def sampling(self) -> Iterator[None]:
        """Sample the cards from entry to exit, from a thread."""
        stop = threading.Event()

        def loop() -> None:
            self.sample()
            while not stop.wait(SAMPLE_SECONDS):
                self.sample()

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            stop.set()
            thread.join()

    def device(self) -> list[dict] | None:
        """Each card's peak, by index; None when no sample read a card."""
        return [self.cards[i] for i in sorted(self.cards)] or None

    def rss(self) -> dict | None:
        """The largest test process's `{mib, binary}`; None when the runner
        wrote no line."""
        best = None
        try:
            lines = self.rss_log.read_text().splitlines()
        except OSError:
            return None
        for line in lines:
            try:
                row = json.loads(line)
                kib = int(row["maxrss_kib"])
            except (ValueError, KeyError, TypeError):
                continue
            if best is None or kib > best[0]:
                best = (kib, str(row.get("binary", "?")))
        if best is None:
            return None
        return {"mib": round(best[0] / 1024, 1), "binary": best[1]}


def host_triple() -> str:
    """rustc's host target triple, which names cargo's runner variable."""
    out = subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True, check=True
    ).stdout
    return next(
        line.split(":", 1)[1].strip()
        for line in out.splitlines()
        if line.startswith("host:")
    )


def runner_var(triple: str) -> str:
    """CARGO_TARGET_<TRIPLE>_RUNNER, the variable that names the runner cargo
    runs each test binary under for `triple`."""
    return "CARGO_TARGET_" + re.sub(r"[^A-Z0-9]", "_", triple.upper()) + "_RUNNER"
