"""devtools/timing.py's rule, over committed fixture `timing.json` triples
and run logs (tests/pytest/data/timing/): a step over 1 s fails more than
10% above both mains, the mains 10% apart void it, a step under 1 s never
fails, a candidate's batch widths that differ from main's fail, and a step the
candidate adds or drops fails unless `--changed` names it. One
call each, exact outcomes; nothing here builds or needs a card."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_DATA = Path(__file__).resolve().parent / "data" / "timing"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its module up by name as the class is made.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


timing = _load("devtools_timing", _ROOT / "devtools" / "timing.py")


def _verdict(case: str, candidate_log: str = "widths.log"):
    """The rule over `case`'s triple, every run's log widths.log but the
    candidate's."""
    logs = ("widths.log", candidate_log, "widths.log")
    roles = ("main", "candidate", "main_again")
    runs = [
        timing.Record(
            timing.load_timing(_DATA / case / f"{role}.json"),
            timing.load_widths(_DATA / log),
        )
        for role, log in zip(roles, logs, strict=True)
    ]
    return timing.compare(*runs)


def test_a_step_11_percent_above_both_mains_fails() -> None:
    v = _verdict("slower_11")
    assert (v.failed, v.void, v.code) == (
        ["mp2_density: more than 10% above both mains"],
        [],
        1,
    )


def test_a_step_9_percent_above_both_mains_passes() -> None:
    v = _verdict("slower_9")
    assert (v.failed, v.void, v.code) == ([], [], 0)


def test_a_step_under_1_s_never_fails() -> None:
    # mp2_pairs: 0.5 s in both mains, 0.99 s in the candidate, 98% above.
    v = _verdict("under_1s")
    assert (v.failed, v.void, v.code) == ([], [], 0)


def test_mains_11_percent_apart_void_the_step() -> None:
    v = _verdict("mains_apart")
    assert (v.failed, v.void, v.code) == (
        [],
        ["mp2_density: the mains differ by more than 10%"],
        1,
    )


def test_a_changed_width_fails() -> None:
    v = _verdict("same", candidate_log="widths_narrowed.log")
    assert (v.failed, v.void, v.code) == (
        ["mp2_density: widths differ from main's"],
        [],
        1,
    )


def test_the_width_lines_read() -> None:
    # log_widths' lines by step, in order; hessian_response's CPHF sweep
    # line is no width.
    assert timing.load_widths(_DATA / "widths.log") == {
        "mp2_pairs": [
            "one transform, its aux batches of at most 1861 of the 1861 rows"
        ],
        "mp2_density": [
            "blocks of 59 of the 59 active occupied, 1 blocks, B_ia resident, within "
            "2147483648 B ([mp2] mem_per_gpu, the default)"
        ],
    }


def test_the_scope_timings_are_no_widths(tmp_path: Path) -> None:
    # flow::scope's summary lines share the `step '<name>':` form but carry
    # a wall time and a sync count; a nested one is indented and may name
    # its GPU. Only the width lines are kept.
    log = tmp_path / "run.log"
    stamp = "[2026-12-08 06:50:00.000] [4101] [info]"
    log.write_text(
        "\n".join(
            [
                f"{stamp} [mod.rs:105] step 'df_hessian': the cross terms in 7 "
                "batches of at most 12 of the 80 occupied columns",
                f"{stamp} [scope.rs:182] step 'df_hessian': three-center and "
                "cross terms: 1 ×, 32.923s; 5982 syncs, 22.113s blocked",
                f"{stamp} [scope.rs:182] step 'hessian_response':   derivative "
                "J/K (gpu1): 12 ×, 13.898ms; 814 syncs, 125.250µs blocked",
                f"{stamp} [hessian_response.rs:900] hessian_response: the atom "
                "batches of at most 8 of the 38 atoms",
            ]
        )
        + "\n"
    )
    assert timing.load_widths(log) == {
        "df_hessian": [
            "the cross terms in 7 batches of at most 12 of the 80 occupied columns"
        ],
        "hessian_response": ["the atom batches of at most 8 of the 38 atoms"],
    }


def test_the_gradient_notice_is_no_width(tmp_path: Path) -> None:
    # The hessian step's notice of a gradient off a stationary point shares
    # the `step '<name>':` form, but its number is the run's state, not a
    # batch width. Only the width line beside it is kept, and the hessian
    # step logs none.
    log = tmp_path / "run.log"
    stamp = "[2026-12-08 06:50:00.000] [4101]"
    log.write_text(
        "\n".join(
            [
                f"{stamp} [info] [mod.rs:95] step 'df_hessian': the cross terms "
                "in 7 batches of at most 12 of the 80 occupied columns",
                f"{stamp} [warning] [sum.rs:446] step 'hessian': the gradient's "
                "largest component is 3.142e-4 hartree/bohr, above 1e-4: the "
                "frequencies are not those of a stationary point",
            ]
        )
        + "\n"
    )
    assert timing.load_widths(log) == {
        "df_hessian": [
            "the cross terms in 7 batches of at most 12 of the 80 occupied columns"
        ]
    }


def test_a_step_is_its_run_and_sync() -> None:
    times = timing.load_timing(_DATA / "same" / "main.json")
    assert times == pytest.approx(
        {
            "eri": 2.0,
            "scf": 1.5,
            "mp2_pairs": 0.5,
            "mp2_density": 10.0,
            "mp2_gradient": 0.7,
        }
    )


def test_a_step_is_its_run_write_and_sync() -> None:
    # The candidate of `same` times scf's write apart from its body, 300 ms
    # and 150 ms where the mains' records, from before `write`, have 450 ms
    # of body: the same step time.
    candidate = timing.load_timing(_DATA / "same" / "candidate.json")
    assert candidate == pytest.approx(timing.load_timing(_DATA / "same" / "main.json"))


def test_compare_exits_by_the_verdict(tmp_path: Path) -> None:
    # The command line over run directories: exit 1 on the failing triple,
    # 2 on a debug build's record.
    for role in ("main", "candidate", "main_again"):
        run = tmp_path / role
        (run / "fbf_output").mkdir(parents=True)
        shutil.copy(
            _DATA / "slower_11" / f"{role}.json", run / "fbf_output" / "timing.json"
        )
        shutil.copy(_DATA / "widths.log", run / "run.log")
    runs = [str(tmp_path / r) for r in ("main", "candidate", "main_again")]
    assert timing.main(["compare", *runs]) == 1
    record = tmp_path / "candidate" / "fbf_output" / "timing.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"profile": "debug"}))
    assert timing.main(["compare", *runs]) == 2


def _records(case: str) -> list:
    """`case`'s triple, every run's log widths.log, as `Record`s to edit."""
    return [
        timing.Record(
            timing.load_timing(_DATA / case / f"{role}.json"),
            timing.load_widths(_DATA / "widths.log"),
        )
        for role in ("main", "candidate", "main_again")
    ]


def test_a_step_added_or_dropped_on_purpose_passes_where_named() -> None:
    # The candidate adds `mp2` and drops `mp2_pairs`, with its width line:
    # unnamed, each fails; named with --changed, each passes.
    main, candidate, again = _records("same")
    candidate.times["mp2"] = 2.0
    del candidate.times["mp2_pairs"]
    del candidate.widths["mp2_pairs"]
    v = timing.compare(main, candidate, again)
    assert (v.failed, v.void, v.code) == (
        [
            "mp2_pairs: not in candidate",
            "mp2_pairs: widths differ from main's",
            "mp2: not in main, main again",
        ],
        [],
        1,
    )
    v = timing.compare(main, candidate, again, ("mp2", "mp2_pairs"))
    assert (v.failed, v.void, v.code) == ([], [], 0)


def test_a_named_step_in_one_main_alone_still_fails() -> None:
    # --changed names what the candidate adds or drops; a step the mains
    # disagree on is no such change.
    main, candidate, again = _records("same")
    del again.times["mp2_density"]
    v = timing.compare(main, candidate, again, ("mp2_density",))
    assert (v.failed, v.code) == (["mp2_density: not in main again"], 1)


def test_compare_takes_changed_on_the_command_line(tmp_path: Path) -> None:
    for role in ("main", "candidate", "main_again"):
        run = tmp_path / role
        (run / "fbf_output").mkdir(parents=True)
        record = json.loads((_DATA / "same" / f"{role}.json").read_text())
        if role == "candidate":
            record["steps"] = [s for s in record["steps"] if s["name"] != "eri"]
        (run / "fbf_output" / "timing.json").write_text(json.dumps(record))
        shutil.copy(_DATA / "widths.log", run / "run.log")
    runs = [str(tmp_path / r) for r in ("main", "candidate", "main_again")]
    assert timing.main(["compare", *runs]) == 1
    assert timing.main(["compare", *runs, "--changed", "eri"]) == 0
