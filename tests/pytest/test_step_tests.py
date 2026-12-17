"""devtools/step_tests.py: the steps' tests classified against their rule
(docs/testing.md, "The move list"), over fake trees under tmp_path and a
fake gate log, and once over this checkout's steps/tests/ for its time.
Nothing here builds, runs cargo or needs a GPU."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look their module up by name.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


step_tests = _load("devtools_step_tests", _ROOT / "devtools" / "step_tests.py")

_COMMON = """
pub fn converged(config: Config) -> Run {
    run(config, Backing::Real).expect("the chain runs")
}
pub fn round_trip<S>(config: Config) {
    let ran = run(config, Backing::Real).unwrap();
}
"""

_DEVICE = """
fn config_of(extra: &str) -> Config {
    common::chain_with("h2o.xyz", "[mp2]\\nfrozen_core = 1\\n")
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_energy_matches_pyscf() {
    let run = common::converged(config_of(""));
    let want = common::data("mp2.json"); // "a { brace" in a comment
    let _ = run.plan.output(Mp2Step);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_energy_matches_pyscf() {
    if fast_tests() {
        return;
    }
    let s = "}{";
    let run = common::converged(config_of(""));
    let _ = run.plan.output(Mp2Step);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_give_one_gpus_energy() {
    let run = common::converged(config_of(""));
    let _ = run.plan.output(Mp2Step);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_steps_round_trip() {
    common::round_trip::<Mp2Step>(config_of(""));
}
"""

_DIRECT = """
use fb_cc::eom::right::RightPhase;

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_right_sigma_matches_the_dense_one() {
    let phase = RightPhase::new(&store);
    let least = fb_integrals::df_eri::EriManager::jk_least(1, 2);
}
"""

_HOST = """
#[test]
fn a_host_plan_runs_its_steps() {
    let run = run(common::chain("h2o.xyz"), Backing::Real);
}
#[test]
fn an_empty_input_is_refused() {
    let Err(e) = run(common::chain("h2o.xyz"), Backing::Real) else { panic!() };
}
"""


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    tests = tmp_path / "tests"
    (tests / "common").mkdir(parents=True)
    (tests / "common" / "mod.rs").write_text(_COMMON)
    for name, src in files.items():
        (tests / f"{name}.rs").write_text(src)
    return tests


def _classified(tmp_path: Path, files: dict[str, str]) -> dict:
    return {f.stem: f for f in step_tests.classify(_tree(tmp_path, files))}


def test_two_chain_runs_for_one_target_convert(tmp_path: Path) -> None:
    f = _classified(tmp_path, {"mp2_device": _DEVICE})["mp2_device"]
    kinds = {c.name: c.kind for c in f.cases}
    assert kinds == {
        "waters_energy_matches_pyscf": "chain",
        "ammoniums_energy_matches_pyscf": "chain",
        "two_logical_gpus_give_one_gpus_energy": "wrapper",
        "the_steps_round_trip": "round trip",
    }
    assert f.chains == {"mp2": 2}
    assert [c.slow for c in f.cases] == [False, True, False, False]
    assert "mp2.json" in f.data
    assert (f.over, f.klass, f.issue) == (True, "converts", 3605)
    assert f.arrays.startswith("C and ε of h2o")


def test_one_chain_run_a_target_fits(tmp_path: Path) -> None:
    one = _DEVICE.split("#[test]\n#[ignore", 2)
    src = one[0] + "#[test]\n#[ignore" + one[1]
    f = _classified(tmp_path, {"mp2_device": src})["mp2_device"]
    assert (f.over, f.klass, f.issue) == (False, "fits", None)


_FACILITIES = """
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_amplitudes_round_trip_with_no_iteration() {
    let run = common::converged(config_of(""));
    let _ = run.plan.output(Mp2Step);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_turn_reports_its_stages() {
    let mut config = config_of("");
    config.sync_stages = true;
    let run = common::converged(config);
    let _ = run.plan.output(Mp2Step);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_gpus_turn_waits_only_in_its_rings() {
    let run = common::converged(config_of(""));
    let _ = run.plan.output(Mp2Step);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_device_cap_is_the_free_memory() {
    let bus = MainBus::setup(config_of(""), Backing::Real).unwrap();
    let cap = &bus.ledger().caps().device[0];
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_response_past_the_cap_builds_its_terms() {
    let run = common::converged(config_of(""));
    let _ = run.plan.output(Mp2Step);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_batched_store_gives_the_whole_stores_terms() {
    let run = common::converged(config_of(""));
    let _ = run.plan.output(Mp2Step);
}
"""


def test_the_wrappers_facilities_are_no_second_chain_run(tmp_path: Path) -> None:
    # #3777: a hand-rolled round trip, a stage report, a host-wait count and
    # a device or host cap are the wrapper's, as doc_check's step_tests.rs
    # reads them; a second real chain run beside them still converts.
    one = _DEVICE.split("#[test]\n#[ignore", 2)
    src = one[0] + "#[test]\n#[ignore" + one[1] + _FACILITIES
    f = _classified(tmp_path, {"mp2_device": src})["mp2_device"]
    kinds = [c.kind for c in f.cases]
    assert kinds == ["chain"] + ["wrapper"] * 6, kinds
    assert (f.over, f.klass) == (False, "fits")
    f = _classified(tmp_path / "again", {"mp2_device": _DEVICE + _FACILITIES})[
        "mp2_device"
    ]
    assert f.chains == {"mp2": 2}
    assert f.klass == "converts"


def test_a_direct_call_moves_and_a_budget_read_is_none(tmp_path: Path) -> None:
    f = _classified(tmp_path, {"eom_right_device": _DIRECT})["eom_right_device"]
    assert f.cases[0].direct == ["fb_cc::RightPhase::new"]
    assert not f.cases[0].through_probe
    assert (f.klass, f.issue) == ("moves", 3607)


def test_a_host_files_plans_are_no_chain_runs(tmp_path: Path) -> None:
    f = _classified(tmp_path, {"steps_host": _HOST})["steps_host"]
    assert [c.kind for c in f.cases] == ["host", "refusal"]
    assert f.klass == "fits"


def test_a_decided_file_stays_and_a_facility_whatever_it_runs(tmp_path: Path) -> None:
    direct = _DIRECT.replace("fb_cc::eom::right::", "fb_scf::")
    files = _classified(
        tmp_path, {"cubic_response_device": direct, "runs_device": _DEVICE}
    )
    assert files["cubic_response_device"].klass == "stays"
    assert files["runs_device"].klass == "stays"
    # A decided file holding a second chain run per target converts.
    files = _classified(tmp_path / "again", {"hessian_response_device": _DEVICE})
    assert files["hessian_response_device"].klass == "converts"


def test_mask_blanks_strings_and_comments_only() -> None:
    src = 'let a = "{"; // }\nlet b = r#"}"#; /* { */ fn f() { \'}\' }'
    masked = step_tests.mask(src)
    assert len(masked) == len(src)
    assert masked.count("{") == 1 and masked.count("}") == 1
    assert "fn f()" in masked


_LOG = """\
     Running unittests src/lib.rs (target/cuda/debug/deps/fb_mcscf-0123)
{ok} 2.00s
     Running tests/mp2_device.rs (target/cuda/debug/deps/mp2_device-4567)
{ok} 9.00s
     Running unittests src/lib.rs (target/cuda/debug/deps/fb_steps-89ab)
{ok} 1.00s
     Running unittests src/main.rs (target/cuda/debug/deps/free_breakfast-cdef)
{ok} 0.00s
     Running tests/mp2_device.rs (target/cuda/debug/deps/mp2_device-0011)
{ok} 12.50s
push:   tier 4: ok (30s run, 40s build)
""".replace(
    "{ok}", "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; finished in"
)


def test_the_seconds_are_fb_steps_binaries_from_the_log(tmp_path: Path) -> None:
    log = tmp_path / "push-tier4.log"
    log.write_text(_LOG)
    per, figures = step_tests.gate_seconds(log)
    assert per["mp2_device"] == 12.5
    assert per["fb_steps"] == 1.0
    assert "fb_mcscf" not in per
    assert figures == {"binaries": 24.5, "count": 5.0, "run": 30.0, "build": 40.0}
    text = step_tests.report(
        step_tests.classify(_tree(tmp_path, {"mp2_device": _DEVICE})),
        per,
        figures,
        None,
    )
    assert "| `mp2_device` | 12.5 |" in text
    assert "process start and listing take 6 s" in text
    assert "| fb-steps alone | (needs cargo) | 14 | 1 | 12 |" in text


def test_a_binarys_modules_are_its_former_files(tmp_path: Path) -> None:
    tests = _tree(tmp_path, {"chain_vram": _DEVICE})
    (tests / "device").mkdir()
    (tests / "device" / "main.rs").write_text("mod mp2_device;\n")
    (tests / "device" / "mp2_device.rs").write_text(_DEVICE)
    files = {f.stem: f for f in step_tests.classify(tests)}
    assert set(files) == {"chain_vram", "mp2_device"}
    assert files["mp2_device"].chains == {"mp2": 2}


_FOLDED = """\
     Running unittests src/lib.rs (target/cuda/debug/deps/fb_steps-89ab)
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; finished in 0.00s
     Running tests/device/main.rs (target/cuda/debug/deps/device-0011)
test mp2_device::waters_energy ... ok <2.500s>
test mp2_device::ammonias_energy ... ok <1.000s>
test eri_device::b ... ok <0.250s>
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; finished in 3.80s
"""


def test_a_folded_binarys_files_take_their_cases_seconds(tmp_path: Path) -> None:
    log = tmp_path / "nightly.log"
    log.write_text(_FOLDED)
    per, _ = step_tests.gate_seconds(log)
    assert per["device"] == 3.8
    assert per["mp2_device"] == 3.5
    assert per["eri_device"] == 0.25


def test_an_unreadable_tree_or_log_exits_2(tmp_path: Path) -> None:
    assert step_tests.main(["--tests", str(tmp_path / "none")]) == 2
    tests = _tree(tmp_path, {})
    assert step_tests.main(["--tests", str(tests), "--log", str(tmp_path / "x")]) == 2
    assert step_tests.main(["selections"]) == 2


def test_the_checkouts_tree_classifies_every_file_in_seconds() -> None:
    tests = _ROOT / "steps" / "tests"
    start = time.monotonic()
    files = step_tests.classify(tests)
    assert time.monotonic() - start < 10
    folded = {p.stem for p in tests.glob("*/*.rs") if (p.parent / "main.rs").is_file()}
    want = {p.stem for p in tests.glob("*.rs")} | folded - {"main"}
    assert {f.stem for f in files} == want
    assert all(f.klass in ("fits", "moves", "converts", "stays") for f in files)
