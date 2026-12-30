//! The runner of the tree's property tests (`docs/testing.md`, "Fuzzing"):
//! a fixed seed and the gate's case count, each overridden by proptest's
//! own `PROPTEST_RNG_SEED` and `PROPTEST_CASES`, and a failure that names
//! both and the command running the property alone. Included by path in
//! each crate's property tests, `fb-core`'s and `fb-core-gpu`'s, so the
//! package and target it names are the including test's.

use proptest::strategy::Strategy;
use proptest::test_runner::{Config, RngSeed, TestCaseResult, TestRunner};

/// The seed a property runs from when `PROPTEST_RNG_SEED` is not set.
pub(crate) const SEED: u64 = 2306;

/// The cases a property draws when `PROPTEST_CASES` is not set: the gate's
/// count, which keeps each property well under the 1.5 s bar in a debug
/// build.
pub(crate) const GATE_CASES: u32 = 1024;

/// Run `test` over `strategy` from the seed, and on a failure panic with
/// the seed, the case count, the shrunk input and the command that runs
/// the property `name`, the including file's test of that name, alone. The
/// seed and the command are printed before the first case too, so a
/// process that aborts mid-property still names them.
///
/// # Panics
/// If a property fails, or `PROPTEST_RNG_SEED` or `PROPTEST_CASES` is not
/// a number.
pub(crate) fn check<S: Strategy>(
    name: &str,
    strategy: S,
    test: impl Fn(S::Value) -> TestCaseResult,
) {
    let env = |var: &str| {
        std::env::var(var).ok().map(|v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{var}={v} is not a number"))
        })
    };
    let seed = env("PROPTEST_RNG_SEED").unwrap_or(SEED);
    let cases = env("PROPTEST_CASES").map_or(GATE_CASES, |c| {
        u32::try_from(c).unwrap_or_else(|_| panic!("PROPTEST_CASES={c} does not fit a u32"))
    });
    let alone = format!(
        "PROPTEST_RNG_SEED={seed} PROPTEST_CASES={cases} cargo test --locked -p {} --test {} -- \
         {name} --exact",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_CRATE_NAME"),
    );
    eprintln!("{name}: seed {seed}, {cases} cases; alone: {alone}");
    let mut runner = TestRunner::new(Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        // The seed reproduces a failure: no regression file is written.
        failure_persistence: None,
        ..Config::default()
    });
    if let Err(e) = runner.run(&strategy, test) {
        panic!("{name} failed from seed {seed} over {cases} cases: {e}\nreproduce alone: {alone}");
    }
}
