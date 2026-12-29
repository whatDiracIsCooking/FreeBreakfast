#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

use super::*;

#[test]
fn exit_codes_are_pinned() {
    use ErrorKind::*;
    let pinned = [
        (InvalidConfig, 1),
        (Allocation, 2),
        (GpuRuntime, 3),
        (Io, 4),
        (Divergence, 5),
        (MaxIterationsExceeded, 6),
        (Unsupported, 7),
        (Numerical, 8),
    ];
    for (kind, code) in pinned {
        assert_eq!(kind.exit_code(), code, "{kind:?}");
    }
}

#[test]
fn every_factory_makes_its_own_kind() {
    use ErrorKind::*;
    let made = [
        (Error::allocation("m"), Allocation),
        (Error::io("m"), Io),
        (Error::gpu("m"), GpuRuntime),
        (Error::config("m"), InvalidConfig),
        (Error::divergence("m"), Divergence),
        (Error::max_iterations_exceeded("m"), MaxIterationsExceeded),
        (Error::unsupported("m"), Unsupported),
        (Error::numerical("m"), Numerical),
    ];
    for (error, kind) in made {
        assert_eq!(error.kind, kind);
        assert_eq!(error.message, "m");
    }
}

fn detect(raw: i32) -> Result<i32> {
    if raw <= 0 {
        return Err(Error::config(format!("count {raw} must be positive")));
    }
    Ok(raw)
}

fn propagate(raw: i32) -> Result<i32> {
    let n = detect(raw)?;
    Ok(n * 2)
}

#[test]
fn the_origin_is_the_detection_site_through_propagation() {
    let error = propagate(-1).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert_eq!(error.message, "count -1 must be positive");
    assert_eq!(error.origin.file(), file!());
    // The factory call in `detect`, not the `?` in `propagate`.
    let source = include_str!("tests.rs");
    let detect_line = source
        .lines()
        .position(|l| l.contains("return Err(Error::config(format!(\"count"))
        .unwrap() as u32
        + 1;
    assert_eq!(error.origin.line(), detect_line);
    assert_eq!(propagate(3), Ok(6));
}

/// Catches a context entry lost, or printed in the wrong order or
/// form: `with_context` pushes outermost last, and the message prints
/// each entry after it in brackets, innermost first.
#[test]
fn context_prints_innermost_first_in_brackets() {
    let error = Error::gpu("launch failed")
        .with_context("k@stream0")
        .with_context("scf iteration 3");
    assert_eq!(error.context, ["k@stream0", "scf iteration 3"]);
    assert_eq!(
        error.to_string(),
        "launch failed [k@stream0] [scf iteration 3]"
    );
}

#[test]
fn check_or_abort_unwraps_success() {
    assert_eq!(check_or_abort(Ok::<_, Error>(7)), 7);
    check_or_abort(Status::Ok(()));
}
