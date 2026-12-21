use super::*;

/// `BasisShell.ShellZipsParallelArrays`.
#[test]
fn shell_zips_parallel_arrays() {
    let shell = Shell::zipped(
        2,
        &[3.0, 0.5],
        &[0.25, 0.75],
        Double3 {
            x: 1.0,
            y: 2.0,
            z: 3.0,
        },
    );
    assert_eq!(shell.angular_momentum(), 2);
    assert_eq!(shell.nprimitives(), 2);
    assert_eq!(shell.primitives()[1].exponent, 0.5);
    assert_eq!(shell.primitives()[1].coefficient, 0.75);
    assert_eq!(shell.center().z, 3.0);
    assert_eq!(shell.function_count_cart(), 6); // Cartesian, what the kernels evaluate
    assert_eq!(shell.function_count_sphe(), 5); // 2l+1, what the shell means
}

/// The ceiling is the forked device header's `kMaxAngularMomentum`: the
/// test reads `device_headers/angular_momentum.h`, never the C++
/// tree's.
#[test]
fn ceiling_matches_device_header() {
    let header = include_str!("../../../device_headers/angular_momentum.h");
    let definition = "inline constexpr int32_t kMaxAngularMomentum = ";
    let mut values = header
        .lines()
        .filter_map(|line| line.trim().strip_prefix(definition))
        .map(|rest| rest.strip_suffix(';').expect("the definition ends in ;"));
    let value: i32 = values
        .next()
        .expect("the header defines kMaxAngularMomentum")
        .parse()
        .expect("an integer literal");
    assert!(values.next().is_none(), "one definition");
    assert_eq!(MAX_ANGULAR_MOMENTUM, value);
}
