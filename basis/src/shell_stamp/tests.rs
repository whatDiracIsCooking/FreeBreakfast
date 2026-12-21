use super::*;
use crate::moments_tests::double_factorial;

/// `BasisShellStamp.ZipsParallelArrays`.
#[test]
fn zips_parallel_arrays() {
    let stamp = ShellStamp::zipped(1, &[3.0, 0.5], &[0.25, 0.75]);
    assert_eq!(stamp.angular_momentum(), 1);
    assert_eq!(stamp.nprimitives(), 2);
    assert_eq!(stamp.primitives()[0].exponent, 3.0);
    assert_eq!(stamp.primitives()[1].coefficient, 0.75);
    assert_eq!(stamp.function_count_cart(), 3);
    assert_eq!(stamp.function_count_sphe(), 3);
}

/// `BasisShellStamp.NormalizesEachPrimitive`, at its 1e-12.
#[test]
fn normalizes_each_primitive() {
    for l in 0..=3 {
        let stamp = ShellStamp::zipped(l, &[2.0, 0.3], &[0.4, 0.6]).primitive_normalized();
        for (i, alpha, c) in [(0, 2.0, 0.4), (1, 0.3, 0.6)] {
            let norm = (2.0 * alpha / PI).powf(0.75) * (4.0 * alpha).powf(f64::from(l) / 2.0)
                / double_factorial(2 * l - 1).sqrt();
            let got = stamp.primitives()[i].coefficient;
            assert!((got - c * norm).abs() <= 1e-12, "l = {l}: {got}");
            assert_eq!(stamp.primitives()[i].exponent, alpha);
        }
    }
}

/// `BasisShellStamp.PlaceCopiesMomentumAndPrimitivesAtTheCenter`.
#[test]
fn place_copies_momentum_and_primitives_at_the_center() {
    let stamp = ShellStamp::zipped(2, &[1.5, 0.2], &[0.3, 0.7]);
    let shell = stamp.place(Double3 {
        x: 0.5,
        y: -1.0,
        z: 2.5,
    });
    assert_eq!(shell.angular_momentum(), 2);
    assert_eq!(shell.primitives(), stamp.primitives());
    assert_eq!(shell.center().x, 0.5);
    assert_eq!(shell.center().y, -1.0);
    assert_eq!(shell.center().z, 2.5);
}
