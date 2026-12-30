/// `(n)!!` over odd `n`, the empty product for `n <= 1`.
pub(crate) fn double_factorial(n: i32) -> f64 {
    let mut result = 1.0;
    let mut k = n;
    while k > 1 {
        result *= f64::from(k);
        k -= 2;
    }
    result
}

/// The angular Gaussian-moment inner product the harmonic table is
/// normalized under: the product over axes of `(p + q - 1)!!`, zero if
/// any axis sum is odd.
pub(crate) fn monomial_gram(p: [i32; 3], q: [i32; 3]) -> f64 {
    let mut result = 1.0;
    for axis in 0..3 {
        let s = p[axis] + q[axis];
        if s % 2 != 0 {
            return 0.0;
        }
        result *= double_factorial(s - 1);
    }
    result
}

/// The row of the Cartesian monomial `p` within its shell of momentum
/// `l`.
pub(crate) fn row_of(l: i32, p: [i32; 3]) -> usize {
    super::cartesian_powers(l)
        .iter()
        .position(|&q| q == p)
        .unwrap()
}
