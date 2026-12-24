//! What the spin-polarised functionals' tests (`tests/xc_spin_*.rs`) share:
//! the `xc_spin` goldens by row (`tests/data/README.md`, "`xc_spin`"), their
//! columns' names, a difference in one of the five variables, and the two
//! checks every functional owes, the closed-shell limit and the exchange of
//! the channels. A test takes this file by path:
//!
//! ```ignore
//! #[path = "common/xc_spin.rs"]
//! mod xc_spin;
//! for row in xc_spin::golden("gga_x_pbe") {
//!     let got = xc_spin::first(Functional::PbeX.eval_spin(row.rho, row.sigma));
//! }
//! ```

// Each test binary that takes this file uses the part it needs.
#![allow(dead_code)]

use std::path::PathBuf;

use fb_grid::xc::{Xc, XcSpin, XcSpin2};

/// The golden's polarisations and cosines, and its `s` step and count.
pub const ZETAS: [f64; 4] = [0.0, 0.3, 0.9, 1.0];
pub const COSINES: [f64; 3] = [1.0, 0.0, -1.0];
const N_S: usize = 21;

/// `[e, vrho_a, vrho_b, vsigma_aa, vsigma_ab, vsigma_bb]`, [`first`]'s order.
pub const FIRST: [&str; 6] = [
    "e",
    "vrho_a",
    "vrho_b",
    "vsigma_aa",
    "vsigma_ab",
    "vsigma_bb",
];

/// The second partials' names in [`second`]'s order.
pub const SECOND: [&str; 15] = [
    "v2rho2_aa",
    "v2rho2_ab",
    "v2rho2_bb",
    "v2rhosigma_a_aa",
    "v2rhosigma_a_ab",
    "v2rhosigma_a_bb",
    "v2rhosigma_b_aa",
    "v2rhosigma_b_ab",
    "v2rhosigma_b_bb",
    "v2sigma2_aa_aa",
    "v2sigma2_aa_ab",
    "v2sigma2_aa_bb",
    "v2sigma2_ab_ab",
    "v2sigma2_ab_bb",
    "v2sigma2_bb_bb",
];

/// The value and first partials in one array, by [`FIRST`].
pub fn first(xc: XcSpin) -> [f64; 6] {
    let ([ra, rb], [aa, ab, bb]) = (xc.vrho, xc.vsigma);
    [xc.e, ra, rb, aa, ab, bb]
}

/// The second partials in one array, by [`SECOND`].
pub fn second(xc: XcSpin2) -> [f64; 15] {
    let mut out = [0.0; 15];
    out[..3].copy_from_slice(&xc.v2rho2);
    out[3..9].copy_from_slice(&xc.v2rhosigma);
    out[9..].copy_from_slice(&xc.v2sigma2);
    out
}

/// One row of a polarised golden.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// The row's number in the array.
    pub index: usize,
    /// Which density of the ladder, polarisation, `s` (`s = 0.5 i_s`) and
    /// cosine; the last two 0 in an LDA's.
    pub i_rho: usize,
    pub i_zeta: usize,
    pub i_s: usize,
    pub i_cosine: usize,
    pub rho: [f64; 2],
    pub sigma: [f64; 3],
    /// By [`FIRST`]; an LDA's `vsigma` 0.
    pub first: [f64; 6],
    /// By [`SECOND`]; an LDA's but its first three 0.
    pub second: [f64; 15],
}

impl Row {
    pub fn zeta(&self) -> f64 {
        ZETAS[self.i_zeta]
    }

    pub fn s(&self) -> f64 {
        0.5 * self.i_s as f64
    }

    /// Whether the beta channel is empty.
    pub fn is_empty_beta(&self) -> bool {
        self.i_zeta == ZETAS.len() - 1
    }
}

/// Every row of `tests/data/xc_spin_<code>.npy`, an LDA's or a GGA's, in the
/// array's order.
pub fn golden(code: &str) -> Vec<Row> {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(format!("xc_spin_{code}.npy"));
    let array = fb_io::npy::read_npy(&file).expect("the golden reads");
    let [n, columns] = array.shape[..] else {
        panic!("{code}: a table, not {:?}", array.shape)
    };
    let gga = match columns {
        8 => false,
        26 => true,
        other => panic!("{code}: {other} columns"),
    };
    // First axis fastest: column c is data[c * n..].
    let at = |c: usize, i: usize| array.data[c * n + i];
    let n_s = if gga { N_S } else { 1 };
    let mut rows = Vec::with_capacity(n);
    let mut i_rho = 0;
    while rows.len() < n {
        for (i_zeta, &zeta) in ZETAS.iter().enumerate() {
            let angles = if gga && zeta < 1.0 { 3 } else { 1 };
            for (i_s, i_cosine) in (0..n_s).flat_map(|s| (0..angles).map(move |c| (s, c))) {
                let i = rows.len();
                let mut row = Row {
                    index: i,
                    i_rho,
                    i_zeta,
                    i_s,
                    i_cosine,
                    rho: [at(0, i), at(1, i)],
                    sigma: [0.0; 3],
                    first: [0.0; 6],
                    second: [0.0; 15],
                };
                if gga {
                    row.sigma = std::array::from_fn(|c| at(2 + c, i));
                    row.first = std::array::from_fn(|c| at(5 + c, i));
                    row.second = std::array::from_fn(|c| at(11 + c, i));
                } else {
                    row.first[..3].copy_from_slice(&[2, 3, 4].map(|c| at(c, i)));
                    row.second[..3].copy_from_slice(&[5, 6, 7].map(|c| at(c, i)));
                }
                assert_eq!(row.is_empty_beta(), row.rho[1] == 0.0, "{code} row {i}");
                rows.push(row);
            }
        }
        i_rho += 1;
    }
    assert_eq!(rows.len(), n, "{code}");
    rows
}

/// `|got − want|` over `|want|`; 0 where they are equal, 0 and 0 among them.
pub fn rel(got: f64, want: f64) -> f64 {
    if got == want {
        0.0
    } else {
        (got - want).abs() / want.abs()
    }
}

/// The five-point central difference of `f(ρ, σ)`, element by element, in
/// variable `variable` of `ρ_a, ρ_b, σ_aa, σ_ab, σ_bb` with step `h`. Its
/// truncation is `h⁴ |f⁽⁵⁾| / 30`, and an error `δ` in `f` enters as
/// `1.5 δ / h` at most (the weights' absolute sum, 18/12).
pub fn difference<const N: usize>(
    rho: [f64; 2],
    sigma: [f64; 3],
    variable: usize,
    h: f64,
    f: impl Fn([f64; 2], [f64; 3]) -> [f64; N],
) -> [f64; N] {
    let at = |k: f64| {
        let (mut rho, mut sigma) = (rho, sigma);
        match variable {
            0 | 1 => rho[variable] += k * h,
            _ => sigma[variable - 2] += k * h,
        }
        f(rho, sigma)
    };
    let [m2, m1, p1, p2] = [-2.0, -1.0, 1.0, 2.0].map(at);
    std::array::from_fn(|i| (m2[i] - 8.0 * m1[i] + 8.0 * p1[i] - p2[i]) / (12.0 * h))
}

/// The closed-shell limit's four `(name, got, want)`: `spin` at `ρ_a = ρ_b =
/// ρ/2` and `σ_aa = σ_ab = σ_bb = σ/4`, mapped by the chain rule onto the
/// closed-shell `closed` at `(ρ, σ)`. `ρ/2` and `σ/4` are exact.
pub fn closed_shell(
    rho: f64,
    sigma: f64,
    spin: impl Fn([f64; 2], [f64; 3]) -> XcSpin,
    closed: impl Fn(f64, f64) -> Xc,
) -> [(&'static str, f64, f64); 4] {
    let got = spin([rho / 2.0; 2], [sigma / 4.0; 3]);
    let want = closed(rho, sigma);
    let [aa, ab, bb] = got.vsigma;
    [
        ("e", got.e, want.e),
        ("vrho_a", got.vrho[0], want.vrho),
        ("vrho_b", got.vrho[1], want.vrho),
        ("vsigma", (aa + ab + bb) / 4.0, want.vsigma),
    ]
}

/// `xc` with the two channels exchanged: a functional at `(ρ_b, ρ_a)` and
/// `(σ_bb, σ_ab, σ_aa)` is this of its value at `(ρ_a, ρ_b)`.
pub fn swapped(xc: XcSpin) -> XcSpin {
    let ([ra, rb], [aa, ab, bb]) = (xc.vrho, xc.vsigma);
    XcSpin {
        e: xc.e,
        vrho: [rb, ra],
        vsigma: [bb, ab, aa],
    }
}

/// [`swapped`], of the second partials.
pub fn swapped2(xc: XcSpin2) -> XcSpin2 {
    let [aa, ab, bb] = xc.v2rho2;
    let [a_aa, a_ab, a_bb, b_aa, b_ab, b_bb] = xc.v2rhosigma;
    let [aa_aa, aa_ab, aa_bb, ab_ab, ab_bb, bb_bb] = xc.v2sigma2;
    XcSpin2 {
        v2rho2: [bb, ab, aa],
        v2rhosigma: [b_bb, b_ab, b_aa, a_bb, a_ab, a_aa],
        v2sigma2: [bb_bb, ab_bb, aa_bb, ab_ab, aa_ab, aa_aa],
    }
}
