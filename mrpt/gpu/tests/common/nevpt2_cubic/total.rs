//! The NEVPT2 cubic harness's total along the one-root directional
//! reference's direction (`docs/nevpt2_cubic.md`, "The 2n+1 form", eq.
//! cubic; "The residuals"; "The bars", the total's row), SC and PC, at
//! a [`Point`]'s point: E^abv = D_abv L |_λ + Σ_(ab|v) λ^·D g, against
//! aᵀ R(v) b of `tests/data/nevpt2_cubic/directional_<case><sc|pc>.npy`,
//! the case's prefix empty at the water and `doublet_` at the doublet.
//!
//! - **The total** ([`total`]): [`third::path_third`]'s L along (a, b, v)
//!   at the point's multipliers, plus λ^v·D_ab g + λ^a·D_bv g + λ^b·D_av g
//!   ([`multiplier::second`] at the caller's λ^d and their bars), each on
//!   its own rungs h, 2h, 4h: L's third difference needs a finer step than
//!   the term's second. Its value and error bar ([`Total::richardson`]) are
//!   the parts' sums, each part's |R(h) − R(2h)| plus its rounding (L's
//!   1.375 σ / h³, the term's 1.5 σ / h²), with the multipliers' bars
//!   propagated.
//! - **The reference** ([`Reference`]): the committed R(v), its direction
//!   v and its bound; aᵀ R(v) b's bar the bound times ‖a‖₁ ‖b‖₁, each
//!   element within it.
//! - **The direction under SC** ([`in_plane`]): the point is Cs, and SC is
//!   not differentiable along an a′–a″ κ, so the total takes v's in-plane
//!   part. For a and b in the plane E^ab(v − v_in) is zero by the
//!   reflection, so aᵀ R(v) b is E^ab v_in.
//! - **The residuals' share** ([`residual_estimate`]): S = 3 τ ‖A⁻¹‖ (2 +
//!   ‖(Z, z)‖) max|H|, τ the CP columns' tolerance plus the point's ‖g‖,
//!   ‖A⁻¹‖ `responses.json`'s and max|H| the reference's centre Hessian's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;

use serde_json::Value;

use super::super::nevpt2_water::{self as water, Contraction, Multipliers};
use super::multiplier::{self, Term};
use super::point::Point;
use super::skeleton::RESOLVED;
use super::third::{self, Third};

/// The total's two parts, each on its own ladder (the module's "The
/// total").
pub(crate) struct Total {
    /// L's terms along (a, b, v).
    pub third: Third,
    /// L's rounding at one evaluation.
    pub sigma: f64,
    /// Σ_(ab|v) λ^·D g.
    pub term: Term,
}

impl Total {
    /// The total's R and its error bar, the parts' sums (the module's
    /// "The total").
    pub(crate) fn richardson(&self) -> (f64, f64) {
        let ((l, l_error), (m, m_error)) = (self.third_part(), self.term.richardson(2));
        (l + m, l_error + m_error)
    }

    /// L's R(h) and its error bar alone.
    pub(crate) fn third_part(&self) -> (f64, f64) {
        let (r, e) = self.third.ladder(0, self.sigma).richardson();
        (r[0], e[0])
    }

    /// Each part's ladder ratio (D(2h) − D(4h)) / (D(h) − D(2h)), L's then
    /// the multiplier term's, and whether its spread |D(h) − D(2h)| is
    /// past ten times its rounding (1.125 σ / h³ for L, as
    /// `skeleton::Ladder::ratios` counts it, and `Term::ratio`'s), so that
    /// the ratio shows the stencil's order.
    pub(crate) fn ratios(&self) -> [(f64, bool); 2] {
        let [d1, d2, d4] = [0, 1, 2].map(|k| self.third.d[k][0]);
        let rounding = 1.125 * self.sigma / self.third.h.powi(3);
        [
            ((d2 - d4) / (d1 - d2), (d1 - d2).abs() > RESOLVED * rounding),
            self.term.ratio(2),
        ]
    }
}

/// E^abv at `p` along the unit directions `(a, b)` and `v`, λ^d with its
/// bar `along` for each of a, b, v, L's ladder from `h.0` and the
/// multiplier term's from `h.1` (the module's "The total").
///
/// # Panics
/// [`third::terms_at`]'s and [`multiplier::constraints_at`]'s.
pub(crate) fn total(
    p: &Point,
    (a, b, v): (&[f64], &[f64], &[f64]),
    along: [(&Multipliers<'_>, &Multipliers<'_>); 3],
    h: (f64, f64),
) -> Total {
    let third = third::path_third(p, (a, b, v), h.0);
    let at = third::terms_at(p, &vec![0.0; p.coordinates()]);
    let dirs = [a, b, v];
    let term = [(0, 1, 2), (1, 2, 0), (0, 2, 1)]
        .iter()
        .map(|&(x, y, z)| {
            multiplier::second(p, (dirs[x], dirs[y]), h.1).term(along[z].0, Some(along[z].1))
        })
        .fold(Term::default(), |s, t| s.plus(&t));
    Total {
        third,
        sigma: third::rounding(p, &at)[0],
        term,
    }
}

/// v's part in the molecule's plane, each atom's move less its share
/// along the normal, not renormalized (the module's "The direction under
/// SC").
pub(crate) fn in_plane(p: &Point, v: &[f64]) -> Vec<f64> {
    let at: Vec<[f64; 3]> = (p.water.molecule.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let [u, w] = [1, 2].map(|i| [0, 1, 2].map(|k| at[i][k] - at[0][k]));
    let n = [
        u[1] * w[2] - u[2] * w[1],
        u[2] * w[0] - u[0] * w[2],
        u[0] * w[1] - u[1] * w[0],
    ];
    let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut out = v.to_vec();
    for atom in out.chunks_mut(3) {
        let off: f64 = atom.iter().zip(&n).map(|(x, y)| x * y).sum::<f64>() / norm;
        atom.iter_mut()
            .zip(&n)
            .for_each(|(x, y)| *x -= off * y / norm);
    }
    out
}

/// The one-root directional reference of one case and contraction,
/// `tools/emit/nevpt2_cubic_reference.py`'s.
pub(crate) struct Reference {
    /// R(v), `n × n`, symmetric.
    pub r: Vec<f64>,
    pub direction: Vec<f64>,
    /// Each element's bound.
    pub bound: f64,
    /// The centre Hessian's largest |element|.
    pub max_hessian: f64,
    /// Under PC, the least kept metric eigenvalue over its largest.
    pub least_kept: Option<f64>,
}

/// The reference's directory, `tests/data/nevpt2_cubic/`.
pub(crate) fn reference_path(file: &str) -> std::path::PathBuf {
    crate::common::mcscf_data_dir()
        .join("nevpt2_cubic")
        .join(file)
}

fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

impl Reference {
    /// The water's committed reference under `c`.
    ///
    /// # Panics
    /// [`Reference::read_case`]'s.
    pub(crate) fn read(c: Contraction) -> Self {
        Self::read_case("", c)
    }

    /// The committed reference under `c` of the case whose key and files
    /// carry `prefix` (`directional.json`'s `<prefix><sc|pc>`).
    ///
    /// # Panics
    /// If the json or the array is missing or unreadable.
    pub(crate) fn read_case(prefix: &str, c: Contraction) -> Self {
        let key = format!("{prefix}{}", tag(c));
        let text = std::fs::read_to_string(reference_path("directional.json"));
        let doc: Value = serde_json::from_str(&text.expect("directional.json")).unwrap();
        let case = &doc["cases"][&key];
        let floats = |v: &Value| -> Vec<f64> {
            (v.as_array().expect("an array").iter())
                .map(|x| x.as_f64().unwrap_or(0.0))
                .collect()
        };
        let array = fb_io::npy::read_npy(&reference_path(&format!("directional_{key}.npy")))
            .expect("the reference's array");
        let max_hessian = (case["hessian"].as_array().expect("the hessian").iter())
            .flat_map(&floats)
            .fold(0.0_f64, |l, x| l.max(x.abs()));
        let least_kept = case.get("kept").map(|k| {
            floats(k)
                .into_iter()
                .filter(|&x| x > 0.0)
                .fold(f64::INFINITY, f64::min)
        });
        Self {
            r: array.data,
            direction: floats(&case["direction"]),
            bound: case["bound"].as_f64().expect("the bound"),
            max_hessian,
            least_kept,
        }
    }

    /// aᵀ R(v) b and its bar (the module's "The reference").
    pub(crate) fn contract(&self, a: &[f64], b: &[f64]) -> (f64, f64) {
        let n = a.len();
        let value = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| a[i] * self.r[i + n * j] * b[j])
            .sum();
        let one = |x: &[f64]| x.iter().map(|x| x.abs()).sum::<f64>();
        (value, self.bound * one(a) * one(b))
    }

    /// The largest |element| of R(v).
    pub(crate) fn largest(&self) -> f64 {
        self.r.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
    }
}

/// S at `p` (the module's "The residuals' share"), ‖A⁻¹‖ `inverse_norm`,
/// max|H| `max_hessian`.
pub(crate) fn residual_estimate(p: &Point, inverse_norm: f64, max_hessian: f64) -> f64 {
    let m = &p.multipliers;
    let norm = (m.z_o.iter().chain(&m.z_c))
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let tau = water::TOLERANCE + p.gradient_norm;
    3.0 * tau * inverse_norm * (2.0 + norm) * max_hessian
}
