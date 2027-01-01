//! `coupling::coupling` over CASPT2's passes on the host, no device (`docs/caspt2_gradient.md`,
//! "The coupling"): the four passes of `[nac] pieces`, over seeded densities
//! of a bent water in STO-3G with its JKFIT set, against `fb_mcscf::nac`'s
//! pass at a time and against the one pass of their sum.
//!
//! - h_PQ and d^XMS are their passes', d^CAS and d^PT2 theirs with their own
//!   CSF terms, `csf` the two terms' sum and the numerator
//!   h_PQ + (E_Q − E_P) (d^CAS + d^XMS + d^PT2) without them.
//! - The total is the options' table over them, d^XMS beside d^CAS in every
//!   row.
//! - Every term is linear in its pass, so the one pass of the sum, as the
//!   fold leaves it, gives the same total.
//!
//! Each within 1e-12 of the largest: some hundred terms a component, at ε.

#![expect(clippy::disallowed_macros, reason = "a test's own small arrays")]

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::primitives::max_abs;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core::types::Double3;
use fb_mcscf::nac::{csf_term, numerator};
use fb_mrpt::coupling::coupling;

/// Of the largest component.
const ROUNDING: f64 = 1e-12;
/// E_Q − E_P, hartree.
const EDIFF: f64 = -0.17;

/// A pass's D, W, W_PQ and three-center term.
type Pass = [Vec<f64>; 4];

fn water() -> Molecule {
    let atom = |symbol: &str, x: f64, y: f64, z: f64| Atom {
        position: Double3 { x, y, z },
        element: Element::from_symbol(symbol),
    };
    let atoms = [
        atom("O", 0.0, 0.0, 0.2),
        atom("H", 0.1, 1.4, -0.9),
        atom("H", 0.0, -1.5, -0.8),
    ];
    Molecule::new(atoms.to_vec(), 0, 1)
}

/// `got` against `want`, of the largest.
fn is(what: &str, got: &[f64], want: &[f64]) {
    let (off, largest) = (max_abs_diff(got, want), max_abs(want));
    assert!(off <= ROUNDING * largest, "{what}: {off:e} of {largest:e}");
}

#[test]
fn four_passes_are_their_pieces_and_the_one_pass_of_their_sum() {
    let molecule = water();
    let set = fb_io::basis::resolve_basis("sto-3g").unwrap();
    let fit = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap();
    let basis = set.primitive_normalized().place(&molecule).unwrap();
    let aux = fit.primitive_normalized().place(&molecule).unwrap();
    let sets = (&basis, &aux, &molecule);
    let (n, q) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let mut seeded = Seeded::splitmix64(7273);
    let passes: Vec<Pass> = (0..4)
        .map(|_| {
            let (d, w) = (seeded.symmetric(n), seeded.symmetric(n));
            [d, w, seeded.symmetric(q), seeded.uniform(9)]
        })
        .collect();
    let motion = [seeded.antisymmetric(n), seeded.antisymmetric(n)];
    let alone: Vec<Vec<f64>> = passes
        .iter()
        .map(|[d, w, metric, three]| {
            let mut out = vec![f64::NAN; 9];
            numerator(sets, (d, w, metric, three), &mut out);
            out
        })
        .collect();
    let terms = [0, 1].map(|k| {
        let mut out = vec![f64::NAN; 9];
        csf_term(&basis, &motion[k], &mut out);
        out
    });

    // The fold's pass: h_PQ + (E_Q − E_P) the others, and its basis motion.
    let fold: Pass = std::array::from_fn(|k| {
        (0..passes[0][k].len())
            .map(|i| passes[0][k][i] + EDIFF * (1..4).map(|j| passes[j][k][i]).sum::<f64>())
            .collect()
    });
    let both: Vec<f64> = (motion[0].iter().zip(&motion[1]))
        .map(|(a, b)| a + b)
        .collect();
    let zero = vec![0.0; n * n];

    // The total, the numerator, csf and the pieces.
    let assembled = |passes: &[Pass], [cas, pt2]: [&[f64]; 2], options| {
        let of: Vec<_> = (passes.iter())
            .map(|[d, w, metric, three]| (&d[..], &w[..], &metric[..], &three[..]))
            .collect();
        let pieces = if of.len() == 1 { 0 } else { of.len() * 9 };
        let mut into = [9, 9, 9, pieces].map(|len| vec![f64::NAN; len]);
        let [total, sum, csf, pieces] = &mut into;
        let onto = (&mut total[..], &mut sum[..], &mut csf[..], &mut pieces[..]);
        coupling(sets, &of, None, (cas, pt2), (EDIFF, options), onto);
        into
    };
    for options in [(false, false), (false, true), (true, false), (true, true)] {
        let [total, sum, csf, pieces] = assembled(&passes, [&motion[0], &motion[1]], options);
        let at = |k: usize| &pieces[9 * k..9 * (k + 1)];
        let with = |k: usize, csf: &[f64]| -> Vec<f64> {
            alone[k].iter().zip(csf).map(|(d, c)| d + c).collect()
        };
        is("h_PQ", at(0), &alone[0]);
        is("d^CAS", at(1), &with(1, &terms[0]));
        is("d^XMS", at(2), &alone[2]);
        is("d^PT2", at(3), &with(3, &terms[1]));
        let want: Vec<f64> = (0..9).map(|i| terms[0][i] + terms[1][i]).collect();
        is("csf", &csf, &want);
        let want: Vec<f64> = (0..9)
            .map(|i| alone[0][i] + EDIFF * (1..4).map(|k| alone[k][i]).sum::<f64>())
            .collect();
        is("the numerator", &sum, &want);
        let (mult_ediff, use_etfs) = options;
        let want: Vec<f64> = (0..9)
            .map(|i| {
                let kept = if use_etfs { 0.0 } else { csf[i] };
                let d = sum[i] / EDIFF + kept;
                if mult_ediff { EDIFF * d } else { d }
            })
            .collect();
        is("the total", &total, &want);

        let one = std::slice::from_ref(&fold);
        let [folded, ..] = assembled(one, [&both, &zero], options);
        is("the fold's total", &folded, &total);
    }
}
