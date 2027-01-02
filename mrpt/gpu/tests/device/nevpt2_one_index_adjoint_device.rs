//! `fb_mrpt::nevpt2::hessian_tangents::one_index_adjoint` on GPU 0 (tier
//! 4), against the tangent it is the adjoint of, `one_index`'s B part.
//!
//! - **The dot-product test** (`the_adjoint_is_one_indexs_by_duality`):
//!   ⟨O*_B(Λ), t⟩ = ⟨Λ, O(B, t)⟩ at a seeded B and Λ, each B_Q and Λ_Q
//!   symmetric, and a seeded t with no symmetry, within 1e-12 of
//!   |Λ| |B| |t|. The worst rounding of each side is its longest sum's
//!   terms times u = 1.1e-16 times 2 |Λ| |B| |t|, the factor the two
//!   terms of O: `n_aux n_mo² + n_mo` terms on the right, `n_aux n_mo +
//!   n_mo²` on the left, under 4.5e-13 together at [`SHAPE`].

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap: the harness allocates, not a step's body"
)]

use fb_core::testing::Seeded;
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::testing::{download, ledger, upload};
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::hessian_tangents::{one_index, one_index_adjoint};

/// 10 auxiliary functions over 13 orbitals; the transform reads no other
/// count.
const SHAPE: Functional = Functional {
    counts: Counts {
        aux: 10,
        core: 2,
        act: 4,
        virt: 7,
    },
    frozen: 0,
    electrons: 4,
    tile_bytes: TILE_BYTES,
};
/// The two sides' difference, of |Λ| |B| |t|.
const DUALITY: f64 = 1e-12;

/// A seeded `[p][q][Q]` tensor over [`SHAPE`], symmetric in (p, q).
fn symmetric_slabs(seeded: &mut Seeded) -> Vec<f64> {
    let (q, m) = (SHAPE.counts.aux, SHAPE.n_mo());
    let slabs: Vec<Vec<f64>> = (0..q).map(|_| seeded.symmetric(m)).collect();
    (0..m * m)
        .flat_map(|pair| slabs.iter().map(move |slab| slab[pair]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_adjoint_is_one_indexs_by_duality() {
    fb_core_gpu::check_library().unwrap();
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("one-index adjoint");
    let gpu = GpuResources::new(0, 0);
    let gpu = &*gpu.lock().unwrap();
    let stream = gpu.stream();
    let m = SHAPE.n_mo();
    let m2 = m * m;

    let mut seeded = Seeded::xorshift64(5051);
    let (b, lambda) = (symmetric_slabs(&mut seeded), symmetric_slabs(&mut seeded));
    let (h, t) = (seeded.symmetric(m), seeded.uniform(m2));
    let on = |host: &[f64]| upload(&budget, 0, stream, host).unwrap();
    let (b_d, lambda_d, h_d, t_d) = (on(&b), on(&lambda), on(&h), on(&t));
    let (mut h_out, mut b_out) = (on(&vec![0.0; m2]), on(&vec![0.0; b.len()]));
    // What the adjoint's output held is not read.
    let mut out = on(&vec![f64::NAN; m2]);

    one_index(
        gpu,
        &SHAPE,
        part(&h_d, 0, m2),
        part(&b_d, 0, b.len()),
        &t_d,
        &mut h_out,
        &mut b_out,
    )
    .unwrap();
    one_index_adjoint(gpu, &SHAPE, &b_d, &lambda_d, &mut out).unwrap();

    let down = |device| download(&budget, 0, stream, device).unwrap();
    let (left, right) = (dot(&down(&out), &t), dot(&lambda, &down(&b_out)));
    let scale = (dot(&lambda, &lambda) * dot(&b, &b) * dot(&t, &t)).sqrt();
    let off = (left - right).abs() / scale;
    println!(
        "⟨O*_B(Λ), t⟩ = {left:.15e}, ⟨Λ, O(B, t)⟩ = {right:.15e}, off by {off:.1e} of \
         |Λ| |B| |t| = {scale:.2e} (bar {DUALITY:.0e})"
    );
    assert!(off <= DUALITY, "the two sides differ by {off:e}");
}
