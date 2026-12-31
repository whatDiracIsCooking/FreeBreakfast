//! The one-root assembly (`docs/nevpt2_cubic.md`, "One root, assembled"),
//! which `nevpt2_cubic_assembly_device` checks and the one-root body's
//! cases compare against: the parts each probe produces ([`cas_probe`],
//! [`n_probe`], [`z_probe`], [`zc_probe`], one plan each at the point),
//! by name ([`assembly_parts`]) or all summed by `cubic::accumulate`
//! ([`assembly`]), and the stacks the one-root body takes. The body's
//! cases read the parts committed ([`stored`]); `assembly` alone computes
//! them.

pub(crate) mod cas_probe;
pub(crate) mod n_probe;
pub(crate) mod stored;
pub(crate) mod z_probe;
pub(crate) mod zc_probe;

use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::{read, total};
use common::nevpt2_water::{self as water, Contraction};
use fb_ci::strings::StringSet;
use fb_core::dense::jacobi;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::cubic::{accumulate, cas_parts};

use crate::common;

/// The parts' names, in [`Assembly::parts`]' order.
pub(crate) const PARTS: [&str; 10] = [
    "e3",
    "skeleton",
    "cas",
    "z_terms",
    "skeleton_second",
    "rotation",
    "product",
    "koo_rows",
    "multiplier_z",
    "multiplier_zc",
];

/// The one-root cubic at a point from its probed parts
/// (`nevpt2_cubic_assembly_device`'s "The parts").
pub(crate) struct Assembly {
    /// Each part, in [`PARTS`]' order, over the assembly's coordinates.
    pub parts: Vec<Vec<f64>>,
    /// The k = 3 arrays' bars, `e3`'s then `skeleton`'s.
    pub bars: [Vec<f64>; 2],
    /// Their sum, symmetrized.
    pub total: Vec<f64>,
    /// The sum's largest asymmetry before it, and its sum rule.
    pub asymmetry: f64,
    pub sum_rule: f64,
}

/// `t`, `n³`, projected by the symmetric `n × n` `proj` on every index.
pub(crate) fn projected(t: &[f64], proj: &[f64], n: usize) -> Vec<f64> {
    let mut out = t.to_vec();
    for axis in 0..3 {
        let stride = n.pow(2 - axis);
        let mut next = vec![0.0; out.len()];
        for (e, o) in next.iter_mut().enumerate() {
            let (hi, i, lo) = (e / (stride * n), e / stride % n, e % stride);
            *o = (0..n)
                .map(|j| proj[i * n + j] * out[(hi * n + j) * stride + lo])
                .sum();
        }
        out = next;
    }
    out
}

/// `contraction` as the committed arrays' names spell it.
pub(crate) fn scheme(contraction: Contraction) -> &'static str {
    match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The condition number of the symmetric positive `n × n` `a`.
pub(crate) fn condition(a: &[f64], n: usize) -> f64 {
    let (mut d, mut vectors) = (a.to_vec(), vec![0.0; n * n]);
    jacobi(&mut d, &mut vectors, n);
    let spectrum = d.iter().step_by(n + 1);
    let largest = spectrum.clone().fold(0.0_f64, |l, v| l.max(*v));
    largest / spectrum.fold(f64::INFINITY, |l, v| l.min(*v))
}

/// The committed k = 3 array `set` at `p`'s contraction: its values and
/// their bar.
fn k3(p: &Point, set: &str) -> (Vec<f64>, Vec<f64>) {
    let (n, tag) = (p.coordinates(), scheme(p.contraction));
    let n3 = n.pow(3);
    let (shape, v) = read(&format!("{set}_{tag}.npy"));
    assert_eq!(shape, [5, n, n, n], "{set}_{tag}.npy's shape");
    (v[..n3].to_vec(), v[n3..2 * n3].to_vec())
}

/// The plane's projector at `p`, `n × n`: column x is `total::in_plane`
/// of the unit Cartesian x.
pub(crate) fn plane_projector(p: &Point) -> Vec<f64> {
    let n = p.coordinates();
    let mut proj = vec![0.0; n * n];
    for x in 0..n {
        let mut e = vec![0.0; n];
        e[x] = 1.0;
        for (y, v) in total::in_plane(p, &e).into_iter().enumerate() {
            proj[y * n + x] = v;
        }
    }
    proj
}

/// `n_probe`'s plan at `p`: `skeleton_second`, `rotation` and `product`.
fn n_probe_parts(p: &Point) -> [Vec<f64>; 3] {
    let extra = n_probe::Extra {
        contraction: p.contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        stacks: n_probe::stacks(p),
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, n_probe::Probe, extra);
    let got = plan
        .output(n_probe::Probe)
        .got
        .lock()
        .expect("unpoisoned")
        .take();
    got.expect("the n_parts probe ran").parts
}

/// `z_probe`'s parts at `p`, each from its own plan and only if asked for:
/// `koo_rows`, off the plan at λ^C, and `multiplier_z`, the plan at λ̃^C.
fn z_parts(p: &Point, koo_rows: bool, multiplier_z: bool) -> [Option<Vec<f64>>; 2] {
    let tag = scheme(p.contraction);
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, dim) = (p.coordinates(), pairs.count(), p.root.len());
    let size = count + dim;
    let (nr, oo) = split(&p.tangents.kappa, &pairs, m);
    let (_, zx) = read(&format!("responses_zx_{tag}.npy"));
    let lambda = &zx[..n * size];

    let koo = koo_rows.then(|| {
        let at_lambda = z_probe::probe_at(p, lambda);
        let (shape, shares) = read(&format!("b_shares_{tag}.npy"));
        let n_param = shape[1];
        assert_eq!(shape, [3, n_param, n], "b_shares_{tag}.npy's shape");
        let (mut cas_z, mut gamma) = (vec![0.0; n * count], vec![0.0; n * count]);
        for c in 0..n {
            for q in 0..m {
                for pp in q + 1..m {
                    if let Some(at) = pairs.position(pp, q) {
                        cas_z[c * count + at] =
                            shares[(n_param + at) * n + c] + shares[(2 * n_param + at) * n + c];
                        gamma[c * count + at] = at_lambda.hats[c][pp + m * q];
                    }
                }
            }
        }
        cas_parts::rows(&pairs, m, &p.multipliers.x, (&nr, &oo), (&cas_z, &gamma))
    });
    let at_tilde = multiplier_z.then(|| {
        let sets = (
            StringSet::new(a, w.electrons.0).expect("the α strings"),
            StringSet::new(a, w.electrons.1).expect("the β strings"),
        );
        let half: Vec<f64> = (oo.iter().zip(&nr)).map(|(o, r)| o + 0.5 * r).collect();
        let turn = cas_parts::frame_multipliers(
            &pairs,
            (m, nc, a),
            &half,
            &p.multipliers.z_o,
            (&p.root, &[1.0], (&sets.0, &sets.1)),
        );
        let tilde: Vec<f64> = (lambda.iter().zip(turn)).map(|(l, t)| l + t).collect();
        z_probe::probe_at(p, &tilde).a
    });
    [koo, at_tilde]
}

/// The parts named in `wanted` at `p`, in its order, each as
/// [`assembly`] sums it (`nevpt2_cubic_assembly_device`'s "The parts",
/// "The coordinates under SC"). Only the plans those parts come from run:
/// `cas_probe`'s for `cas` or `z_terms`, `n_probe`'s for
/// `skeleton_second`, `rotation` or `product`, `z_probe`'s at λ^C for
/// `koo_rows` and at λ̃^C for `multiplier_z`, `zc_probe`'s for
/// `multiplier_zc`; `e3` and `skeleton` are committed.
///
/// # Panics
/// If a name is none of [`PARTS`], a probe's plan fails or a committed
/// array is missing or misshapen.
pub(crate) fn assembly_parts(p: &Point, wanted: &[&str]) -> Vec<Vec<f64>> {
    let at = |name: &str| {
        (PARTS.iter().position(|part| *part == name))
            .unwrap_or_else(|| panic!("{name} is no part of the assembly"))
    };
    let mut asked = [false; PARTS.len()];
    for name in wanted {
        asked[at(name)] = true;
    }
    let wants = |name: &str| asked[at(name)];
    let mut parts: [Option<Vec<f64>>; PARTS.len()] = Default::default();

    if wants("e3") {
        parts[at("e3")] = Some(k3(p, "k3_relaxed").0);
    }
    if wants("skeleton") {
        parts[at("skeleton")] = Some(k3(p, "k3_adjoint").0);
    }
    if wants("cas") || wants("z_terms") {
        let [cas, z_terms] = cas_probe::probe_at(p).parts;
        parts[at("cas")] = Some(cas);
        parts[at("z_terms")] = Some(z_terms);
    }
    if ["skeleton_second", "rotation", "product"]
        .into_iter()
        .any(wants)
    {
        let [skeleton_second, rotation, product] = n_probe_parts(p);
        parts[at("skeleton_second")] = Some(skeleton_second);
        parts[at("rotation")] = Some(rotation);
        parts[at("product")] = Some(product);
    }
    let [koo, at_tilde] = z_parts(p, wants("koo_rows"), wants("multiplier_z"));
    parts[at("koo_rows")] = koo;
    parts[at("multiplier_z")] = at_tilde;
    if wants("multiplier_zc") {
        let (_, zcx) = read(&format!("zcx_{}.npy", scheme(p.contraction)));
        parts[at("multiplier_zc")] = Some(zc_probe::probe_at(p, &zcx).a);
    }

    if p.contraction == Contraction::Sc {
        let (n, proj) = (p.coordinates(), plane_projector(p));
        for (part, name) in parts.iter_mut().zip(PARTS) {
            if !["skeleton_second", "rotation", "product"].contains(&name) {
                *part = part.take().map(|t| projected(&t, &proj, n));
            }
        }
    }
    (wanted.iter())
        .map(|name| parts[at(name)].clone().expect("its plan ran"))
        .collect()
}

/// The parts at `p` and their sum (`nevpt2_cubic_assembly_device`'s "The
/// parts").
///
/// # Panics
/// If a probe's plan fails or a committed array is missing or misshapen.
pub(crate) fn assembly(p: &Point) -> Assembly {
    summed(p, assembly_parts(p, &PARTS))
}

/// `parts`, [`PARTS`]' in order, summed at `p`.
fn summed(p: &Point, parts: Vec<Vec<f64>>) -> Assembly {
    let n = p.coordinates();
    let mut bars = [k3(p, "k3_relaxed").1, k3(p, "k3_adjoint").1];
    if p.contraction == Contraction::Sc {
        // A bar through |P| on every index bounds the projected array's.
        let abs: Vec<f64> = (plane_projector(p).iter()).map(|x| x.abs()).collect();
        bars = bars.map(|b| projected(&b, &abs, n));
    }
    let mut total = vec![0.0; n.pow(3)];
    let refs: Vec<&[f64]> = parts.iter().map(Vec::as_slice).collect();
    let (asymmetry, sum_rule) = accumulate(&refs, &mut total, n);
    Assembly {
        parts,
        bars,
        total,
        asymmetry,
        sum_rule,
    }
}

/// κ's stack split into (κ_nr, κ_oo) at `pairs`, `n_mo²` a coordinate.
pub(crate) fn split(kappa: &[f64], pairs: &Pairs, m: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut nr, mut oo) = (kappa.to_vec(), kappa.to_vec());
    for (e, (n, o)) in nr.iter_mut().zip(oo.iter_mut()).enumerate() {
        let (pp, q) = (e % (m * m) % m, e % (m * m) / m);
        match pp != q && pairs.position(pp.max(q), pp.min(q)).is_some() {
            true => *o = 0.0,
            false => *n = 0.0,
        }
    }
    (nr, oo)
}

/// `stack`, a column of `len` a coordinate, projected into the plane a
/// parameter at a time under SC (`total::in_plane`), as is under PC.
pub(crate) fn in_plane_stack(p: &Point, stack: &[f64], len: usize) -> Vec<f64> {
    if p.contraction == Contraction::Pc {
        return stack.to_vec();
    }
    let n = p.coordinates();
    let mut out = stack.to_vec();
    for j in 0..len {
        let row: Vec<f64> = (0..n).map(|c| stack[c * len + j]).collect();
        for (c, v) in total::in_plane(p, &row).into_iter().enumerate() {
            out[c * len + j] = v;
        }
    }
    out
}

/// Every coordinate's stacks at `p` and z^c,C's columns over them
/// (`nevpt2_cubic_one_root_functional_device`'s "The inputs", "The
/// coordinates under SC"): ḣ, Ḃ, ċ off the root, κ the total and κ_nr;
/// then z^c,C, `n_mo²` a coordinate.
pub(crate) fn inputs(p: &Point, zcx: &[f64]) -> ([Vec<f64>; 5], Vec<f64>) {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (k, m2) = (p.coordinates(), m * m);
    let sc = p.contraction == Contraction::Sc;
    let mut out: [Vec<f64>; 5] = Default::default();
    for x in 0..k {
        let mut d = vec![0.0; k];
        d[x] = 1.0;
        if sc {
            d = total::in_plane(p, &d);
        }
        let t = p.along(&d);
        let along: f64 = p.root.iter().zip(&t.c_dot).map(|(u, v)| u * v).sum();
        let c: Vec<f64> = (t.c_dot.iter().zip(&p.root))
            .map(|(u, r)| u - along * r)
            .collect();
        let mut nr = t.kappa.clone();
        for qq in 0..m {
            for pp in 0..m {
                if pp == qq || pairs.position(pp.max(qq), pp.min(qq)).is_none() {
                    nr[pp + m * qq] = 0.0;
                }
            }
        }
        for (o, v) in out.iter_mut().zip([&t.h_dot, &t.b_dot, &c, &t.kappa, &nr]) {
            o.extend_from_slice(v);
        }
    }
    let mut zcs = zcx[..k * m2].to_vec();
    if sc {
        for e in 0..m2 {
            let row: Vec<f64> = (0..k).map(|y| zcx[y * m2 + e]).collect();
            for (y, v) in total::in_plane(p, &row).into_iter().enumerate() {
                zcs[y * m2 + e] = v;
            }
        }
    }
    (out, zcs)
}
