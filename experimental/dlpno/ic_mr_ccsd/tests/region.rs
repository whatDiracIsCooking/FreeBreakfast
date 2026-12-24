//! The region near the active space (#6321) against the dense integrals and
//! a direct fit:
//!
//! - **at zero thresholds** `h`, `f_active` and every block of g are the ones
//!   over the golden's canonical orbitals, rotated: `h` is the one-electron
//!   matrix with the field of the frozen orbitals and of the LMOs outside
//!   the region, added up here, not taken off F⁰;
//! - **at the defaults** `h`, `f_active` and the region's closed-shell field,
//!   summed here from g's blocks, are F⁰; and every block of B is a fit made
//!   here from `fb_host_scf`'s three-centre integrals over the same lists;
//! - **the pairs' natural orbitals** are within the region's virtual ones;
//! - the same bits at any number of threads, and from AO integrals held.

use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::linalg::{add, cholesky, matmul, solve_lower, transposed};
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, load};
use fb_dlpno_ic_mr_ccsd::plan::Space;
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::region::{Region, Regions};
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;
use fb_dlpno_mp2::local_fit::metric_block;
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::rhf::core_hamiltonian;
use fb_host_scf::three_center::{pair_count, tensor_into};

/// `h` and g against the dense ones, hartree.
const DENSE_BAR: f64 = 1e-9;
/// F⁰ from its parts, hartree.
const FOCK_BAR: f64 = 1e-10;
/// B against the direct fit.
const FIT_BAR: f64 = 1e-11;
/// A pair's natural orbitals after the way in and out.
const CARRY_BAR: f64 = 1e-11;

const SPACES: [Space; 3] = [Space::Core, Space::Active, Space::Virtual];
fn case(name: &str) -> (Reference, Casscf) {
    let golden = load(name).unwrap();
    let casscf = Casscf::new(&golden).unwrap();
    (golden, casscf)
}

/// The three bonds of the first atom, the doubly bonded end carbon of
/// `butene` and of `hexene`: the LMOs with the nearest centroids.
fn first_carbon((golden, casscf): &(Reference, Casscf)) -> Vec<usize> {
    let c = golden.molecule.molecule.positions()[0];
    let distance = |i: &usize| {
        let [x, y, z] = casscf.orbitals.lmos.centroids[*i];
        (x - c.x).hypot(y - c.y).hypot(z - c.z)
    };
    let mut lmos: Vec<usize> = (0..casscf.orbitals.n_lmo()).collect();
    lmos.sort_by(|i, j| distance(i).total_cmp(&distance(j)));
    lmos.truncate(3);
    lmos.sort_unstable();
    lmos
}

fn region(
    (golden, casscf): &(Reference, Casscf),
    thresholds: &MrThresholds,
    members: &[usize],
) -> Region {
    Regions::new(casscf, &golden.molecule.molecule, &thresholds.ccsd.mp2)
        .unwrap()
        .region(members)
        .unwrap()
}

fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()))
}

/// `Xᵀ M Y`, M square.
fn between(x: &[f64], m: &[f64], y: &[f64]) -> Vec<f64> {
    let n = m.len().isqrt();
    let (nx, ny) = (x.len() / n, y.len() / n);
    let my = matmul(m, (n, n), false, y, (n, ny), false);
    matmul(x, (n, nx), true, &my, (n, ny), false)
}

/// `2 J − K` of the doubly occupied orbitals `c`, or `J − K / 2` of the
/// density over them.
fn ao_field(fit: &Fit, c: &[f64], density: Option<&[f64]>) -> Vec<f64> {
    let nao = fit.nao();
    let n = c.len() / nao;
    let mut twice = vec![0.0; n * n];
    twice.iter_mut().step_by(n + 1).for_each(|x| *x = 2.0);
    let cd = matmul(c, (nao, n), false, density.unwrap_or(&twice), (n, n), false);
    let (mut j, k) = jk(fit, &matmul(&cd, (nao, n), false, c, (nao, n), true));
    add(&mut j, -0.5, &k);
    j
}

/// Every orbital's tensor over the golden's canonical orbitals and then its
/// four axes turned, one at a time, into the region's.
fn dense_g(fit: &Fit, canonical: &[f64], turn: &[f64]) -> Vec<f64> {
    let (nao, naux) = (fit.nao(), fit.naux());
    let m = canonical.len() / nao;
    let n = turn.len() / m;
    let mut b = Vec::with_capacity(naux * m * m);
    for k in 0..naux {
        let ao: Vec<f64> = (0..nao * nao)
            .map(|at| {
                let (mu, nu) = (at % nao, at / nao);
                fit.coefficients()[lower_index(mu.max(nu), mu.min(nu)) * naux + k]
            })
            .collect();
        b.extend(between(canonical, &ao, canonical));
    }
    let mut g = matmul(&b, (m * m, naux), false, &b, (m * m, naux), true);
    for _ in 0..4 {
        // (p, rest) → (rest, p'), so four times are all four in order.
        let rest = g.len() / m;
        g = transposed(&matmul(turn, (m, n), true, &g, (m, rest), false), (n, rest));
    }
    g
}

/// The block of the n⁴ array over `spaces`.
fn cut(region: &Region, g: &[f64], spaces: [Space; 4]) -> Vec<f64> {
    let n = region.n();
    let [p, q, r, s] = spaces.map(|x| region.range(x));
    let mut out = Vec::new();
    for s in s {
        for r in r.clone() {
            for q in q.clone() {
                out.extend(p.clone().map(|p| g[p + n * (q + n * (r + n * s))]));
            }
        }
    }
    out
}

/// Every LMO, one of the two, and the active space alone.
#[test]
fn at_zero_thresholds_it_is_the_dense_integrals() {
    let case = case("h2o_sym");
    let (golden, casscf) = &case;
    let nao = golden.nao;
    let orbitals = &casscf.orbitals;
    let basis = golden.molecule.basis().unwrap();
    let fit = Fit::new(&basis, &golden.molecule.aux_basis().unwrap()).unwrap();
    let canonical = &golden.c[nao * golden.n_frozen..];
    for members in [&[0, 1][..], &[1], &[]] {
        let region = region(&case, &MrThresholds::zero(), members);
        assert_eq!(region.naux(), golden.naux);
        assert_eq!(region.virtuals.len(), golden.n_virtual);
        assert_eq!(
            region.n(),
            members.len() + golden.n_active + golden.n_virtual
        );
        let turn = between(canonical, &orbitals.reference.s, &region.coefficients);
        let over = |ao: &[f64]| {
            let matrix = between(canonical, ao, canonical);
            between(&turn, &matrix, &turn)
        };

        let mut outside = golden.frozen().to_vec();
        for i in (0..orbitals.n_lmo()).filter(|i| !members.contains(i)) {
            outside.extend_from_slice(&orbitals.lmos.coefficients[nao * i..][..nao]);
        }
        let mut h = core_hamiltonian(&basis, &golden.molecule.molecule);
        add(&mut h, 1.0, &ao_field(&fit, &outside, None));
        let off_h = difference(&region.h, &over(&h));
        let f = ao_field(&fit, golden.active(), Some(&casscf.gamma));
        let off_f = difference(&region.f_active, &over(&f));

        let dense = dense_g(&fit, canonical, &turn);
        let mut off_g = 0.0_f64;
        for p in SPACES {
            for q in SPACES {
                for r in SPACES {
                    for s in SPACES {
                        let spaces = [p, q, r, s];
                        let block = region.g(spaces);
                        off_g = off_g.max(difference(&block, &cut(&region, &dense, spaces)));
                    }
                }
            }
        }
        println!("h2o_sym {members:?}: h {off_h:.1e}, f_active {off_f:.1e}, g {off_g:.1e}");
        assert!(off_h.max(off_f).max(off_g) < DENSE_BAR, "{members:?}");
    }
}

/// `Σ_oo' d [(pq|oo') − ½ (po|o'q)]` for every p and q, from g's blocks.
fn field_of(region: &Region, of: Space, density: &[f64]) -> Vec<f64> {
    let n = region.n();
    let no = region.range(of).len();
    let mut out = vec![0.0; n * n];
    for p in SPACES {
        for q in SPACES {
            let (ps, qs) = (region.range(p), region.range(q));
            let (np, nq) = (ps.len(), qs.len());
            let (j, k) = (region.g([p, q, of, of]), region.g([p, of, of, q]));
            for a in 0..np {
                for b in 0..nq {
                    out[ps.start + a + n * (qs.start + b)] = (0..no * no)
                        .map(|at| {
                            let (x, y) = (at % no, at / no);
                            density[at]
                                * (j[a + np * (b + nq * at)]
                                    - 0.5 * k[a + np * (x + no * (y + no * b))])
                        })
                        .sum();
                }
            }
        }
    }
    out
}

#[test]
fn its_parts_are_the_fock_matrix() {
    for name in ["butene", "hexene"] {
        let case = case(name);
        let casscf = &case.1;
        let members = first_carbon(&case);
        let region = region(&case, &MrThresholds::default(), &members);
        let nc = members.len();
        let mut twice = vec![0.0; nc * nc];
        twice.iter_mut().step_by(nc + 1).for_each(|x| *x = 2.0);
        let mut sum = field_of(&region, Space::Core, &twice);
        let active = field_of(&region, Space::Active, &casscf.gamma);
        let off_f = difference(&region.f_active, &active);
        add(&mut sum, 1.0, &active);
        add(&mut sum, 1.0, &region.h);
        let fock = between(&region.coefficients, &casscf.fock, &region.coefficients);
        let off = difference(&sum, &fock);

        // The virtual orbitals are quasi-canonical, and orthonormal.
        let virtuals = region.range(Space::Virtual);
        let c = &region.coefficients[casscf.orbitals.nao() * virtuals.start..];
        let own = between(c, &casscf.fock, c);
        let mut diagonal = own.clone();
        for (at, x) in diagonal.iter_mut().enumerate() {
            if at % (virtuals.len() + 1) != 0 {
                *x = 0.0;
            }
        }
        let off_v = difference(&own, &region.virtuals.fock).max(difference(&own, &diagonal));
        println!(
            "{name} {members:?}: {} PAOs, {} virtuals, {} AOs of {}, {} fitting functions of {}: \
             F⁰ {off:.1e}, f_active {off_f:.1e}, virtuals {off_v:.1e}",
            region.virtuals.paos.len(),
            virtuals.len(),
            region.aos.len(),
            casscf.orbitals.nao(),
            region.naux(),
            casscf.orbitals.aux_atoms.len(),
        );
        assert!(off.max(off_f).max(off_v) < FOCK_BAR);
    }
}

/// `butene`, and `hexene` with a coarser cut of the AOs, where every list is
/// a part of the molecule's.
#[test]
fn its_fit_is_a_direct_one_over_the_same_lists() {
    let default = MrThresholds::default();
    let mut coarse = default;
    coarse.ccsd.mp2.t_cut_c = 0.3;
    for (name, thresholds) in [("butene", default), ("hexene", coarse)] {
        let case = case(name);
        let (golden, casscf) = &case;
        let (nao, naux) = (golden.nao, golden.naux);
        let region = region(&case, &thresholds, &first_carbon(&case));
        let (n, nk) = (region.n(), region.naux());
        assert!(region.virtuals.paos.len() < nao && nk < naux);
        if name == "hexene" {
            assert!(region.aos.len() < nao && region.virtuals.len() < golden.n_virtual);
        }

        let mut tensor = vec![0.0; naux * pair_count(nao)];
        tensor_into(
            &golden.molecule.basis().unwrap(),
            &golden.molecule.aux_basis().unwrap(),
            &mut tensor,
        );
        let mut c = region.coefficients.clone();
        for (at, x) in c.iter_mut().enumerate() {
            if region.aos.binary_search(&(at % nao)).is_err() {
                *x = 0.0;
            }
        }
        let mut direct = Vec::with_capacity(n * n * nk);
        for &k in &region.aux {
            let ao: Vec<f64> = (0..nao * nao)
                .map(|at| {
                    let (mu, nu) = (at % nao, at / nao);
                    tensor[lower_index(mu.max(nu), mu.min(nu)) * naux + k]
                })
                .collect();
            direct.extend(between(&c, &ao, &c));
        }
        let mut direct = transposed(&direct, (n * n, nk));
        let metric = metric_block(&casscf.orbitals.metric, &region.aux);
        solve_lower(&cholesky(&metric, nk).unwrap(), nk, false, &mut direct);
        let mut worst = 0.0_f64;
        for p in SPACES {
            for q in SPACES {
                let ps = region.range(p);
                let want: Vec<f64> = region
                    .range(q)
                    .flat_map(|q| direct[nk * (ps.start + n * q)..nk * (ps.end + n * q)].to_vec())
                    .collect();
                worst = worst.max(difference(&region.block([p, q]), &want));
            }
        }
        println!("{name}: {} AOs of {nao}, B {worst:.1e}", region.aos.len());
        assert!(worst < FIT_BAR, "{name}: {worst:e}");
    }
}

#[test]
fn a_pairs_orbitals_are_in_it() {
    let case = case("butene");
    let (_, casscf) = &case;
    let orbitals = &casscf.orbitals;
    let thresholds = MrThresholds::default();
    let members = first_carbon(&case);
    let region = region(&case, &thresholds, &members);
    let pairs = classify(orbitals, &thresholds.ccsd).unwrap();
    let mut seen = 0;
    for (p, state) in pairs.states.iter().enumerate() {
        if !state.pair.iter().all(|i| members.contains(i)) {
            continue;
        }
        seen += 1;
        let row = |list: &[usize], own: &[usize]| own.iter().all(|x| list.contains(x));
        assert!(row(&region.virtuals.paos, &state.domain.paos));
        assert!(row(&region.aux, pairs.domains.pair_aux.row(p)));
        let space = Virtuals::new(&orbitals.paos, state.domain.paos.clone(), state.q.clone());
        let (nv, n) = (region.virtuals.len(), space.len());
        let into = region.carry_in(&space, &orbitals.paos);
        let from = region.carry_out(&space, &orbitals.paos);
        let back = matmul(&from, (n, nv), false, &into, (nv, n), false);
        let mut one = vec![0.0; n * n];
        one.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
        let off = difference(&back, &one);
        println!("pair {:?}: {n} PNOs, {off:.1e}", state.pair);
        assert!(off < CARRY_BAR, "{:?}: {off:e}", state.pair);
    }
    assert_eq!(seen, 6, "every pair of the members is kept");
}

#[test]
fn without_active_orbitals_there_is_no_active_field() {
    let case = case("h2o_cas00");
    let region = region(&case, &MrThresholds::zero(), &[0, 1, 2, 3]);
    assert_eq!(region.n_active, 0);
    assert!(region.f_active.iter().all(|&x| x == 0.0));
    assert!(
        region
            .g([Space::Core, Space::Active, Space::Core, Space::Active])
            .is_empty()
    );
}

#[test]
fn the_bits_do_not_depend_on_the_threads() {
    let case = case("ethylene_90");
    let spaces = [Space::Core, Space::Virtual, Space::Active, Space::Virtual];
    let on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let region = region(&case, &MrThresholds::default(), &[0, 2]);
            let g = region.g(spaces);
            (region, g)
        })
    };
    assert!(on(1) == on(4));
}

/// The regions of the active space, of one LMO, of three and of all, from
/// the integrals held for the three and for all: over the same AOs, over a
/// part of them, and past them. At this `t_cut_c` the three have fewer.
#[test]
fn held_integrals_change_no_bit() {
    let case = case("hexene");
    let mut thresholds = MrThresholds::default().ccsd.mp2;
    thresholds.t_cut_c = 0.3;
    let regions = Regions::new(&case.1, &case.0.molecule.molecule, &thresholds).unwrap();
    let near = first_carbon(&case);
    let every: Vec<usize> = (0..case.0.n_core).collect();
    let held = [regions.holding(&near), regions.holding(&every)];
    let aos = [&[][..], &near[..1], &near, &every].map(|members| {
        let region = regions.region(members).unwrap();
        for held in &held {
            assert!(held.region(members).unwrap() == region, "{members:?}");
        }
        region.aos.len()
    });
    println!("AOs {aos:?}");
    assert!(aos[2] < aos[3]);
}

/// A cutoff that leaves an orbital nothing is an error, not an empty region.
#[test]
fn an_empty_domain_is_refused() {
    let (golden, casscf) = case("h2o_sym");
    let mut thresholds = MrThresholds::default().ccsd.mp2;
    thresholds.t_cut_mkn = 1e3;
    let error = Regions::new(&casscf, &golden.molecule.molecule, &thresholds).unwrap_err();
    assert!(error.to_string().contains("t_cut_mkn"), "{error}");
}
