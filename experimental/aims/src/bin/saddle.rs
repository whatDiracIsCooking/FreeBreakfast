//! The zeroth-order saddle point against exact integrals on the cut (#4991's
//! diagnosis, kept as a not-gated probe): one TBF at the cut packet's centre
//! and its back-propagated child, both on the paths `run` gives them, their
//! two amplitudes integrated by the midpoint exponential of `H − iṠ` (`S = 1`:
//! the two are on different states), with the potential `⟨χ_i|E_I|χ_i⟩` and
//! the coupling `−(1/m)⟨χ_p|d_10 ∂|χ_c⟩` either at the centre and the
//! centroid (`note.md` §5, what the package does) or by quadrature over x.
//! `cargo run --release --locked --bin saddle`.

use fb_aims::basis::{Basis, Coupling, Elements};
use fb_aims::electronic::{Electronic, Signs, Surrogate, Want};
use fb_aims::gaussian::{Gaussian, Pair};
use fb_aims::model::{Cut, Diabatic};
use fb_aims::run::{Settings, run};
use fb_aims::spawn::{self, Direction, Spawning};
use fb_aims::trajectory::Tbf;
use num_complex::Complex64;

const DT: f64 = 1.0;
const STEPS: usize = 900;
const ALPHA: f64 = 0.5;
/// The quadrature: ±8 bohr about the pair's centre at 0.004 bohr, the
/// Gaussians' tails under e⁻³² and the narrow spike's 0.1 bohr in 50 points.
const HALF: usize = 2000;
const H: f64 = 0.004;

type Mat = [[Complex64; 2]; 2];

/// `E_0`, `E_1` and `d_01` at x in the model's own continuous convention.
fn electronic(s: &mut Surrogate<Cut>, x: f64) -> (f64, f64, f64) {
    let want = Want {
        couplings: vec![(0, 1)],
        ..Want::default()
    };
    let (p, _) = s.evaluate(&[x], &want, None).expect("off the intersection");
    let d = p.coupling(0, 1).expect("the wanted coupling")[0];
    (p.energies[0], p.energies[1], d)
}

/// `H − iṠ` of parent (upper, index 0) and child (lower, index 1).
fn generator(
    s: &mut Surrogate<Cut>,
    parent: &Tbf<fb_aims::electronic::Eigenvectors>,
    child: &Tbf<fb_aims::electronic::Eigenvectors>,
    exact_energy: bool,
    exact_coupling: bool,
) -> Mat {
    // One coordinate: its mass.
    let m = parent.masses()[0];
    let zero = Complex64::new(0.0, 0.0);
    let mut g = [[zero; 2]; 2];
    for (a, t) in [(0, parent), (1, child)] {
        let gauss = t.gaussian();
        let pair = Pair::new(gauss, gauss);
        let e = if exact_energy {
            let r0 = gauss.centre[0];
            (0..=2 * HALF)
                .map(|q| {
                    let x = r0 + (q as f64 - HALF as f64) * H;
                    let (e0, e1, _) = electronic(s, x);
                    let e = if t.state() == 1 { e1 } else { e0 };
                    gauss.value(&[x]).norm_sqr() * e * H
                })
                .sum()
        } else {
            t.potential()
        };
        g[a][a] =
            pair.kinetic(&[m]) + e - Complex64::new(0.0, 1.0) * pair.time_derivative(&t.motion());
    }
    let (gp, gc) = (parent.gaussian(), child.gaussian());
    let pair = Pair::new(gp, gc);
    // −(1/m) d_10 = (1/m) d_01.
    let h = if exact_coupling {
        let r0 = 0.5 * (gp.centre[0] + gc.centre[0]);
        let sum: Complex64 = (0..=2 * HALF)
            .map(|q| {
                let x = r0 + (q as f64 - HALF as f64) * H;
                let (_, _, d) = electronic(s, x);
                let dchi = Complex64::new(-2.0 * ALPHA * (x - gc.centre[0]), gc.momentum[0])
                    * gc.value(&[x]);
                gp.value(&[x]).conj() * d * dchi * H
            })
            .sum();
        sum / m
    } else {
        let (_, _, d) = electronic(s, pair.centroid()[0]);
        d * pair.gradient()[0] / m
    };
    g[0][1] = h;
    g[1][0] = h.conj();
    g
}

/// `exp(A) c` by its Taylor series; `‖A‖` is below 1e-2 a step here.
fn apply_exp(a: &Mat, c: [Complex64; 2]) -> [Complex64; 2] {
    let (mut term, mut sum) = (c, c);
    for n in 1..20 {
        let next = [
            a[0][0] * term[0] + a[0][1] * term[1],
            a[1][0] * term[0] + a[1][1] * term[1],
        ];
        term = [next[0] / n as f64, next[1] / n as f64];
        sum = [sum[0] + term[0], sum[1] + term[1]];
    }
    sum
}

fn main() {
    println!(
        "one TBF at the cut packet's centre (x = -4, p = 20, α = {ALPHA}) and its back-propagated \
         child, dt = {DT}, to t = {STEPS}; lower-state population"
    );
    println!(
        "{:<7} {:<22} {:>8} {:>8}",
        "cut", "elements", "joined", "from 0"
    );
    for (cut, name) in [(Cut::WIDE, "wide"), (Cut::NARROW, "narrow")] {
        let m = cut.mass();
        let mut s = Surrogate::new(cut, Signs::Off);
        let g = Gaussian::new(vec![-4.0], vec![20.0], 0.0, vec![ALPHA]);
        let parent = Tbf::new(&mut s, g, 1, &[m], vec![(1, 0)]).expect("the TBF");
        let settings = Settings {
            mode: Coupling::Vector,
            spawning: Spawning::new(Direction::Coupling),
            dt: DT,
            time: STEPS as f64 * DT,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Default::default(),
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let basis = Basis::new(
            vec![parent.clone()],
            vec![Complex64::new(1.0, 0.0)],
            settings.mode,
        );
        let out = run(&mut s, basis, 2, &settings).expect("the run");
        let spawn = &out.spawns[0];
        let at = (spawn.time / DT).round() as usize;
        let joined = (spawn.joined / DT).round() as usize;
        let mut path = vec![parent];
        for _ in 0..STEPS {
            let mut t = path.last().expect("a point").clone();
            t.step(&mut s, DT).expect("the parent's step");
            path.push(t);
        }
        let child = spawn::child(&mut s, &path[at], 0, Direction::Coupling, vec![], &[])
            .expect("the evaluation")
            .expect("a downward spawn is made");
        // The child from t = 0: back to the start, then forward.
        let (child, _) = spawn::back_propagate(&mut s, child, at, DT).expect("back");
        let mut cpath = vec![child];
        for _ in 0..STEPS {
            let mut t = cpath.last().expect("a point").clone();
            t.step(&mut s, DT).expect("the child's step");
            cpath.push(t);
        }
        for (exact_energy, exact_coupling, label) in [
            (false, false, "saddle point (the run)"),
            (true, false, "exact E"),
            (false, true, "exact coupling"),
            (true, true, "both exact"),
        ] {
            let mut lower = [0.0; 2];
            for (slot, start) in [joined, 0].into_iter().enumerate() {
                let mut c = [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)];
                let mut g0 = generator(
                    &mut s,
                    &path[start],
                    &cpath[start],
                    exact_energy,
                    exact_coupling,
                );
                for k in start..STEPS {
                    let g1 = generator(
                        &mut s,
                        &path[k + 1],
                        &cpath[k + 1],
                        exact_energy,
                        exact_coupling,
                    );
                    let a: Mat = std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            Complex64::new(0.0, -0.5 * DT) * (g0[i][j] + g1[i][j])
                        })
                    });
                    c = apply_exp(&a, c);
                    g0 = g1;
                }
                lower[slot] = c[1].norm_sqr() / (c[0].norm_sqr() + c[1].norm_sqr());
            }
            println!("{name:<7} {label:<22} {:>8.4} {:>8.4}", lower[0], lower[1]);
        }
        println!(
            "{name:<7} (the run itself: {:.4}; joined at t = {})",
            out.populations(2)[0],
            spawn.joined
        );
    }
}
