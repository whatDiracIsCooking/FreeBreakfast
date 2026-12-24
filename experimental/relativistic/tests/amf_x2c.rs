//! `fb_relativistic::amf_x2c` (#5651), one atom's block, against
//! `reference/amf_x2c.py` (`notes/amf_x2c.md`):
//!
//! - **The same formulas in numpy**: `ΔG` of O, S, Br (contracted
//!   cc-pVDZ, the baked SAD stamp) and I (contracted x2c-SVPall, PySCF's
//!   spherically averaged atomic density, committed) against the
//!   generator's build over libcint's integrals and PySCF's `X`, `R`,
//!   within 1e-8 of `J[D] − ½K[D]`'s largest element; and `ΔG` symmetric,
//!   and block-diagonal in l, to 1e-12 of that element.
//! - **The limit and its rate**: `ΔG` of O and S at `c × 10` over `c × 100`
//!   is 100 ± 5 (it is O(c⁻²)), and at `c × 1e4` it is below 1e-7 of the
//!   two-component matrix.

use std::time::Instant;

use fb_basis::BasisSet;
use fb_relativistic::amf_x2c::block;
use fb_relativistic::molecules::{self, BasisName, Contraction};

const REFERENCE_BAR: f64 = 1e-8;
const SHAPE_BAR: f64 = 1e-12;
const LIMIT_BAR: f64 = 1e-7;

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// One atom: its nuclear charge, contracted shells, density and the
/// reference stem.
struct Atom {
    z: i32,
    basis: BasisSet,
    density: Vec<f64>,
    case: String,
}

impl Atom {
    fn load(name: &str, set: BasisName) -> Atom {
        let test = molecules::load(name).unwrap();
        let z = i32::from(test.molecule.atoms()[0].element.z());
        let basis = test.basis_in(set, Contraction::Contracted).unwrap();
        let case = test.case(set, Contraction::Contracted);
        let density = match set {
            BasisName::CcPvdz => fb_io::sad::builtin_sad_density(&test.basis_name, z).unwrap(),
            BasisName::X2cSvpAll | BasisName::X2cSvpAll2c => {
                molecules::read_reference(&format!("amf_x2c/{case}_density"))
                    .unwrap()
                    .data
            }
        };
        Atom {
            z,
            basis,
            density,
            case,
        }
    }

    fn n(&self) -> usize {
        self.basis.nao_sphe() as usize
    }

    fn block(&self, c: f64) -> Vec<f64> {
        block(self.z, self.basis.shells(), &self.density, c).unwrap()
    }

    fn read(&self, what: &str) -> Vec<f64> {
        let array = molecules::read_reference(&format!("amf_x2c/{}_{what}", self.case)).unwrap();
        assert_eq!(array.shape, [self.n(), self.n()], "{}_{what}", self.case);
        array.data
    }

    /// Each function's l.
    fn momenta(&self) -> Vec<i32> {
        self.basis
            .shells()
            .iter()
            .flat_map(|s| {
                std::iter::repeat_n(s.angular_momentum(), s.function_count_sphe() as usize)
            })
            .collect()
    }
}

fn check_reference(name: &str, set: BasisName) {
    let atom = Atom::load(name, set);
    let n = atom.n();
    let c = molecules::light_speed().unwrap();
    let start = Instant::now();
    let got = atom.block(c);
    let seconds = start.elapsed().as_secs_f64();
    let want = atom.read("delta_g");
    let scale = largest(atom.read("two_component"));
    let error = largest(got.iter().zip(&want).map(|(a, b)| a - b)) / scale;
    let symmetry = largest((0..n * n).map(|ij| got[ij] - got[(ij / n) + n * (ij % n)])) / scale;
    let l = atom.momenta();
    let off = largest(
        (0..n * n)
            .filter(|ij| l[ij % n] != l[ij / n])
            .map(|ij| got[ij]),
    ) / scale;
    println!(
        "{}: n {n:3}, |ΔG| {:.3e}, |J − K/2| {scale:.3e}; vs numpy {error:.2e}, \
         symmetry {symmetry:.1e}, off-l {off:.1e} of |J − K/2| ({seconds:.2} s)",
        atom.case,
        largest(want.iter().copied()),
    );
    assert!(error <= REFERENCE_BAR, "{}: {error:e}", atom.case);
    assert!(
        symmetry <= SHAPE_BAR,
        "{}: symmetry {symmetry:e}",
        atom.case
    );
    assert!(off <= SHAPE_BAR, "{}: off-l {off:e}", atom.case);
}

#[test]
fn light_atoms_match_numpy() {
    for name in ["o", "s", "br"] {
        check_reference(name, BasisName::CcPvdz);
    }
}

#[test]
fn iodine_matches_numpy() {
    check_reference("i", BasisName::X2cSvpAll);
}

#[test]
fn nonrelativistic_limit_and_rate() {
    let c = molecules::light_speed().unwrap();
    for name in ["o", "s"] {
        let atom = Atom::load(name, BasisName::CcPvdz);
        let two = largest(atom.read("two_component"));
        let [ten, hundred, far] = [10.0, 100.0, 1e4].map(|k| largest(atom.block(k * c)));
        let rate = ten / hundred;
        let limit = far / two;
        println!(
            "{name}: |ΔG| at c × 10 {ten:.4e}, × 100 {hundred:.4e}, ratio {rate:.3}; \
             at c × 1e4 {limit:.2e} of |J − K/2|"
        );
        assert!((rate - 100.0).abs() <= 5.0, "{name}: ratio {rate}");
        assert!(limit <= LIMIT_BAR, "{name}: c × 1e4 {limit:e}");
    }
}
