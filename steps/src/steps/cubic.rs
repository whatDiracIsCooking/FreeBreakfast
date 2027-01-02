//! The `cubic` step, the property's target (`docs/derivatives.md`, "The
//! property steps", "The cubic"), and the SCF's impl, `Cubic<Scf>`, the last
//! of `[scf]` with `[cubic]` (`docs/cubic.md`,
//! "Steps", "What a run writes"): on gpu0 under its lock, the sum of the
//! four groups E3, E2, E1 and E0 that `one_electron_cubic`, `df_cubic` and
//! `cubic_response` left on the host, the full Cartesian tensor
//! `E^xyz = ∂³E / ∂x ∂y ∂z`, `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k` in the atoms' order,
//! with its checks and its symmetrized form, as `hessian` reports and
//! symmetrizes its own; then the cubic force constants in the Hessian's
//! normal modes, over the internal modes of the `hessian` step's harmonic
//! analysis, run again here on its total (the same eigensolve, so the
//! same modes in the same order). The body is [`fb_scf::cubic`]'s:
//! [`sum_groups`], then [`normal_modes`]; its module doc has the
//! equations.
//!
//! **Its files** (`docs/step_files.md`, "Files"), its list in
//! [`record`], written by the generic write when it writes (on by
//! default), each under a temporary name then renamed: `cubic.npy`, the symmetrized tensor, exactly symmetric, so its
//! Fortran order is its C order; and `cubic.json`, whose `asymmetry` and
//! `sum_rule` a load reads and whose `max_abs`, `normal_modes` and `terms`
//! are a report's. Under `[cubic] terms` each group is written apart as
//! `cubic_<group>.npy`, as summed, before symmetrizing. A loaded step reads
//! the tensor and its two checks in place of the sum, and transforms it
//! again; a load beside `[cubic] terms` is refused at setup.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_scf::cubic::{normal_modes, normal_modes_tenants, sum_groups};
use serde::Deserialize;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::cubic_response::CubicResponseStep;
use crate::steps::densities::{Method, Scf};
use crate::steps::df_cubic::DfCubic;
use crate::steps::hessian::sum::Hessian;
use crate::steps::one_electron_cubic::OneElectronCubicStep;
use crate::steps::{Entry, GPU0, StepKind, read_record};

mod record;

/// The `cubic` step of method `M` (`[cubic]`) has two impls, `Cubic<Scf>` and
/// the CASSCF's (`casscf::cubic::sum`).
///
/// It is generic so that `[cubic]` under another method is refused as every
/// property it does not implement is (`docs/derivatives.md`, "The refusal").
/// No other method's cubic is a step:
///
/// ```compile_fail,E0277
/// use fb_steps::{Config, Cubic, Mp2};
///
/// fn terms(config: &Config) -> bool {
///     config.options::<Cubic<Mp2>>().terms
/// }
/// ```
#[derive(Clone, Copy)]
pub struct Cubic<M>(pub PhantomData<M>);

/// The four groups by name, in the order [`CubicOutput`] holds them under
/// `[cubic] terms`: `cubic.json`'s `terms` keys and the `cubic_<group>.npy`
/// files' names; beside `[nevpt2]` its own (`nevpt2::cubic::sum`'s).
pub(crate) const GROUPS: [&str; 4] = ["e3", "e2", "e1", "e0"];

/// `cubic.json`'s name.
const RECORD: &str = "cubic.json";
/// The tensor's file, `(3 n_atom)³`.
const FILE: &str = "cubic.npy";

/// The tensor on the host and what the step found of it: under `[cubic]
/// terms` its groups, its checks, and its normal-mode constants.
pub struct CubicOutput {
    pub(crate) total: HeapBuf<f64>,
    pub(crate) groups: Option<HeapBuf<f64>>,
    /// The groups' names, [`GROUPS`] but beside `[nevpt2]`.
    pub(crate) names: &'static [&'static str],
    frequencies: HeapBuf<f64>,
    modes: HeapBuf<f64>,
    phi: HeapBuf<f64>,
    n_modes: usize,
    pub(crate) asymmetry: f64,
    pub(crate) sum_rule: f64,
    /// The Frobenius norms of `df_cubic`'s Coulomb and exchange parts of
    /// E3, E2 and E1, the groups' parts that split, the SCF's; zero when
    /// loaded, `None` under a method whose groups do not split.
    pub(crate) parts: Option<[[f64; 2]; 3]>,
    /// Beside `[casscf]`, the root (`[cubic] root`), `cubic.json`'s `root`.
    pub(crate) root: Option<usize>,
    /// [`Self::residuals`].
    pub(crate) residuals: Option<[f64; 2]>,
    /// At a state average's root, z^x's products, `cubic.json`'s
    /// `response_products`, and beside an eliminated pair the block's φ
    /// and χ, its `phi` and `chi`; `None` loaded.
    pub(crate) averaged: Option<(usize, Option<(f64, f64)>)>,
    /// At dynamic weights β and the converged weights, `cubic.json`'s
    /// `beta` and `weights`.
    pub(crate) dynamic: Option<(f64, HeapBuf<f64>)>,
    /// Beside `[nevpt2]`, `cubic.json`'s NEVPT2 keys; `None` loaded.
    pub(crate) nevpt2: Option<serde_json::Map<String, serde_json::Value>>,
}

impl CubicOutput {
    /// `E^xyz`, `(3 n_atom)³` hartree/bohr³ at `(x 3 n_atom + y) 3 n_atom
    /// + z`: the four groups' sum symmetrized, exactly symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// The largest `|E^xyz − E^σ(xyz)|` of the groups' sum over the
    /// permutations σ, which symmetrizing discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A E^(3 A + k) y z|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// Beside `[casscf]`, the largest unreduced residual of the solves the
    /// cubic is first order in, and the estimate S of what they and the
    /// converged point leave in [`Self::total`], hartree/bohr³
    /// (`docs/casscf_cubic.md`, "The residuals"; beside `[nevpt2]`
    /// `docs/nevpt2_cubic.md`'s): `cubic.json`'s `response_residual` and
    /// `residual_estimate`. `None` beside `[scf]` alone and loaded.
    #[must_use]
    pub fn residuals(&self) -> Option<[f64; 2]> {
        self.residuals
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: the `hessian` step's.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.n_modes]
    }

    /// The cubic force constants in the normal modes, `Φ_ijk = Σ L_xi
    /// L_yj L_zk E^xyz`, `n_modes³` hartree/(bohr³ Da^(3/2)) at `(i n_modes
    /// + j) n_modes + k`, the modes in [`Self::frequencies`]' order.
    #[must_use]
    pub fn normal_mode_constants(&self) -> &[f64] {
        &self.phi[..self.n_modes.pow(3)]
    }
}

/// The fields of `cubic.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    asymmetry: f64,
    sum_rule: f64,
}

impl Step<MainBus> for Cubic<Scf> {
    const NAME: &'static str = "cubic";
    type Output = CubicOutput;
    type Reads = (
        Hessian<Scf>,
        OneElectronCubicStep,
        DfCubic<Scf>,
        CubicResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CubicOutput> {
        &bus.cubic
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`) and the transform's, five `(3 n_atom)³` device arrays
    /// at the most, and gpu0's lock; the tensor, its modes' constants, the
    /// modes and the frequencies and, under `[cubic] terms`, the four
    /// groups on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[cubic] terms` and for a
    /// `cubic.json` that is not the record; `Unsupported` for a tensor
    /// past a 32-bit index; syevd's size query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CubicOutput> {
        budgeted(shared, budget, (Some([[0.0; 2]; 3]), None), &GROUPS)
    }

    /// The groups' sum, its checks and its symmetrized form on the host;
    /// then the harmonic analysis of the Hessian and the transform on
    /// gpu0.
    ///
    /// # Errors
    /// The analysis's failures, its eigensolve's `Numerical`; an
    /// enqueue's or the read's; the wrapper names the step.
    fn compute(
        out: &mut CubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        {
            let _sum = scope!("sum and symmetrize");
            sum(out, view);
        }
        let _modes = scope!(info, "normal modes");
        let hessian = view.read(Hessian::<Scf>(PhantomData));
        modes(out, view.shared(), hessian.total(), held, scratch)
    }

    /// The tensor and its two checks read by the generic load in place of
    /// the sum, then transformed into the normal modes again: the rebuilt
    /// part.
    ///
    /// # Errors
    /// The generic load's; [`Self::compute`]'s of the transform.
    fn load(
        out: &mut CubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        let _modes = scope!(info, "normal modes");
        let hessian = view.read(Hessian::<Scf>(PhantomData));
        modes(out, view.shared(), hessian.total(), held, scratch)
    }

    fn write(
        out: &CubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Any method's `cubic` step's `mem_budget` (`Cubic<Scf>`'s doc): its
/// scratch, its lock and its `Output`, with `parts` the split groups'
/// norms where they split, `root` the CASSCF's and `names` the groups'.
///
/// # Errors
/// As `Cubic<Scf>`'s `mem_budget`.
pub(crate) fn budgeted(
    shared: &Shared,
    budget: &Budget<'_>,
    (parts, root): (Option<[[f64; 2]; 3]>, Option<usize>),
    names: &'static [&'static str],
) -> Result<CubicOutput> {
    let options = shared.options::<Cubic<Scf>>();
    if options.load {
        if options.terms {
            return Err(Error::config(
                "[cubic] load = true: [cubic] terms = true writes groups no file a load \
                 reads holds; a load reads the total alone",
            ));
        }
        read_record::<Cubic<Scf>, Record>(shared, RECORD)?;
    }
    let x = 3 * shared.dims.n_atom;
    let elements = x.checked_pow(3).filter(|&e| i32::try_from(e).is_ok());
    let Some(x3) = elements else {
        return Err(Error::unsupported(format!(
            "the {} step: the tensor of {x} coordinates is past a 32-bit index",
            Cubic::<Scf>::NAME
        )));
    };
    let lwork = shared.syevd_lwork(budget, x)?;
    let (device, pinned, ..) = normal_modes_tenants(shared.dims.n_atom, lwork);
    budget.scratch(GPU0, Kind::Device, device.bytes());
    budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
    budget.locks([LockId::Gpu(GPU0)]);
    Ok(CubicOutput {
        total: budget.heap(x3),
        groups: options.terms.then(|| budget.heap(names.len() * x3)),
        names,
        frequencies: budget.heap(x),
        modes: budget.heap(x * x),
        phi: budget.heap(x3),
        n_modes: 0,
        asymmetry: 0.0,
        sum_rule: 0.0,
        parts,
        root,
        residuals: None,
        averaged: None,
        dynamic: None,
        nevpt2: None,
    })
}

/// The four groups' sum into `out` by [`sum_groups`], each group under
/// `[cubic] terms`, its asymmetry, its symmetrized form and its sum rule.
fn sum(out: &mut CubicOutput, view: &View<'_, MainBus, Cubic<Scf>>) {
    let one = view.read(OneElectronCubicStep);
    let response = view.read(CubicResponseStep);
    let fit = view.read(DfCubic::<Scf>(PhantomData));
    let x = 3 * view.shared().dims.n_atom;
    let parts;
    (parts, out.asymmetry, out.sum_rule) = sum_groups(
        x,
        (one.third(), one.second()),
        [fit.e3(), fit.e2(), fit.e1()],
        (response.e1(), response.e0()),
        (&mut out.total, out.groups.as_deref_mut()),
    );
    out.parts = Some(parts);
}

/// The harmonic analysis of the `hessian` step's total `hessian` on gpu0
/// and `Φ` of `out`'s tensor by [`normal_modes`], into `out`: any method's
/// `cubic` step's after its sum or its load.
///
/// # Errors
/// [`normal_modes`]'.
pub(crate) fn modes(
    out: &mut CubicOutput,
    shared: &Shared,
    hessian: &[f64],
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let molecule = &shared.molecule;
    out.n_modes = normal_modes(
        held.gpu(GPU0),
        scratch,
        (&molecule.masses(), &molecule.positions()),
        (hessian, &out.total),
        shared.dims.n_atom,
        (&mut out.frequencies, &mut out.modes, &mut out.phi),
    )?;
    Ok(())
}

/// Any method's `cubic` step's files under `config` (the module doc's "Its
/// files").
pub(crate) fn cubic_files(config: &Config, dims: &Dims) -> Vec<File<CubicOutput>> {
    let x = 3 * dims.n_atom;
    let total: HostArray<CubicOutput> = (|o| &o.total, |o| &mut o.total);
    let mut files = Vec::from([File::host(FILE, Vec::from([x, x, x]), false, total)]);
    // The groups are written alone: a load beside `[cubic] terms` is
    // refused in `mem_budget`, its message naming the two keys.
    let options = config.options::<Cubic<Scf>>();
    if options.terms && !options.load {
        files.extend(record::group_files(config, x));
    }
    files.push(File::record(RECORD, record::build, record::set));
    files
}

/// Any method's `cubic` step's line: the tensor's largest element and
/// checks, and the normal-mode constants'; the root's beside `[casscf]`.
pub(crate) fn cubic_lines(out: &CubicOutput) -> Vec<String> {
    let largest = max_abs(&out.total);
    let phi = out.normal_mode_constants();
    let largest_phi = max_abs(phi);
    let root = out.root.map(|r| format!("root {r}: ")).unwrap_or_default();
    Vec::from([format!(
        "cubic: {root}max |E| = {largest:.6e} hartree/bohr³, asymmetry {:.2e}, sum rule \
         {:.2e}; {} modes, max |Φ| = {largest_phi:.6e} hartree/(bohr³ Da^(3/2))",
        out.asymmetry, out.sum_rule, out.n_modes
    )])
}

/// `cubic.json` and `cubic.npy` (the module doc's "Its files").
impl Entry for Cubic<Scf> {
    type Options = super::cubes::CubicTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Scf::ENERGY);

    fn files(config: &Config, dims: &Dims) -> Vec<File<CubicOutput>> {
        cubic_files(config, dims)
    }

    fn lines(out: &CubicOutput, _: &Shared) -> Vec<String> {
        cubic_lines(out)
    }
}

#[cfg(test)]
mod tests {
    /// `[scf]` with `[cubic]`'s plan, dry (`docs/cubic.md`, "Config",
    /// "Steps"): the Hessian's steps then `one_electron_cubic`, `df_cubic`,
    /// `cubic_response` and `cubic`, whose three readers of
    /// `hessian_response` request its first-order stacks and a CPHF
    /// tolerance of 1e-10, folded into one request the response budgets at,
    /// a spelled tolerance kept as given; an open shell and `[df_hessian]
    /// cross_pair_threshold` refused, `Unsupported`, and `[hessian]
    /// first_order_fock` refused as it is read, `InvalidConfig`, each naming
    /// its key.
    #[test]
    fn the_cubic_calculation_requests_the_first_order_stacks_and_plans_its_steps() {
        use fb_core::error_handling::ErrorKind;
        use fb_core_gpu::budget::Backing;

        use crate::{Config, HessianResponseStep, ResponseRequest};

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let text = |extra: &str| {
            format!(
                "{extra}[molecule]\nxyz = \"h2o.xyz\"\n\
                 [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                 [scf]\n[cubic]\n"
            )
        };
        let config = |t: &str| {
            let mut config = Config::parse(t, &dir).unwrap();
            config.output = None;
            config
        };
        let run = crate::run(config(&text("")), Backing::Dry).unwrap();
        let steps: Vec<&str> = run.plan.edges().into_iter().map(|(n, _)| n).collect();
        for step in [
            "hessian",
            "one_electron_cubic",
            "df_cubic",
            "cubic_response",
            "cubic",
        ] {
            assert!(steps.contains(&step), "{step} in {steps:?}");
        }
        let request = run.plan.request(HessianResponseStep);
        let first = ResponseRequest {
            stacks: false,
            first_order: true,
            tolerance: Some(1e-10),
        };
        assert_eq!(request, first);
        let shared = fb_core_gpu::flow::Bus::shared(&**run.plan.bus());
        let set = shared.options::<HessianResponseStep>().tolerance;
        assert_eq!(request.tolerance(set), 1e-10, "unset: the tightest ceiling");
        let kept = config(&format!("{}[scf.response]\ntolerance = 1e-8\n", text("")));
        let set = kept.options::<HessianResponseStep>().tolerance;
        assert_eq!(request.tolerance(set), 1e-8, "set: as given");

        let refused = |t: String, kind: ErrorKind, key: &str| {
            let error = crate::run(config(&t), Backing::Dry).err().expect("refused");
            assert_eq!(error.kind, kind, "{}", error.message);
            assert!(error.message.contains(key), "{}", error.message);
        };
        let open = text("").replace(
            "xyz = \"h2o.xyz\"\n",
            "xyz = \"h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n",
        );
        refused(open, ErrorKind::Unsupported, "multiplicity = 2");
        let threshold = format!("{}[df_hessian]\ncross_pair_threshold = 1e-6\n", text(""));
        refused(threshold, ErrorKind::Unsupported, "cross_pair_threshold");
        // Refused as it is read, at its line, saying the cubic requests it.
        let key = format!("{}[hessian]\nfirst_order_fock = true\n", text(""));
        let Err(error) = Config::parse(&key, &dir) else {
            panic!("[hessian] first_order_fock is refused");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        for part in [
            "unknown field `first_order_fock`",
            "the cubic's steps request",
        ] {
            assert!(error.message.contains(part), "{}", error.message);
        }
    }
}
