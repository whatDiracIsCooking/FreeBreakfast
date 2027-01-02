//! `DfCubic<M>`, the cubic's integral-side step of method `M`
//! (`docs/derivatives.md`, "The property steps"), and its SCF impl,
//! `DfCubic<Scf>`, the fit's part of the closed-shell DF-RHF cubic force constants
//! (`docs/cubic.md`, "The four groups", "The passes" items 1 to 3 and the
//! host metric items, "Steps"): E3's three-centre and metric terms, E2's,
//! and E1's fit terms, each `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k`, in the atoms' order,
//! Coulomb's and exchange's apart. On every GPU under the manager's lock.
//!
//! The body is `fb-integrals`' [`EriManager::rhf_cubic_fit`] (its module
//! doc has the groups, the passes and what they hold); this step is its
//! wrapper: the run's width, the budget, its first line and the files.
//!
//! **The run's width** is planned by `fb-scf`'s [`fit_width`], whose
//! module doc has what it holds, within the Hessian's limit, `[eri]
//! mem_per_gpu` or its default, which unset holds a run of one coordinate
//! ([`DfCubic::mem_per_gpu`]; "The runs' widths come from `[eri]
//! mem_per_gpu`"). The run logs one line of it before its first group, the width and the bytes it
//! was sized within, at `info`, or at `warn` for a run of one coordinate
//! short of every one, as `hessian_response` logs its batch; then a line,
//! flushed, as E3 and each run's E2 and E1 fit terms end: the stamps time them.
//! At `debug` a line, flushed, as each part of a pair ends: b's fits formed
//! again, the exchange row-dots, the Coulomb stores up, and each walk and
//! its host metric parts, Coulomb's then exchange's, each way round.
//!
//! **Its files** ([`cube_files`]), each a part `(3 n_atom)³` in C order
//! as held, written by the generic write under `[df_cubic] write` and
//! read into the parts by the generic load.
//!
//! The CASSCF's, `DfCubic<Casscf>`, is an impl of its own beside it, its
//! one group k = 3 in this `Output` ([`DfCubicOutput::k3`]).

use std::marker::PhantomData;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::{Columns, CubicFitSpans, EriManager};
use fb_scf::cubic::{fit_bytes, fit_width};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::cubes::cube_files;
use crate::steps::densities::{Method, Scf};
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::DfGradient;
use crate::steps::hessian::eri_limit;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu, log_widths};

/// The `df_cubic` step of method `M` (`[df_cubic]`): `DfCubic<Scf>`, this
/// module's, and `DfCubic<Casscf>`, the CASSCF's
/// (`docs/casscf_cubic.md`, "Steps"). No other method's is a step:
///
/// ```compile_fail,E0277
/// use fb_steps::{Config, DfCubic, Mp2};
///
/// fn write(config: &Config) -> Option<bool> {
///     config.options::<DfCubic<Mp2>>().write
/// }
/// ```
#[derive(Clone, Copy)]
pub struct DfCubic<M>(pub PhantomData<M>);

/// Holds the fit parts of the SCF's three groups on the host, or the CASSCF's
/// group k = 3, and the run's width.
///
/// The SCF's are each `[coulomb, exchange]`, and every group is `(3 n_atom)³`
/// at `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³, symmetric under every
/// permutation of its indices. A method's fields are empty under the other.
pub struct DfCubicOutput {
    pub(crate) e3: [HeapBuf<f64>; 2],
    pub(crate) e2: [HeapBuf<f64>; 2],
    pub(crate) e1: [HeapBuf<f64>; 2],
    pub(crate) k3: HeapBuf<f64>,
    pub(crate) width: usize,
}

impl DfCubicOutput {
    /// E3's fit part, `Σ Γ d³(mn|P) + Σ W d³(P|Q)`, Coulomb's (Γᴶ, Wᴶ)
    /// then exchange's (Γᴷ, Wᴷ).
    #[must_use]
    pub fn e3(&self) -> [&[f64]; 2] {
        self.e3.each_ref().map(|s| &s[..])
    }

    /// E2's fit part, `Σ_(xy|z) [Σ_P ⟨Γ^z_P, T_P^xy⟩ + ⟨W^z_PQ, M^xy⟩]`,
    /// Coulomb's then exchange's.
    #[must_use]
    pub fn e2(&self) -> [&[f64]; 2] {
        self.e2.each_ref().map(|s| &s[..])
    }

    /// E1's fit terms, `Σ_(xy|z)` of the cross terms' derivative
    /// (`docs/cubic.md`, "The passes", item 3), Coulomb's then exchange's;
    /// E1's derivative J/K and one-electron terms are `cubic_response`'s.
    #[must_use]
    pub fn e1(&self) -> [&[f64]; 2] {
        self.e1.each_ref().map(|s| &s[..])
    }

    /// The CASSCF's group k = 3 (`docs/casscf_cubic.md`, "Steps"): eq.
    /// exyz at the root's density less the moved term
    /// ([`fb_mcscf::df_cubic::k3`]).
    #[must_use]
    pub fn k3(&self) -> &[f64] {
        &self.k3
    }

    /// The coordinates a run of the SCF's first-order call took; the atoms
    /// a run of the CASSCF's walk took.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }
}

/// The run's width, [`fit_width`] within the Hessian's limit
/// ([`eri_limit`]): 0 without an aux basis or when one coordinate's
/// bytes are not within it, which `mem_budget` refuses.
fn width(shared: &Shared, n_gpus: usize) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 0;
    };
    let dims = &shared.dims;
    let at = (dims.n_atom, dims.n_beta);
    fit_width(&dims.eri, aux, at, n_gpus, eri_limit(shared))
}

impl DfCubic<Scf> {
    /// The `[eri] mem_per_gpu` its runs of `width` coordinates take on
    /// `n_gpus` GPUs, bytes: [`fit_bytes`]. The step's width is the
    /// widest whose bytes the key holds, and unset the key's default holds
    /// a width of one.
    ///
    /// ```
    /// use fb_steps::{DfCubic, Scf};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = fb_steps::Dims::count(&molecule, &basis, Some(&aux), 5, 5);
    /// let one = DfCubic::<Scf>::mem_per_gpu(&dims, &aux, 1, 1);
    /// assert!(one < DfCubic::<Scf>::mem_per_gpu(&dims, &aux, 1, 2));
    /// ```
    #[must_use]
    pub fn mem_per_gpu(d: &Dims, aux: &BasisSet, n_gpus: usize, width: usize) -> u64 {
        fit_bytes(&d.eri, aux, (d.n_atom, d.n_beta), n_gpus, width)
    }
}

impl Step<MainBus> for DfCubic<Scf> {
    const NAME: &'static str = "df_cubic";
    type Output = DfCubicOutput;
    type Reads = (
        EriStep,
        ScfStep,
        DfGradient<Scf>,
        HessianShellStep,
        HessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<DfCubicOutput> {
        &bus.df_cubic
    }

    /// Its calls' least of the ERI buffer: the cubic pass's at one Coulomb
    /// pair, the first-order call's and E1's three-centre walk's.
    /// And of `hessian_response`, S^x and `F^[x]` kept and the CPHF's
    /// tolerance tightened ([`ResponseRequest`](crate::ResponseRequest)).
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(aux), Ok(())) = (&shared.aux, EriManager::cubic_reach(&d.eri)) else {
            return;
        };
        let o = d.n_beta;
        let (device, pinned) = [
            EriManager::three_center_least(&d.eri, aux, Columns::new(o, o), 1, gpus),
            EriManager::cubic_first_order_least(&d.eri, aux, o, gpus),
            EriManager::three_center_walk_least(&d.eri, aux, o),
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, crate::steps::cubes::REQUEST);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The six terms on the heap, `(3 n_atom)³` doubles each; on every GPU
    /// the Hessian's, the derivative transform's and the cubic pass's
    /// resident scratch, and on gpu0 the run's buffers and their pinned
    /// host ends (the module doc's "The run's width"); the manager's lock
    /// and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` for an open shell, for a basis past the cubic
    /// kernels' reach ([`EriManager::cubic_reach`]), and, naming `[eri]
    /// mem_per_gpu`, when it holds no batch of the cubic pass or of the
    /// first-order call ([`EriManager::cubic_first_order_fits`]), or no
    /// run of one coordinate beside it. `InvalidConfig` without `[eri]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfCubicOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a closed shell, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = shared.options::<EriStep>();
        EriManager::cubic_reach(&dims.eri)?;
        EriManager::derivatives_reach(&dims.eri)?;
        let (o, gpus) = (dims.n_beta, budget.gpus());
        let store = Columns::new(o, o);
        EriManager::three_center_fits(&dims.eri, aux, store, 1, gpus, eri.mem_per_gpu)?;
        EriManager::cubic_first_order_fits(&dims.eri, aux, o, gpus, eri.mem_per_gpu)?;
        let w = width(shared, gpus);
        if w == 0 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: it holds no {} run of one coordinate beside the \
                 first-order call's least, or an extent passes a 32-bit index; raise it",
                eri_limit(shared),
                Self::NAME
            )));
        }
        for gpu in 0..gpus {
            let (device, pinned) = CubicFitSpans::new(&dims.eri, (dims.n_atom, o), w, gpu).bytes();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * dims.n_atom;
        let terms = x * x * x;
        Ok(DfCubicOutput {
            e3: std::array::from_fn(|_| budget.heap(terms)),
            e2: std::array::from_fn(|_| budget.heap(terms)),
            e1: std::array::from_fn(|_| budget.heap(terms)),
            k3: budget.heap(0),
            width: w,
        })
    }

    /// The run's line, then [`EriManager::rhf_cubic_fit`] at the SCF's
    /// orbitals, the gradient pass's pairs and weights, `hessian_shell`'s
    /// M¹ and `hessian_response`'s first-order quantities, into the six
    /// terms: E3, then the runs of coordinates and their pairs, then E2 and
    /// E1 summed over the splits.
    ///
    /// # Errors
    /// The manager's calls', a copy's or a gemm's failure.
    fn compute(
        out: &mut DfCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (n, x) = (dims.n_ao, 3 * dims.n_atom);
        let w = out.width;
        let key = match shared.options::<EriStep>().mem_per_gpu {
            Some(_) => "[eri] mem_per_gpu",
            None => "[eri] mem_per_gpu unset: the Hessian's limit, raised to a run of one",
        };
        let wider = ["; a larger [eri] mem_per_gpu widens them", ""][usize::from(w == x)];
        log_widths::<Self>(
            format_args!(
                "runs of {w} of the {x} coordinates, the widest within {} B ({key}){wider}",
                eri_limit(shared)
            ),
            w == 1 && w < x,
        );
        let scf = view.read(ScfStep);
        let pass = view.read(DfGradient::<Scf>(PhantomData));
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let response = view.read(HessianResponseStep);
        let [s_first, _] = response.first_order();
        let [e3_j, e3_k] = &mut out.e3;
        let [e2_j, e2_k] = &mut out.e2;
        let [e1_j, e1_k] = &mut out.e1;
        manager.rhf_cubic_fit(
            &dims.eri,
            (&shared.basis, aux, shared.host_pool()),
            held,
            (
                scratch,
                CubicFitSpans::new(&dims.eri, (dims.n_atom, dims.n_beta), w, GPU0),
            ),
            view.read(HessianShellStep).metric_first(),
            (pass.pairs(), pass.w(), pass.exchange().map(|(_, w)| w)),
            (
                (
                    part(scf.c_device(), 0, n * n),
                    part(scf.d_device(), 0, n * n),
                ),
                (dims.n_atom, dims.n_beta),
            ),
            (s_first, response.u()),
            [
                [&mut e3_j[..], &mut e3_k[..]],
                [&mut e2_j[..], &mut e2_k[..]],
                [&mut e1_j[..], &mut e1_k[..]],
            ],
        )
    }

    fn load(
        out: &mut DfCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &DfCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Its six parts' files (the module doc's "Its files").
impl Entry for DfCubic<Scf> {
    type Options = crate::StepTable;
    const METHOD: Option<&'static str> = Some(Scf::ENERGY);
    fn files(_: &Config, dims: &Dims) -> Vec<File<DfCubicOutput>> {
        let parts: [(&str, HostArray<DfCubicOutput>); 6] = [
            ("df_cubic_e3_coulomb.npy", (|o| &o.e3[0], |o| &mut o.e3[0])),
            ("df_cubic_e3_exchange.npy", (|o| &o.e3[1], |o| &mut o.e3[1])),
            ("df_cubic_e2_coulomb.npy", (|o| &o.e2[0], |o| &mut o.e2[0])),
            ("df_cubic_e2_exchange.npy", (|o| &o.e2[1], |o| &mut o.e2[1])),
            ("df_cubic_e1_coulomb.npy", (|o| &o.e1[0], |o| &mut o.e1[0])),
            ("df_cubic_e1_exchange.npy", (|o| &o.e1[1], |o| &mut o.e1[1])),
        ];
        cube_files(dims, parts)
    }
}
