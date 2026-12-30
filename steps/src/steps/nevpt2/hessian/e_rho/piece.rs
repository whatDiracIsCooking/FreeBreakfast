//! One piece of E_ρ's places (the parent's doc): the share at a set of
//! weights, the operator built at their RDMs and Fock.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::sa_terms::Rhs;
use fb_mrpt::nevpt2::hessian_share::share;

use super::{COLUMNS, ERho, Point, Reused, X};
use crate::bus::Shared;
use crate::steps::GPU0;

impl ERho<'_, '_> {
    /// The share at `at` over `point`, the operator built at its RDMs and
    /// Fock, beside `rhs` or, with none, a zero right-hand side, `k × k`.
    ///
    /// # Errors
    /// [`Self::places`]'.
    pub(super) fn piece(
        &mut self,
        (manager, shared): (&EriManager, &Shared),
        held: &mut Held<'_>,
        (point, sigma): (&Point<'_>, &mut Sigma<'_>),
        at: &[f64],
        ((x_o, x_c, x_t), (count, rows)): X<'_>,
        rhs: Option<&Rhs<'_>>,
    ) -> Result<Vec<f64>> {
        let dims = &shared.dims;
        let x = Columns {
            x_o,
            x_c,
            x_t,
            count,
            rows,
        };
        let m = dims.n_ao;
        let (h, c) = point.h_c;
        let (n_core, a) = point.space;
        let (e_core, into) = point.active;

        self.h_zero(held, point, sigma)?;
        let Reused {
            rdms: [gamma, gamma2, rdm_scratch],
            matrices: [inactive, active, generalized, g_packed],
        } = &mut self.reuse;

        // γ and Γ at the piece's weights, and the Fock matrices there.
        rdm::rdm12(
            held.gpu(GPU0),
            point.strings,
            CiLayout::Full,
            at,
            &point.roots,
            &mut **gamma,
            &mut **gamma2,
            &mut **rdm_scratch,
        )?;
        let mut matrices = Matrices {
            inactive: part_mut(&mut **inactive, 0, m * m),
            active: part_mut(&mut **active, 0, m * m),
            generalized: part_mut(&mut **generalized, 0, m * m),
            gradient: part_mut(&mut **g_packed, 0, count),
        };
        let energy = self.h_energy.take().expect("the Fock's host end is home");
        let (_, energy) = fock::build(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (n_core, a),
            (e_core, into),
            (part(&**gamma, 0, a * a), part(&**gamma2, 0, a.pow(4))),
            (&mut self.fock, energy),
            &mut matrices,
        )?;
        self.h_energy = Some(energy);

        // H̃ at the piece's RDMs and Fock, its products at its weights.
        let (hessian, host) = Hessian::new(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (n_core, a),
            into,
            (part(&**gamma, 0, a * a), part(&**gamma2, 0, a.pow(4))),
            &matrices,
            (
                &mut self.store,
                self.h_hessian.take().expect("H's host end is home"),
            ),
        )?;
        self.h_hessian = Some(host);
        let roots = part(&point.roots, 0, point.roots.len());
        let mut relaxed = RelaxedHessian::new(
            hessian.block(&mut self.blocking),
            held,
            (&mut *sigma, &mut self.response_sigma),
            point.strings,
            (point.energies, point.weights, roots),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut self.responding,
        )?
        .at_weights(at);
        zero_or(
            held,
            &mut relaxed,
            at,
            x,
            rhs,
            &mut self.columns,
            &mut self.io,
        )
    }

    /// H₀ into `sigma`, as the CP solve's, each piece: ζ's xx share sets
    /// the sigma's own between them.
    ///
    /// # Errors
    /// A read's or the sigma's failure.
    fn h_zero(&mut self, held: &mut Held<'_>, point: &Point<'_>, sigma: &mut Sigma<'_>) -> Status {
        let a = point.space.1;
        let (e_core, into) = point.active;
        // (tu|vw) column-major is its row-major order, by its 8-fold
        // symmetry, and h_eff is symmetric.
        let on = held.gpu(GPU0).stream();
        let [h_h_eff, h_eri] = self.h_integrals.take().expect("H₀'s host ends are home");
        let reads = on
            .download(h_h_eff, &into.h_eff)?
            .join(on.download(h_eri, &into.eri)?)?;
        let (h_h_eff, h_eri) = turn_read!(reads)?;
        let staging = self.h_staging.take().expect("the sigma's staging is home");
        let staging = turn_read!(sigma.set_integrals(
            on,
            e_core,
            &h_h_eff[..a * a],
            &h_eri[..a.pow(4)],
            staging
        )?)?;
        self.h_staging = Some(staging);
        self.h_integrals = Some([h_h_eff, h_eri]);
        Ok(())
    }
}

/// x as [`X`] holds it, its parts named: the CP columns' orbital and CI
/// parts, every pair's θ, and `count` pairs and `rows` CI rows a column.
struct Columns<'a> {
    x_o: &'a [f64],
    x_c: &'a [f64],
    x_t: &'a [f64],
    count: usize,
    rows: usize,
}

/// The `k × k` share at `at` over `x`, beside `rhs` or, with none, a zero
/// right-hand side.
fn zero_or(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    at: &[f64],
    x: Columns<'_>,
    rhs: Option<&Rhs<'_>>,
    columns: &mut [DeviceScratch<'_, f64>; 2],
    io: &mut Option<PinnedScratch<'_, f64>>,
) -> Result<Vec<f64>> {
    let Columns {
        x_o,
        x_c,
        x_t,
        count,
        rows,
    } = x;
    let (k, r) = (x_o.len() / count.max(1), at.len());
    #[expect(
        clippy::disallowed_macros,
        reason = "a zero right-hand side and one piece's k × k share on the host"
    )]
    let (zero_o, zero_c, zero_t, mut piece) = (
        vec![0.0; k * count],
        vec![0.0; k * rows],
        vec![0.0; k * r.saturating_sub(1)],
        vec![0.0; k * k],
    );
    let zero = Rhs {
        orbital: &zero_o,
        ci: &zero_c,
        theta: &zero_t,
        weights: at,
    };
    let [v, y] = columns;
    share(
        held,
        relaxed,
        at,
        (x_o, x_c, x_t),
        (count, rows),
        rhs.unwrap_or(&zero),
        COLUMNS,
        (v, y),
        io,
        &mut piece,
    )?;
    Ok(piece)
}
