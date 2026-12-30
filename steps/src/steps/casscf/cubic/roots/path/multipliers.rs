//! The multipliers `casscf_cubic_roots`' scalars are at, off the bus:
//! the CASSCF's z and z^x, or beside a QD `[nevpt2]` its Lagrangian's.

use fb_core_gpu::budget::DeviceBuf;

use crate::{
    CasscfCubicResponseOutput, CasscfHessianResponseOutput, CasscfResponseOutput,
    Nevpt2ResponseOutput,
};

/// The multipliers the roots' scalars are at: beside `[casscf]` alone
/// `casscf_response`'s z and `casscf_cubic_response`'s z^x, D_x a_s and
/// g_s·λ^x; beside a QD `[nevpt2]` its Lagrangian's z at z^x = 0,
/// `casscf_hessian_response`'s z·D_x g_r (`d_a`) and g_s·λ^x, and
/// `nevpt2_response`'s a_r. Every scalar is along κ_nr in the global
/// frame (`docs/nevpt2_cubic.md`, "Dynamic weights").
pub(in super::super) struct Multipliers<'a> {
    /// z_o and z_c on gpu0, Θ every pair r < s, the mix and the roots'
    /// slabs, as [`CpZ`] takes them.
    pub(in super::super) z: (&'a DeviceBuf<f64>, &'a DeviceBuf<f64>),
    pub(in super::super) theta: &'a [f64],
    pub(in super::super) mix: &'a [f64],
    pub(in super::super) roots: [&'a [f64]; 4],
    /// z^x's parts, `casscf_cubic_response`'s; none at z^x = 0.
    pub(in super::super) zx: Option<[&'a [f64]; 3]>,
    /// Each root's D_x a_s past z^x's term and g_s·λ^x, each at `s + R x`.
    pub(in super::super) moved: &'a [f64],
    pub(in super::super) g_lambda: &'a [f64],
    /// Each root's a_s where the Lagrangian holds it; none to form it as
    /// Σ_r v_r z_r·g_s.
    pub(in super::super) a: Option<&'a [f64]>,
}

impl<'a> Multipliers<'a> {
    /// `casscf_response`'s and `casscf_cubic_response`'s.
    pub(in super::super) fn casscf(
        z: &'a CasscfResponseOutput,
        cubic: &'a CasscfCubicResponseOutput,
    ) -> Self {
        Multipliers {
            z: z.z(),
            theta: z.theta(),
            mix: z.mix(),
            roots: z.roots(),
            zx: Some(cubic.zx()),
            moved: cubic.moved(),
            g_lambda: cubic.g_lambda(),
            a: None,
        }
    }

    /// `nevpt2_response`'s QD state's and `casscf_hessian_response`'s
    /// beside it, whose stacks hold the field's columns past the
    /// Cartesians' `n3`.
    pub(in super::super) fn nevpt2(
        l: &'a Nevpt2ResponseOutput,
        cp: &'a CasscfHessianResponseOutput,
        n3: usize,
    ) -> Self {
        let first = l.weight_terms()[1].len() * n3;
        Multipliers {
            z: l.multipliers(),
            theta: l.theta(0),
            mix: l.mix(0),
            roots: l.roots(),
            zx: None,
            moved: &cp.d_a()[..first],
            g_lambda: &cp.g_lambda()[..first],
            a: Some(l.weight_terms()[1]),
        }
    }
}
