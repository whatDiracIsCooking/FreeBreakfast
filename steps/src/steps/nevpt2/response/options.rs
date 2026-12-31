//! `[nevpt2_response]`, the `nevpt2_response` step's table
//! ([`Nevpt2ResponseTable`]) and its refusals, in a module of its own
//! beside the step.

use fb_core::error_handling::{Error, Result};

use super::Nevpt2ResponseStep;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Nevpt2, Scf};
use crate::steps::gradient::sum::Gradient;
use crate::steps::nac::Nac;
use crate::steps::nevpt2::Nevpt2Step;

/// The `[nevpt2_response]` table holds the step's `load`, `write`,
/// `write_lambda`, `symmetry_gate` and `start`, its other options being
/// `[nevpt2]`'s and `[casscf]`'s.
///
/// Where the config asks for `[gradient]` beside `[nevpt2]`, setup refuses,
/// each `InvalidConfig` naming its key (`docs/nevpt2_gradient.md`, "Config"):
/// a `[casci]` reference; without `quasi_degenerate`, a `[casscf]` of two or
/// more roots (the state-specific gradient of a state average's root: its
/// reference is the QD gradient) and `[gradient] root` other than 0. With
/// `quasi_degenerate`, at fixed or dynamic weights, `[gradient] root` is the
/// QD state K, H_eff's eigenvalues ascending; fewer than two roots are
/// `[nevpt2]`'s refusal and a K past them `[gradient]`'s. `frozen_core` is
/// taken. Where it asks for `[nac]` beside `[nevpt2] quasi_degenerate`, at
/// fixed or dynamic weights: a `frozen_core` other than none, naming the key,
/// since the coupling is all-electron. `load` is refused beside a
/// `[casscf]` that does not load, as `[casscf_response]`'s is.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Nevpt2ResponseTable {
    /// Whether the step reads its files from the run's input instead of
    /// doing its work. Default false.
    pub load: bool,
    /// Whether the step writes its files at its end; absent, the step's
    /// default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Whether the write takes Λ's two files, `nevpt2_adjoint_lambda.npy`
    /// and `nevpt2_hpq_adjoint_lambda.npy`, the stores the write's own
    /// exception leaves out (`docs/step_files.md`, "The idea"). Default true; false writes every other
    /// file, which a later `start = "input"` reads all of, and a later
    /// load from it is refused at setup naming this key. Setup refuses
    /// it false beside `load`, whose write is the loaded files'.
    pub write_lambda: bool,
    /// Whether each Lagrangian's symmetry gate runs
    /// (`docs/nevpt2_gradient.md`, "The symmetry gate"). Default true;
    /// false skips it, plans none of its scratch, reports its six blocks
    /// as zeros and warns once a run.
    pub symmetry_gate: bool,
    /// Where each QD column's Z-vector starts ([`Nevpt2ResponseStart`]).
    /// Default `"zero"`.
    pub start: Nevpt2ResponseStart,
}

/// `[nevpt2_response] start`: where each QD column's Z-vector starts,
/// and whether H̃ runs its probe column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Nevpt2ResponseStart {
    /// From zero, H̃'s ρ its own probe column's.
    #[default]
    Zero,
    /// From the last MD step's: `input`'s `nevpt2_response` files and its
    /// CASSCF's orbitals and CI, as `[casscf] start = "input"` reads them.
    /// Each state's column and a coupling's h_PQ (with `[nac] pieces =
    /// false` the folded one) is carried to this geometry by the MO
    /// overlap, the roots' signs aligned by their CI overlaps, and the
    /// record's ρ is H̃'s, so no probe column runs
    /// (`docs/nevpt2_gradient.md`, "Config"). Setup refuses it beside
    /// `load`, with no `input`, outside `[nevpt2] quasi_degenerate`, and
    /// with a file missing or of another frame (another basis, space or
    /// roots, other `[gradient] roots` or states, another coupling, or a
    /// record without `rho`).
    Input,
}

impl Default for Nevpt2ResponseTable {
    fn default() -> Self {
        Self {
            load: false,
            write: None,
            write_lambda: true,
            symmetry_gate: true,
            start: Nevpt2ResponseStart::Zero,
        }
    }
}

impl Table for Nevpt2ResponseTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// [`Nevpt2ResponseStart::Input`]'s refusals, `write_lambda`'s
    /// ([`super::files::check_lambda`]), `load`'s beside the CASSCF, then
    /// those of the table's doc, in its order.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        super::start::check(config, dims)?;
        super::files::check_lambda(config, dims)?;
        if self.load && !config.options::<CasscfStep>().load {
            return Err(Error::config(format!(
                "[{}] load = true beside a [casscf] that does not load: the multipliers are in \
                 the CI phases and orbitals of the run that wrote them, which another CASSCF \
                 need not share; set [casscf] load = true from the same run",
                Nevpt2ResponseStep::TABLE
            )));
        }
        if super::nac::states(config).is_some() {
            coupling(config, dims)?;
        }
        if !(config.written::<Gradient<Scf>>() && config.written::<Nevpt2Step>()) {
            return Ok(());
        }
        let at = config.tables.at(Gradient::<Scf>::TABLE).unwrap_or_default();
        let refused = |why: String| {
            Err(Error::config(format!(
                "{at}: [gradient] beside [nevpt2] {why}"
            )))
        };
        let nevpt2 = config.options::<Nevpt2Step>();
        if config.written::<CasciStep>() {
            return refused(
                "over a [casci]: the gradient's reference is a [casscf], whose orbitals are \
                 stationary"
                    .to_owned(),
            );
        }
        if nevpt2.quasi_degenerate {
            return Ok(());
        }
        let roots = config.options::<CasscfStep>().nroots;
        if roots > 1 {
            return refused(format!(
                "over [casscf] nroots = {roots}: a state average's root's NEVPT2 gradient is \
                 the QD gradient's, with quasi_degenerate"
            ));
        }
        if let Some(root) = config.options::<Gradient<Scf>>().root.filter(|&r| r != 0) {
            return refused(format!(
                "with [gradient] root = {root}: without quasi_degenerate, root 0 alone"
            ));
        }
        Ok(())
    }
}

/// The QD-NEVPT2 coupling's refusals (the table's doc).
fn coupling(config: &Config, dims: &Dims) -> Result<()> {
    let at = config.tables.at(Nac::<Nevpt2>::TABLE).unwrap_or_default();
    let frozen = config.options::<Nevpt2Step>().frozen(dims);
    if frozen > 0 {
        return Err(Error::config(format!(
            "{at}: [nac] beside [nevpt2] frozen_core, which freezes {frozen} orbitals: the \
             QD-NEVPT2 coupling is all-electron; set [nevpt2] frozen_core = false"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! `symmetry_gate` (tier 3): the key parses, on by default; a value
    //! that is no boolean is refused naming the key, its line and the value; and a dry budget of
    //! `examples/qd_nevpt2_dw_nac.toml` declares less device scratch for
    //! `nevpt2_response` with it off than on (the gate's own tenants), and
    //! no more pinned.

    use fb_core::error_handling::{ErrorKind, Result};
    use fb_core_gpu::budget::{Backing, Kind};
    use fb_core_gpu::flow::Bus;

    use crate::bus::Config;
    use crate::steps::nevpt2::response::Nevpt2ResponseStep;

    const WATER: &str = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\nncas = 4\n\
                         nelecas = 4\n[nevpt2]\n[gradient]\n";

    fn parse(text: &str) -> Result<Config> {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        Config::parse(text, &data)
    }

    #[test]
    fn the_key_parses_and_a_value_not_a_boolean_is_refused_at_its_line() {
        let gate = |table: &str| {
            let config = parse(&format!("{WATER}{table}")).unwrap();
            config.options::<Nevpt2ResponseStep>().symmetry_gate
        };
        assert!(gate(""));
        assert!(gate("[nevpt2_response]\n"));
        assert!(gate("[nevpt2_response]\nsymmetry_gate = true\n"));
        assert!(!gate("[nevpt2_response]\nsymmetry_gate = false\n"));
        let text = format!("{WATER}[nevpt2_response]\nsymmetry_gate = \"off\"\n");
        let Err(error) = parse(&text) else {
            panic!("symmetry_gate = \"off\" is refused");
        };
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        // The parser's refusal names the key, its line and the value.
        let line = text.lines().count();
        let key = format!(":{line}: [nevpt2_response] symmetry_gate: invalid type");
        assert!(error.message.contains(&key), "{error}");
        assert!(error.message.contains("\"off\""), "{error}");
    }

    #[test]
    fn with_the_gate_off_the_step_declares_less_scratch() {
        let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
        let text = std::fs::read_to_string(examples.join("qd_nevpt2_dw_nac.toml")).unwrap();
        let declared = |gate: bool| {
            let text = text.replace("symmetry_gate = true", &format!("symmetry_gate = {gate}"));
            let mut config = Config::parse(&text, &examples).unwrap();
            config.output = None;
            let run = crate::run(config, Backing::Dry).unwrap();
            let regions = run.plan.bus().ledger().regions();
            [Kind::Device, Kind::Pinned].map(|kind| {
                (regions.iter())
                    .filter(|r| r.step == "nevpt2_response" && r.kind == kind)
                    .map(|r| r.bytes)
                    .sum::<u64>()
            })
        };
        let (on, off) = (declared(true), declared(false));
        println!("nevpt2_response's scratch, device and pinned bytes: on {on:?}, off {off:?}");
        assert!(on[0] > 0, "the step declares its scratch");
        assert!(off[0] < on[0] && off[1] <= on[1], "on {on:?}, off {off:?}");
    }
}
