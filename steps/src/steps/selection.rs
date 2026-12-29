//! The active space by index, which `[casci]` takes and `[casscf]` will
//! share (`docs/casscf.md`, "Orbitals, pairs and conventions", "Config"):
//! from the table's `ncas`, `nelecas` and `active` and the SCF's
//! occupations, the order C's columns are put in, core, active, the rest,
//! the order `EriManager::active_space` takes them in. The port of
//! `cpp-final:src/pipeline/active_space`'s index path; its AVAS and its
//! start from a file are not ported (`docs/casscf.md`, "Out of scope").
//!
//! **The order is PySCF's `sort_mo`, 0-based**: the core is the
//! `(N − nelecas) / 2` lowest orbitals not active, ascending; then the
//! active ones, as `active` names them or, with none named, the `ncas`
//! above the core; then the rest, ascending. N is `n_alpha + n_beta`, and
//! the active electrons' spins are the molecule's: `N_α − N_β = 2S =
//! n_alpha − n_beta`. At an open shell every core orbital is doubly
//! occupied in the SCF and every singly occupied one active, so the active
//! space holds `n_alpha − n_core` alpha and `n_beta − n_core` beta
//! electrons, as PySCF's `mcscf.CASCI(mf, ncas, (n_α, n_β))` over its ROHF
//! has them.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Stream, part, part_mut};

/// An active space's shape and the SCF orbital each of C's columns takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Space {
    /// The doubly occupied core: columns `[0, n_core)`.
    pub n_core: usize,
    /// The active orbitals: columns `[n_core, n_core + n_act)`.
    pub n_act: usize,
    /// The active electrons of each spin, `(N_α, N_β)`.
    pub electrons: (usize, usize),
    /// The SCF's orbital of each column, `n_mo` of them.
    pub columns: Vec<usize>,
}

impl Space {
    /// The space `table`'s `ncas`, `nelecas` and `active` name over an SCF
    /// of `n_alpha` and `n_beta` occupied orbitals of `n_mo` (the
    /// module's order).
    ///
    /// ```text
    /// ncas 4, nelecas 4 over water (5, 5) of 24: core 0 1 2, active 3 4 5 6, rest 7 ..
    /// ncas 4, nelecas 3, active [3, 4, 5, 7] over (5, 4): core 0 1 2, active 3 4 5 7, rest 6 8 ..
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig`, naming `[<table>]`'s key: `ncas` or `nelecas`
    /// missing; `ncas` 0 or past the orbitals with the core; a `nelecas`
    /// and multiplicity that do not fit `ncas` (2S above `nelecas`, of
    /// the other parity, or N_α above `ncas`) or leave a negative or odd
    /// core; `active` not `ncas` distinct indices below `n_mo`; and at an
    /// open shell a core orbital not doubly occupied or a singly occupied
    /// one not active.
    pub(crate) fn new(
        table: &str,
        (ncas, nelecas, active): (Option<usize>, Option<usize>, &[usize]),
        (n_alpha, n_beta, n_mo): (usize, usize, usize),
    ) -> Result<Space> {
        let refused = |key: &str, why: String| Error::config(format!("[{table}] {key}: {why}"));
        let ncas = ncas.ok_or_else(|| refused("ncas", "is required".to_owned()))?;
        let nelecas = nelecas.ok_or_else(|| refused("nelecas", "is required".to_owned()))?;
        if ncas == 0 {
            return Err(refused("ncas", "is at least 1".to_owned()));
        }
        let (n, two_s) = (n_alpha + n_beta, n_alpha - n_beta);
        let alpha = (nelecas + two_s) / 2;
        if two_s > nelecas || (nelecas - two_s) % 2 != 0 || alpha > ncas {
            return Err(refused(
                "nelecas",
                format!(
                    "{nelecas} active electrons at multiplicity {} do not fit ncas = {ncas}: \
                     N_alpha - N_beta = {two_s} must be at most nelecas and of its parity, and \
                     N_alpha at most ncas",
                    two_s + 1
                ),
            ));
        }
        if nelecas > n || (n - nelecas) % 2 != 0 {
            return Err(refused(
                "nelecas",
                format!("{nelecas} of the {n} electrons leave no whole doubly occupied core"),
            ));
        }
        let n_core = (n - nelecas) / 2;
        if n_core + ncas > n_mo {
            return Err(refused(
                "ncas",
                format!("{ncas} active orbitals over a core of {n_core} pass the {n_mo} orbitals"),
            ));
        }
        let chosen: Vec<usize> = match active.is_empty() {
            true => (n_core..n_core + ncas).collect(),
            false => active.to_vec(),
        };
        if chosen.len() != ncas {
            return Err(refused(
                "active",
                format!("names {} orbitals, not ncas = {ncas}", chosen.len()),
            ));
        }
        #[expect(
            clippy::disallowed_macros,
            reason = "setup's flags, one an orbital, made by the table's check and mem_budget"
        )]
        let mut is_active = vec![false; n_mo];
        for &i in &chosen {
            if i >= n_mo {
                return Err(refused(
                    "active",
                    format!("orbital {i} is not below {n_mo}"),
                ));
            }
            if std::mem::replace(&mut is_active[i], true) {
                return Err(refused("active", format!("orbital {i} is named twice")));
            }
        }
        let mut columns: Vec<usize> = (0..n_mo).filter(|&i| !is_active[i]).take(n_core).collect();
        let first_rest = columns.last().map_or(0, |&i| i + 1);
        columns.extend(&chosen);
        columns.extend((first_rest..n_mo).filter(|&i| !is_active[i]));
        if let Some(&i) = columns[..n_core].iter().find(|&&i| i >= n_beta) {
            return Err(refused(
                "active",
                format!("core orbital {i} is not doubly occupied in the SCF, of {n_beta}"),
            ));
        }
        if let Some(i) = (n_beta..n_alpha).find(|&i| !is_active[i]) {
            return Err(refused(
                "active",
                format!("singly occupied orbital {i} of the SCF is not active"),
            ));
        }
        Ok(Space {
            n_core,
            n_act: ncas,
            electrons: (alpha, nelecas - alpha),
            columns,
        })
    }

    /// Enqueue on `stream` the SCF's orbitals `c_scf`, `n_ao` rows a
    /// column, into `c` in the space's order: one device copy a run of
    /// columns consecutive in both, so the columns are the SCF's exactly.
    ///
    /// # Errors
    /// A copy's failure.
    pub(crate) fn rotate(
        &self,
        stream: &Stream,
        n_ao: usize,
        c_scf: &impl DeviceSlice<f64>,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let mut j = 0;
        while j < self.columns.len() {
            let from = self.columns[j];
            let run = (j..self.columns.len())
                .take_while(|&k| self.columns[k] == from + (k - j))
                .count();
            stream.copy_device(
                &mut part_mut(c, j * n_ao, run * n_ao),
                &part(c_scf, from * n_ao, run * n_ao),
            )?;
            j += run;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Space;

    /// `ncas`, `nelecas` and `active`.
    type Keys<'a> = (Option<usize>, Option<usize>, &'a [usize]);

    fn space(keys: Keys<'_>, occ: (usize, usize)) -> Space {
        Space::new("casci", keys, (occ.0, occ.1, 24)).unwrap()
    }

    fn refused(keys: Keys<'_>, occ: (usize, usize)) -> String {
        Space::new("casci", keys, (occ.0, occ.1, 24))
            .unwrap_err()
            .message
    }

    /// The docs' two orders: the frontier CAS(4,4) of a closed shell and a
    /// named, non-contiguous CAS(3,4) of a doublet.
    #[test]
    fn the_order_is_sort_mos() {
        let s = space((Some(4), Some(4), &[]), (5, 5));
        assert_eq!((s.n_core, s.n_act, s.electrons), (3, 4, (2, 2)));
        assert_eq!(s.columns, (0..24).collect::<Vec<_>>());
        let s = space((Some(4), Some(3), &[3, 4, 5, 7]), (5, 4));
        assert_eq!((s.n_core, s.n_act, s.electrons), (3, 4, (2, 1)));
        let want: Vec<usize> = [0, 1, 2, 3, 4, 5, 7, 6].into_iter().chain(8..24).collect();
        assert_eq!(s.columns, want);
    }

    /// Each refusal names its key.
    #[test]
    fn a_space_that_does_not_fit_is_refused_naming_the_key() {
        let cases: [(Keys<'_>, (usize, usize), &str); 9] = [
            ((None, Some(4), &[]), (5, 5), "[casci] ncas: is required"),
            ((Some(4), None, &[]), (5, 5), "[casci] nelecas: is required"),
            (
                (Some(0), Some(0), &[]),
                (5, 5),
                "[casci] ncas: is at least 1",
            ),
            // An odd count at a singlet, and 2S above nelecas.
            (
                (Some(4), Some(3), &[]),
                (5, 5),
                "[casci] nelecas: 3 active electrons",
            ),
            (
                (Some(4), Some(0), &[]),
                (5, 3),
                "[casci] nelecas: 0 active electrons",
            ),
            // N_alpha = 3 above ncas = 2.
            (
                (Some(2), Some(4), &[]),
                (6, 4),
                "[casci] nelecas: 4 active electrons",
            ),
            (
                (Some(4), Some(4), &[3, 4, 5]),
                (5, 5),
                "[casci] active: names 3",
            ),
            (
                (Some(4), Some(4), &[3, 4, 4, 5]),
                (5, 5),
                "orbital 4 is named twice",
            ),
            (
                (Some(4), Some(3), &[1, 5, 6, 7]),
                (5, 4),
                "singly occupied orbital 4",
            ),
        ];
        for (keys, occ, want) in cases {
            let got = refused(keys, occ);
            assert!(got.contains(want), "{got}");
        }
        let got = refused((Some(4), Some(3), &[0, 1, 2, 4]), (5, 4));
        assert!(
            got.contains("core orbital 5 is not doubly occupied"),
            "{got}"
        );
    }
}
