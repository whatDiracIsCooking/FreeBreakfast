//! The orbital and aux sets a kernel test places: a carried pair whole, or
//! a pair trimmed to what its classes need. A launch's class is its three
//! shells' momenta, `(la, lb, lP)`, and a case that is there to reach
//! every class a heavy atom's sets hold needs one shell of each momentum
//! on that atom, while its cost grows with every contracted shell's record
//! products (Zn's cc-pVTZ s shells are 20 primitives each, its
//! cc-pVTZ-acCD-6-6 ones 33). Of every element past hydrogen the trimmed
//! pair keeps:
//!
//! - of the orbital set, each momentum's last shell and the first s shell,
//!   the deepest contraction, so a launch's cells are still cut as a deep
//!   contraction's are (`common/cut.rs`);
//! - of the aux set, each momentum's first shell. An acCD set's shells of
//!   one momentum share their primitives and are orthogonalized in turn,
//!   so the last ones' coefficients are up to about 170 times the shell's
//!   norm and cancel. A cell of such a shell adds terms far larger than
//!   its integrals, which a bar in units of the summed terms does not
//!   bound; the first ones' coefficients are at most twice the norm.
//!
//! Hydrogen's shells are another carried pair's, whole.

use std::collections::{BTreeMap, BTreeSet};

use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, BasisStamp, ShellStamp};
use fb_integrals::df_eri::for_each_pair;

/// A case's orbital and aux sets, each pair its orbital set's name then
/// its aux set's.
#[derive(Clone, Copy)]
pub(crate) enum Named {
    /// A carried pair, whole.
    Whole(&'static str, &'static str),
    /// `heavy`'s pair trimmed (module docs), hydrogen's shells
    /// `hydrogen`'s pair's.
    Trimmed {
        heavy: (&'static str, &'static str),
        hydrogen: (&'static str, &'static str),
    },
}

impl Named {
    /// The pair's names, a trimmed one's its heavy pair's with `-trimmed`.
    pub(crate) fn names(self) -> (String, String) {
        match self {
            Self::Whole(orbital, aux) => (orbital.to_owned(), aux.to_owned()),
            Self::Trimmed { heavy, .. } => (
                format!("{}-trimmed", heavy.0),
                format!("{}-trimmed", heavy.1),
            ),
        }
    }

    /// The carried pair a trimmed one was cut from; a whole pair, itself.
    pub(crate) fn untrimmed(self) -> Self {
        match self {
            Self::Whole(..) => self,
            Self::Trimmed { heavy, .. } => Self::Whole(heavy.0, heavy.1),
        }
    }

    /// The pair on `m`, primitive-normalized as the steps place them.
    pub(crate) fn place(self, m: &Molecule) -> (BasisSet, BasisSet) {
        let orbital = |name| fb_io::basis::resolve_basis(name).expect("a carried basis");
        let aux = |name| fb_io::basis::resolve_aux_basis(name).expect("a carried aux basis");
        let (orbital, aux) = match self {
            Self::Whole(o, a) => (orbital(o), aux(a)),
            Self::Trimmed { heavy, hydrogen } => (
                trimmed(
                    &orbital(heavy.0),
                    &orbital(hydrogen.0),
                    |l, before, after| !after.contains(&l) || (l == 0 && !before.contains(&0)),
                ),
                trimmed(&aux(heavy.1), &aux(hydrogen.1), |l, before, _| {
                    !before.contains(&l)
                }),
            ),
        };
        let on = |stamp: BasisStamp| {
            stamp
                .primitive_normalized()
                .place(m)
                .expect("the set covers the molecule")
        };
        (on(orbital), on(aux))
    }

    /// The classes `(la, lb, lP)` a pass over the pair on `m` launches
    /// with no pair screened out: each class of its shell pairs against
    /// each momentum its aux set holds.
    pub(crate) fn classes(self, m: &Molecule) -> BTreeSet<(i32, i32, i32)> {
        let (basis, aux) = self.place(m);
        let aux_momenta: BTreeSet<i32> = aux
            .shells()
            .iter()
            .map(fb_basis::Shell::angular_momentum)
            .collect();
        let mut classes = BTreeSet::new();
        for_each_pair(&basis, |la, lb, _, _| {
            classes.extend(aux_momenta.iter().map(|&lp| (la, lb, lp)));
        });
        classes
    }
}

/// The classes as one line, `(la lb|lP)` each, after their count.
pub(crate) fn listed(classes: &BTreeSet<(i32, i32, i32)>) -> String {
    let each: Vec<String> = classes
        .iter()
        .map(|(la, lb, lp)| format!("({la} {lb}|{lp})"))
        .collect();
    format!("{}: {}", classes.len(), each.join(" "))
}

/// `heavy` with each element's shells cut to those `keep` holds for, given
/// a shell's momentum, those of the shells before it and those of the
/// shells after it, in the set's order, and hydrogen's shells
/// `hydrogen`'s.
fn trimmed(
    heavy: &BasisStamp,
    hydrogen: &BasisStamp,
    keep: impl Fn(i32, &[i32], &[i32]) -> bool,
) -> BasisStamp {
    let mut elements: BTreeMap<i32, Vec<ShellStamp>> = heavy
        .element_shells()
        .iter()
        .map(|(&z, shells)| {
            let l: Vec<i32> = shells.iter().map(ShellStamp::angular_momentum).collect();
            let kept = (shells.iter().enumerate())
                .filter(|&(i, _)| keep(l[i], &l[..i], &l[i + 1..]))
                .map(|(_, s)| s.clone())
                .collect();
            (z, kept)
        })
        .collect();
    let light = hydrogen.shells_for(1).expect("the set carries hydrogen");
    elements.insert(1, light.to_vec());
    BasisStamp::new(elements, "")
}
