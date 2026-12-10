//! The spec of a restricted active space (`docs/rasscf.md`, "The space",
//! "The refusals"): the active orbitals split, in their order, into RAS1
//! `[0, n1)`, RAS2 `[n1, n1 + n2)` and RAS3 `[n1 + n2, n_cas)`, and the
//! determinants kept to those with at most `max_holes` holes in RAS1 and at
//! most `max_electrons` electrons in RAS3, α and β together.
//!
//! The spec is plain integers and the checks on them. It hands
//! [`Pairs::with_subspaces`](crate::orbital_pairs::Pairs::with_subspaces)
//! its subspaces ([`Spec::ras`]) and `fb-ci`'s restricted string sets their
//! numbers ([`Spec::ras`], [`Spec::nelec`], [`Spec::max_holes`],
//! [`Spec::max_electrons`]); `fb-ci` never sees the spec.
//!
//! Every refusal is made once, here, at construction, `InvalidConfig`
//! naming the key: a spec that exists restricts a space that has a
//! determinant, and each of its limits restricts it.

use fb_core::error_handling::{Error, Result};

/// A restricted active space: its three subspaces, its electrons and its
/// two limits (the module's doc).
///
/// ```
/// use fb_mcscf::ras::Spec;
///
/// // 2 RAS1, 3 RAS2 and 2 RAS3 orbitals, 3 α and 3 β electrons, at most
/// // two holes in RAS1 and one electron in RAS3.
/// let spec = Spec::new([2, 3, 2], (3, 3), Some(2), Some(1)).unwrap();
/// assert_eq!(spec.ras(), [2, 3, 2]);
/// assert_eq!((spec.max_holes(), spec.max_electrons()), (2, 1));
///
/// // RAS1 holds at most min(2, 7 − 3) holes a spin: 4 is no restriction.
/// assert!(Spec::new([2, 3, 2], (3, 3), Some(4), Some(1)).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    ras: [usize; 3],
    nelec: (usize, usize),
    max_holes: usize,
    max_electrons: usize,
}

impl Spec {
    /// The space of `ras = [n1, n2, n3]` active orbitals holding
    /// `nelec = (N_α, N_β)` electrons, at most `max_holes` holes in RAS1 and
    /// at most `max_electrons` electrons in RAS3; a limit is `None` exactly
    /// when its subspace is empty.
    ///
    /// # Errors
    /// `InvalidConfig` naming the key (`docs/rasscf.md`, "The refusals"):
    /// `ras` for n1 = n3 = 0, a CAS; `nelecas` for more electrons of a spin
    /// than active orbitals; `max_holes` or `max_electrons` given for an
    /// empty subspace, missing for a non-empty one, 0, or at or above the
    /// most its subspace can hold, Σ_σ min(n1, n_cas − N_σ) holes and
    /// Σ_σ min(n3, N_σ) electrons; and `ras` for a space with no
    /// determinant at those limits.
    pub fn new(
        ras: [usize; 3],
        nelec: (usize, usize),
        max_holes: Option<usize>,
        max_electrons: Option<usize>,
    ) -> Result<Spec> {
        let [n1, n2, n3] = ras;
        let (na, nb) = nelec;
        let Some(n_cas) = n1.checked_add(n2).and_then(|n| n.checked_add(n3)) else {
            return Err(Error::config(format!(
                "ras: ras = {ras:?} sums past the orbitals a count holds"
            )));
        };
        if n1 == 0 && n3 == 0 {
            return Err(Error::config(format!(
                "ras: ras = {ras:?} has no RAS1 and no RAS3, so the space is a CAS: use [casci] \
                 or [casscf]"
            )));
        }
        if na > n_cas || nb > n_cas {
            return Err(Error::config(format!(
                "ras: nelecas = ({na}, {nb}) does not fit the {n_cas} active orbitals"
            )));
        }
        let max_holes = limit(
            "max_holes",
            "holes in RAS1",
            n1,
            max_holes,
            n1.min(n_cas - na) + n1.min(n_cas - nb),
            "RAS1 is always full: put it in the core",
        )?;
        let max_electrons = limit(
            "max_electrons",
            "electrons in RAS3",
            n3,
            max_electrons,
            n3.min(na) + n3.min(nb),
            "RAS3 is always empty: put it in the virtuals",
        )?;
        let classes = |n_e: usize| {
            (0..=n1.min(max_holes)).flat_map(move |h| {
                (0..=n3.min(max_electrons)).filter_map(move |e| {
                    // n1 − h electrons in RAS1, e in RAS3, the rest in RAS2.
                    let in2 = n_e.checked_sub(n1 - h + e)?;
                    (in2 <= n2).then_some((h, e))
                })
            })
        };
        let any = classes(na).any(|(ha, ea)| {
            classes(nb).any(|(hb, eb)| ha + hb <= max_holes && ea + eb <= max_electrons)
        });
        if !any {
            return Err(Error::config(format!(
                "ras: ras = {ras:?} at nelecas = ({na}, {nb}), max_holes = {max_holes} and \
                 max_electrons = {max_electrons} has no determinant"
            )));
        }
        Ok(Spec {
            ras,
            nelec,
            max_holes,
            max_electrons,
        })
    }

    /// `[n1, n2, n3]`: the active subspaces in order, as
    /// [`Pairs::with_subspaces`](crate::orbital_pairs::Pairs::with_subspaces)
    /// takes them, and `fb-ci`'s RAS1 and RAS3 sizes.
    #[must_use]
    pub fn ras(&self) -> [usize; 3] {
        self.ras
    }

    /// `(N_α, N_β)`, the active electrons of each spin.
    #[must_use]
    pub fn nelec(&self) -> (usize, usize) {
        self.nelec
    }

    /// The most holes in RAS1, α and β together; 0 for an empty RAS1.
    #[must_use]
    pub fn max_holes(&self) -> usize {
        self.max_holes
    }

    /// The most electrons in RAS3, α and β together; 0 for an empty RAS3.
    #[must_use]
    pub fn max_electrons(&self) -> usize {
        self.max_electrons
    }
}

/// The limit `key` on the `what` of a subspace of `n` orbitals, which can
/// hold at most `most`: `given` when it restricts, 0 for an empty subspace,
/// else `InvalidConfig` naming `key`, `zero` saying what a limit of 0
/// means.
fn limit(
    key: &str,
    what: &str,
    n: usize,
    given: Option<usize>,
    most: usize,
    zero: &str,
) -> Result<usize> {
    match (n, given) {
        (0, None) => Ok(0),
        (0, Some(l)) => Err(Error::config(format!(
            "ras: {key} = {l} is given for an empty subspace: leave it out"
        ))),
        (_, None) => Err(Error::config(format!(
            "ras: {key} is required for a subspace of {n} orbitals: there is no default \
             restriction"
        ))),
        (_, Some(0)) => Err(Error::config(format!("ras: {key} = 0: {zero}"))),
        (_, Some(l)) if l >= most => Err(Error::config(format!(
            "ras: {key} = {l} restricts nothing, since the subspace holds at most {most} {what}: \
             merge it into RAS2"
        ))),
        (_, Some(l)) => Ok(l),
    }
}
