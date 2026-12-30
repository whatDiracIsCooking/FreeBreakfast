//! `fb_ci::strings` on the host: the addressing a bijection onto
//! `[0, C(n, N))` in ascending order, the lists equal to `a†_p a_q`
//! applied operator by operator, both equal to PySCF's `cistring` on the
//! committed table, and the shapes `new` refuses; a restricted set's
//! classes the brute-force filter of every pattern, its lists the
//! unrestricted set's mapped through its addresses, and a `Space`'s blocks
//! the brute-force count of the determinants meeting every limit.
//! Integers throughout, so every comparison is exact.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

use fb_ci::strings::{Class, Replacement, Space, StringSet};
use fb_core::error_handling::ErrorKind;
use fb_core::testing::fast_tests;

/// Every shape `(n, N)` with n up to `most`.
fn shapes(most: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..=most).flat_map(|n| (0..=n).map(move |e| (n, e)))
}

/// `address(string(k)) == k` for every k of every shape with n up to 12,
/// and the walk over every n-bit pattern in ascending order lands each
/// string of popcount N on the next address in turn and every other
/// pattern on `None`: the addressing is the ascending order's rank, a
/// bijection onto `[0, C(n, N))`.
#[test]
fn every_string_is_addressed_by_its_rank() {
    for (n, e) in shapes(12) {
        let set = StringSet::new(n, e).unwrap();
        let count = fb_core::primitives::binomial(n as i32, e as i32) as usize;
        assert_eq!(set.count(), count, "C({n}, {e})");
        for (k, &s) in set.strings().iter().enumerate() {
            assert_eq!(set.address(s), Some(k), "n {n}, N {e}, string {s:#b}");
        }
        let mut next = 0;
        for s in 0..1_u64 << n {
            if s.count_ones() as usize == e {
                assert_eq!(set.strings()[next], s, "n {n}, N {e}: address {next}");
                assert_eq!(set.address(s), Some(next));
                next += 1;
            } else {
                assert_eq!(set.address(s), None, "n {n}, N {e}, pattern {s:#b}");
            }
        }
        assert_eq!(next, count);
        assert_eq!(set.address(1 << n), None, "a bit at n");
    }
}

/// The sign of `a_o` on `s`, or of `a†_o` on a pattern without o: the
/// orbitals occupied below o, the operators ordered ascending.
fn parity_below(s: u64, o: usize) -> i8 {
    if (s & ((1 << o) - 1)).count_ones().is_multiple_of(2) {
        1
    } else {
        -1
    }
}

/// `a†_p a_q |s⟩` applied operator by operator: `None` when either kills
/// it, else the sign and the string.
fn apply(s: u64, p: usize, q: usize) -> Option<(i8, u64)> {
    if s >> q & 1 == 0 {
        return None;
    }
    let (sign_q, mid) = (parity_below(s, q), s & !(1 << q));
    if mid >> p & 1 == 1 {
        return None;
    }
    Some((sign_q * parity_below(mid, p), mid | (1 << p)))
}

/// Each string's list against a plain loop over every `(p, q)`, through
/// [`apply`], which shares nothing with the module's sign rule: the
/// diagonal terms over q ascending, then every surviving off-diagonal
/// term over q then p ascending, entry for entry, for every shape with n
/// up to 8.
#[test]
fn the_lists_equal_the_operators_applied_one_by_one() {
    for (n, e) in shapes(8) {
        let set = StringSet::new(n, e).unwrap();
        assert_eq!(set.per_string(), e * (n - e + 1));
        for (k, &s) in set.strings().iter().enumerate() {
            let term = |p: usize, q: usize| {
                apply(s, p, q).map(|(sign, to)| Replacement {
                    target: set.address(to).unwrap() as u32,
                    sign,
                    p: p as u8,
                    q: q as u8,
                })
            };
            let mut want: Vec<Replacement> = (0..n).filter_map(|q| term(q, q)).collect();
            for q in 0..n {
                want.extend((0..n).filter(|&p| p != q).filter_map(|p| term(p, q)));
            }
            assert_eq!(set.replacements(k), want, "n {n}, N {e}, string {s:#b}");
        }
    }
}

/// The strings and lists equal PySCF's `cistring.make_strings` and
/// `gen_linkstr_index` on `tests/data/cistring.json`, written by
/// `tools/emit/fci_reference.py`, entry for entry.
#[test]
fn the_order_and_the_lists_equal_pyscfs() {
    let text = include_str!("data/cistring.json");
    let doc: serde_json::Value = serde_json::from_str(text).unwrap();
    let cases = doc["cases"].as_array().unwrap();
    assert_ne!(cases.as_slice(), [] as [serde_json::Value; 0]);
    let int = |v: &serde_json::Value| v.as_i64().unwrap();
    for case in cases {
        let n = int(&case["n_orbitals"]) as usize;
        let e = int(&case["n_electrons"]) as usize;
        let set = StringSet::new(n, e).unwrap();
        let strings: Vec<u64> = (case["strings"].as_array().unwrap().iter())
            .map(|v| int(v) as u64)
            .collect();
        assert_eq!(set.strings(), strings, "n {n}, N {e}");
        let links: Vec<i64> = (case["links"].as_array().unwrap().iter())
            .map(int)
            .collect();
        let ours: Vec<i64> = (0..set.count())
            .flat_map(|k| set.replacements(k))
            .flat_map(|r| {
                [
                    i64::from(r.p),
                    i64::from(r.q),
                    i64::from(r.target),
                    i64::from(r.sign),
                ]
            })
            .collect();
        assert_eq!(ours, links, "n {n}, N {e}");
    }
}

/// The edges at 64 orbitals, where the pattern fills the `u64`, and the
/// shapes `new` refuses: past 64 orbitals, more electrons than orbitals,
/// and more strings or links than an `int32_t` counts.
#[test]
fn the_edges_hold_and_the_refused_shapes_are_config_errors() {
    let full = StringSet::new(64, 64).unwrap();
    assert_eq!(full.strings(), [u64::MAX]);
    assert_eq!(full.address(u64::MAX), Some(0));
    assert_eq!(full.replacements(0).len(), 64);
    let one = StringSet::new(64, 1).unwrap();
    assert_eq!(one.count(), 64);
    assert_eq!(one.strings()[63], 1 << 63);
    assert_eq!(one.address(1 << 63), Some(63));
    let hole = StringSet::new(64, 63).unwrap();
    assert_eq!(hole.strings()[0], u64::MAX >> 1);
    assert_eq!(hole.address(u64::MAX >> 1), Some(0));
    for (n, e) in [(65, 0), (4, 5), (64, 32), (40, 20)] {
        let err = StringSet::new(n, e).unwrap_err();
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "n {n}, N {e}");
    }
}

/// Every restricted shape `(n, N, n1, n3, max_holes, max_electrons)` with
/// n up to `most`, the limits from 0 to one past the subspace's orbitals.
fn restricted_shapes(
    most: usize,
) -> impl Iterator<Item = (usize, usize, usize, usize, usize, usize)> {
    shapes(most).flat_map(|(n, e)| {
        (0..=n).flat_map(move |n1| {
            (0..=n - n1).flat_map(move |n3| {
                (0..=n1 + 1).flat_map(move |h| (0..=n3 + 1).map(move |x| (n, e, n1, n3, h, x)))
            })
        })
    })
}

/// The class `(h, e)` of the n-bit pattern `s`: RAS1 `[0, n1)`'s holes and
/// RAS3 `[n − n3, n)`'s electrons.
fn class_of(s: u64, n: usize, n1: usize, n3: usize) -> (usize, usize) {
    let in1 = (s & ((1 << n1) - 1)).count_ones() as usize;
    (n1 - in1, (s >> (n - n3)).count_ones() as usize)
}

/// For every restricted shape with n up to 8, the strings equal the
/// ascending n-bit patterns of popcount N filtered class by class, (h, e)
/// ascending with h major and only the classes within the limits, each
/// class's first address and count those of its run; `address` inverts
/// `strings` and gives `None` for every other pattern.
#[test]
fn a_restricted_sets_strings_are_the_filtered_patterns_by_class() {
    for (n, e, n1, n3, h, x) in restricted_shapes(8) {
        let set = StringSet::restricted(n, e, n1, n3, h, x).unwrap();
        let patterns: Vec<u64> = (0..1_u64 << n)
            .filter(|s| s.count_ones() as usize == e)
            .collect();
        let (mut strings, mut classes) = (Vec::new(), Vec::new());
        for holes in 0..=n1 {
            for electrons in 0..=n3 {
                let run: Vec<u64> = (patterns.iter().copied())
                    .filter(|&s| class_of(s, n, n1, n3) == (holes, electrons))
                    .collect();
                if holes <= h && electrons <= x && !run.is_empty() {
                    classes.push(Class {
                        holes,
                        electrons,
                        first: strings.len(),
                        count: run.len(),
                    });
                    strings.extend(run);
                }
            }
        }
        let shape = format!("n {n}, N {e}, ras1 {n1}, ras3 {n3}, holes {h}, electrons {x}");
        assert_eq!(set.strings(), strings, "{shape}");
        assert_eq!(set.classes(), classes, "{shape}");
        for s in 0..1_u64 << n {
            let want = strings.iter().position(|&t| t == s);
            assert_eq!(set.address(s), want, "{shape}, pattern {s:#b}");
        }
    }
}

/// For every restricted shape with n up to 8, each string's list is the
/// unrestricted set's list of the same pattern, term for term, with each
/// target mapped through the restricted set's `address`, and `u32::MAX`
/// where the target's pattern is not of the set.
#[test]
fn a_restricted_sets_lists_are_the_unrestricted_ones_mapped() {
    for (n, e, n1, n3, h, x) in restricted_shapes(8) {
        let set = StringSet::restricted(n, e, n1, n3, h, x).unwrap();
        let full = StringSet::new(n, e).unwrap();
        assert_eq!(set.per_string(), full.per_string());
        for (k, &s) in set.strings().iter().enumerate() {
            let want: Vec<Replacement> = (full.replacements(full.address(s).unwrap()).iter())
                .map(|r| Replacement {
                    target: (set.address(full.strings()[r.target as usize]))
                        .map_or(u32::MAX, |a| a as u32),
                    ..*r
                })
                .collect();
            assert_eq!(
                set.replacements(k),
                want,
                "n {n}, N {e}, ras1 {n1}, ras3 {n3}, holes {h}, electrons {x}, string {s:#b}"
            );
        }
    }
}

/// A set with no RAS1 and no RAS3 is one class, (0, 0) over every string,
/// and equals `StringSet::new`'s field for field at any limits.
#[test]
fn a_one_class_set_is_news() {
    for (n, e) in shapes(10) {
        let full = StringSet::new(n, e).unwrap();
        assert_eq!(
            full.classes(),
            [Class {
                holes: 0,
                electrons: 0,
                first: 0,
                count: full.count()
            }]
        );
        for (h, x) in [(0, 0), (1, 2), (5, 0)] {
            let set = StringSet::restricted(n, e, 0, 0, h, x).unwrap();
            assert_eq!(
                (set.n_orbitals(), set.n_electrons(), set.count()),
                (full.n_orbitals(), full.n_electrons(), full.count())
            );
            assert_eq!(set.strings(), full.strings());
            assert_eq!(set.classes(), full.classes());
            assert_eq!(set.per_string(), full.per_string());
            for k in 0..set.count() {
                assert_eq!(set.replacements(k), full.replacements(k), "n {n}, N {e}");
            }
        }
    }
}

/// For every pair of sectors in each n of `orbitals`, every RAS1 and RAS3
/// and every upper limit up to one past twice the subspace, at 0, 1 and 2
/// holes at least, a space and its extended space, one hole below as one
/// above, over the sets built for the extended one: the dimension
/// is the brute-force count of the pattern pairs meeting the limits, the
/// blocks are the allowed class pairs in α-major order and tile
/// `[0, dimension)` in turn, `element` maps the determinants meeting the
/// limits one to one onto `[0, dimension)` by the block formula and every
/// other to `None`, and the space's blocks are the extended space's whose
/// classes meet the space's limits.
fn spaces_blocks(orbitals: std::ops::RangeInclusive<usize>) {
    for n in orbitals {
        for (na, nb) in (0..=n).flat_map(|a| (0..=n).map(move |b| (a, b))) {
            for (n1, n3) in (0..=n).flat_map(|n1| (0..=n - n1).map(move |n3| (n1, n3))) {
                for (h, x) in (0..=2 * n1 + 1).flat_map(|h| (0..=2 * n3 + 1).map(move |x| (h, x))) {
                    let alpha = StringSet::restricted(n, na, n1, n3, h + 1, x + 1).unwrap();
                    let beta = StringSet::restricted(n, nb, n1, n3, h + 1, x + 1).unwrap();
                    for low in 0..=2 {
                        let space = Space::new(&alpha, &beta, low, h, x).unwrap();
                        let below = low.saturating_sub(1);
                        let extended = Space::new(&alpha, &beta, below, h + 1, x + 1).unwrap();
                        let shape = format!(
                            "n {n}, N {na} {nb}, ras1 {n1}, ras3 {n3}, holes {low} to {h}, \
                             electrons {x}"
                        );
                        let sets = (&alpha, &beta);
                        check_space(sets, &space, (n, n1, n3), (low, h, x), &shape);
                        let limits = (below, h + 1, x + 1);
                        check_space(sets, &extended, (n, n1, n3), limits, &shape);
                        let pairs = |s: &Space| -> Vec<(usize, usize)> {
                            s.blocks().iter().map(|b| (b.alpha, b.beta)).collect()
                        };
                        let within: Vec<(usize, usize)> = (pairs(&extended).into_iter())
                            .filter(|&(a, b)| {
                                let (ca, cb) = (alpha.classes()[a], beta.classes()[b]);
                                (low..=h).contains(&(ca.holes + cb.holes))
                                    && ca.electrons + cb.electrons <= x
                            })
                            .collect();
                        assert_eq!(pairs(&space), within, "{shape}");
                    }
                }
            }
        }
    }
}

/// [`spaces_blocks`] with n up to 5.
#[test]
fn a_spaces_blocks_are_the_determinants_meeting_both_limits() {
    spaces_blocks(0..=5);
}

/// [`spaces_blocks`] at n = 6. Slow (`docs/testing.md`, "Slow cases"): the
/// brute force over every pattern pair of its sectors;
/// `a_spaces_blocks_are_the_determinants_meeting_both_limits` is its
/// family's representative.
#[test]
fn a_spaces_blocks_at_six_orbitals_are_the_determinants_meeting_both_limits() {
    if fast_tests() {
        return;
    }
    spaces_blocks(6..=6);
}

/// One space against the brute force over every pattern pair.
#[expect(
    clippy::disallowed_macros,
    reason = "a test marks the elements it has seen on the plain heap: the harness allocates, not a step's body"
)]
fn check_space(
    (alpha, beta): (&StringSet, &StringSet),
    space: &Space,
    (n, n1, n3): (usize, usize, usize),
    (low, h, x): (usize, usize, usize),
    shape: &str,
) {
    let meets = |holes: usize, electrons: usize| low <= holes && holes <= h && electrons <= x;
    let mut end = 0;
    let mut last = None;
    for block in space.blocks() {
        let (ca, cb) = (alpha.classes()[block.alpha], beta.classes()[block.beta]);
        assert!(
            meets(ca.holes + cb.holes, ca.electrons + cb.electrons),
            "{shape}"
        );
        assert!(
            last < Some((block.alpha, block.beta)),
            "{shape}: α major, β ascending"
        );
        last = Some((block.alpha, block.beta));
        assert_eq!(block.first, end, "{shape}: the blocks tile");
        end += ca.count * cb.count;
    }
    assert_eq!(end, space.dimension(), "{shape}");
    let allowed = |ca: &Class, cb: &Class| meets(ca.holes + cb.holes, ca.electrons + cb.electrons);
    let blocks = (alpha.classes().iter())
        .flat_map(|ca| beta.classes().iter().map(move |cb| (ca, cb)))
        .filter(|(ca, cb)| allowed(ca, cb))
        .count();
    assert_eq!(
        space.blocks().len(),
        blocks,
        "{shape}: every allowed pair a block"
    );
    let mut seen = vec![false; space.dimension()];
    let patterns = |e: usize| (0..1_u64 << n).filter(move |s| s.count_ones() as usize == e);
    for sa in patterns(alpha.n_electrons()) {
        for sb in patterns(beta.n_electrons()) {
            let ((ha, ea), (hb, eb)) = (class_of(sa, n, n1, n3), class_of(sb, n, n1, n3));
            let element = (alpha.address(sa).zip(beta.address(sb)))
                .and_then(|(ia, ib)| space.element(ia, ib));
            if !meets(ha + hb, ea + eb) {
                assert_eq!(element, None, "{shape}: {sa:#b} {sb:#b} outside");
                continue;
            }
            let (ia, ib) = (alpha.address(sa).unwrap(), beta.address(sb).unwrap());
            let element = element.unwrap_or_else(|| panic!("{shape}: {sa:#b} {sb:#b}"));
            let (a, b) = (
                alpha
                    .classes()
                    .iter()
                    .position(|c| (c.holes, c.electrons) == (ha, ea))
                    .unwrap(),
                beta.classes()
                    .iter()
                    .position(|c| (c.holes, c.electrons) == (hb, eb))
                    .unwrap(),
            );
            let block = space
                .blocks()
                .iter()
                .find(|k| (k.alpha, k.beta) == (a, b))
                .unwrap();
            let (ca, cb) = (alpha.classes()[a], beta.classes()[b]);
            assert_eq!(
                element,
                block.first + (ia - ca.first) * cb.count + (ib - cb.first),
                "{shape}"
            );
            assert!(!seen[element], "{shape}: element {element} twice");
            seen[element] = true;
        }
    }
    assert!(
        seen.iter().all(|&s| s),
        "{shape}: every element a determinant"
    );
    assert_eq!(
        space.element(alpha.count(), 0),
        None,
        "{shape}: past the α set"
    );
    assert_eq!(
        space.element(0, beta.count()),
        None,
        "{shape}: past the β set"
    );
}

/// The shapes `restricted` and `Space::new` refuse: RAS1 and RAS3 past
/// the orbitals, and a dimension at or past 2³¹, each set's count and
/// links under it.
#[test]
fn the_refused_restrictions_and_spaces_are_config_errors() {
    let err = StringSet::restricted(6, 3, 4, 3, 1, 1).unwrap_err();
    assert_eq!(err.kind, ErrorKind::InvalidConfig);
    // C(20, 7)² = 77520², past 2³¹.
    let set = StringSet::new(20, 7).unwrap();
    let err = Space::new(&set, &set, 0, 0, 0).unwrap_err();
    assert_eq!(err.kind, ErrorKind::InvalidConfig);
    let small = StringSet::new(20, 1).unwrap();
    assert_eq!(
        Space::new(&set, &small, 0, 0, 0).unwrap().dimension(),
        77520 * 20
    );
}
