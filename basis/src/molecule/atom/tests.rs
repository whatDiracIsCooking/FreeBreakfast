use super::{Atom, Element};

/// Every element, Z = 1 ..= 118.
fn every_element() -> impl Iterator<Item = Element> {
    (1..=118).map(|z| Element::from_z(z).unwrap())
}

#[test]
fn element_value_is_atomic_number() {
    assert_eq!(Element::Sentinel.z(), 0);
    assert_eq!(Element::H.z(), 1);
    assert_eq!(Element::C.z(), 6);
    assert_eq!(Element::O.z(), 8);
    assert_eq!(Element::Fe.z(), 26);
    assert_eq!(Element::U.z(), 92);
    assert_eq!(Element::Og.z(), 118);
}

/// No C++ counterpart: the cast it replaces cannot fail.
#[test]
fn from_z_inverts_z_and_stops_at_oganesson() {
    for z in 0..=118 {
        assert_eq!(Element::from_z(z).map(Element::z), Some(z));
    }
    assert_eq!(Element::from_z(119), None);
    assert_eq!(Element::from_z(u8::MAX), None);
}

#[test]
fn default_atom_sits_at_origin_with_no_element() {
    let atom = Atom::default();
    assert_eq!(atom.position.x, 0.0);
    assert_eq!(atom.position.y, 0.0);
    assert_eq!(atom.position.z, 0.0);
    assert_eq!(atom.element, Element::Sentinel);
}

#[test]
fn every_symbol_round_trips() {
    for element in every_element() {
        assert_eq!(Element::from_symbol(element.symbol()), element);
    }
    assert_eq!(Element::Sentinel.symbol(), "");
}

#[test]
fn symbols_are_a_capital_then_at_most_one_lowercase() {
    for element in every_element() {
        let symbol = element.symbol().as_bytes();
        assert!(symbol.len() == 1 || symbol.len() == 2, "{element:?}");
        assert!(symbol[0].is_ascii_uppercase(), "{element:?}");
        if symbol.len() == 2 {
            assert!(symbol[1].is_ascii_lowercase(), "{element:?}");
        }
    }
}

/// No C++ counterpart: here the variant's name is the symbol, so this
/// pins that the table and the variants are one list.
#[test]
fn symbol_is_the_variant_name() {
    for element in every_element() {
        assert_eq!(format!("{element:?}"), element.symbol());
    }
}

#[test]
fn symbol_lookup_ignores_case() {
    assert_eq!(Element::from_symbol("Cl"), Element::Cl);
    assert_eq!(Element::from_symbol("CL"), Element::Cl);
    assert_eq!(Element::from_symbol("cl"), Element::Cl);
    assert_eq!(Element::from_symbol("cL"), Element::Cl);
    assert_eq!(Element::from_symbol("h"), Element::H);
}

/// A one-letter symbol is not a prefix match for a two-letter one, and
/// folding a two-letter symbol's case never splits it into two elements
/// ("CO" is cobalt, not carbon).
#[test]
fn symbol_lookup_matches_the_whole_symbol() {
    assert_eq!(Element::from_symbol("C"), Element::C);
    assert_eq!(Element::from_symbol("Co"), Element::Co);
    assert_eq!(Element::from_symbol("CO"), Element::Co);
    assert_eq!(Element::from_symbol("Cs"), Element::Cs);
    assert_eq!(Element::from_symbol("N"), Element::N);
    assert_eq!(Element::from_symbol("NA"), Element::Na);
}

#[test]
fn unknown_symbol_is_sentinel() {
    assert_eq!(Element::from_symbol(""), Element::Sentinel);
    assert_eq!(Element::from_symbol("Xx"), Element::Sentinel);
    assert_eq!(Element::from_symbol("Abc"), Element::Sentinel);
    assert_eq!(Element::from_symbol("J"), Element::Sentinel);
    assert_eq!(Element::from_symbol("1"), Element::Sentinel);
}

/// No trimming: the readers split on whitespace before they look a
/// symbol up.
#[test]
fn padded_symbol_is_sentinel() {
    assert_eq!(Element::from_symbol(" H"), Element::Sentinel);
    assert_eq!(Element::from_symbol("H "), Element::Sentinel);
    assert_eq!(Element::from_symbol(" Fe"), Element::Sentinel);
}
