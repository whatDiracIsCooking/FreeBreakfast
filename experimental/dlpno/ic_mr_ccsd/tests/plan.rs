//! The generated equations' file (#6313): the terms and the nodes it holds by
//! block and order, against the counts `reference/plan.py` makes from the
//! term lists; that every label and name along a node agrees; and that the
//! reader refuses a file where one does not. What the equations are worth is
//! `reference/plan.py --check`'s.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use fb_dlpno_ic_mr_ccsd::plan::{Block, Class, Label, Plan, Space, Tensor, committed, read};
use flate2::{Compression, write::GzEncoder};

fn blocks(plan: &Plan) -> [(&'static str, &Block); 5] {
    [
        ("active", &plan.active),
        ("region_singles", &plan.region_singles),
        ("first_order", &plan.first_order),
        ("heff", &plan.heff),
        ("metric", &plan.metric),
    ]
}

/// The amplitudes in a factor.
fn order(tensor: Tensor) -> usize {
    usize::from(matches!(tensor, Tensor::Amplitude(_)))
}

/// The terms of the block multiplied out, by their number of amplitudes.
fn terms(block: &Block) -> [usize; 3] {
    let mut made: Vec<[usize; 3]> = Vec::new();
    for node in &block.nodes {
        let mut count = [0; 3];
        for leaf in &node.leaves {
            count[order(leaf.tensor)] += 1;
        }
        for product in &node.products {
            let shift = order(product.tensor);
            for (k, n) in made[product.node].iter().enumerate() {
                // No term has three: they would be past the end.
                if *n > 0 {
                    count[k + shift] += n;
                }
            }
        }
        made.push(count);
    }
    let mut sum = [0; 3];
    for output in &block.outputs {
        for (sum, n) in sum.iter_mut().zip(made[output.node]) {
            *sum += n;
        }
    }
    sum
}

/// The nodes by the order of the highest term that goes through them.
fn nodes(block: &Block) -> [usize; 3] {
    // The most amplitudes inside a node, and on a way from an output to it.
    let mut inside: Vec<usize> = Vec::new();
    for node in &block.nodes {
        let leaves = node.leaves.iter().map(|x| order(x.tensor));
        let products = node.products.iter();
        let products = products.map(|x| order(x.tensor) + inside[x.node]);
        inside.push(leaves.chain(products).max().unwrap());
    }
    let mut above = vec![0; inside.len()];
    let mut count = [0; 3];
    for (place, node) in block.nodes.iter().enumerate().rev() {
        for product in &node.products {
            let way = above[place] + order(product.tensor);
            above[product.node] = above[product.node].max(way);
        }
        count[above[place] + inside[place]] += 1;
    }
    count
}

#[test]
fn the_counts_by_block_and_order() {
    let plan = committed().unwrap();
    assert_eq!(plan.nominal, [9, 4, 69]);
    // (block, terms, nodes, fixed nodes, products): the terms are the lists'
    // own, which `reference/plan.py` counts and prints.
    let want = [
        (
            "active",
            [65, 3431, 84_347],
            [0, 124, 28_656],
            17_461,
            53_973,
        ),
        ("region_singles", [3, 18, 15], [0, 4, 15], 4, 19),
        ("first_order", [69, 0, 0], [42, 0, 0], 42, 31),
        ("heff", [5, 63, 388], [0, 4, 219], 107, 299),
        ("metric", [53, 0, 0], [30, 0, 0], 30, 0),
    ];
    let got = blocks(&plan).map(|(name, block)| {
        let fixed = block.nodes.iter().filter(|x| x.fixed).count();
        let products = block.nodes.iter().map(|x| x.products.len()).sum::<usize>();
        (name, terms(block), nodes(block), fixed, products)
    });
    assert_eq!(got, want);
}

/// Every output of the block, in its order.
fn names(block: &Block) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    for output in &block.outputs {
        if out.last() != Some(&output.name.as_str()) {
            out.push(&output.name);
        }
    }
    out
}

#[test]
fn the_outputs_are_the_classes() {
    let plan = committed().unwrap();
    let classes = Class::ALL.map(Class::name);
    assert_eq!(names(&plan.active), classes);
    assert_eq!(names(&plan.first_order), classes);
    assert_eq!(names(&plan.region_singles), ["ia"]);
    assert_eq!(names(&plan.heff), ["W0", "W1", "W2", "W3", "W4"]);
    let metric: BTreeSet<&str> = names(&plan.metric).into_iter().collect();
    let pairs = classes.map(|c| format!("{c},{c}"));
    let coupled = ["ia,Sir", "it,Si", "at,Sr"];
    let want: BTreeSet<&str> = pairs.iter().map(String::as_str).chain(coupled).collect();
    assert_eq!(metric, want);
}

/// The spaces a tensor's axes must have, `None` where any will do.
fn axes(tensor: Tensor) -> Vec<Option<&'static str>> {
    let amplitude = |spaces: &'static str| {
        (0..spaces.len())
            .map(|k| Some(&spaces[k..=k]))
            .collect::<Vec<_>>()
    };
    match tensor {
        Tensor::One => vec![],
        Tensor::H | Tensor::FActive => vec![None; 2],
        Tensor::G => vec![None; 4],
        Tensor::Gamma(rank) => vec![Some("a"); 2 * usize::from(rank)],
        // `operators.py`'s LABELS, letter by letter.
        Tensor::Amplitude(class) => amplitude(match class {
            Class::Ia => "cv",
            Class::It => "ca",
            Class::At => "va",
            Class::Sijrs => "ccvv",
            Class::Sijr => "ccva",
            Class::Srsi => "vvca",
            Class::Srs => "vvaa",
            Class::Sij => "ccaa",
            Class::Sir => "cvkaa",
            Class::Sr => "vaaa",
            Class::Si => "caaa",
        }),
    }
}

fn letter(label: Label) -> &'static str {
    match label {
        Label::Orbital(Space::Core, _) => "c",
        Label::Orbital(Space::Active, _) => "a",
        Label::Orbital(Space::Virtual, _) => "v",
        Label::Operator(_) => "k",
    }
}

#[test]
fn every_label_and_name_along_a_node_agrees() {
    let plan = committed().unwrap();
    let mut amplitudes: BTreeMap<&str, BTreeSet<Class>> = BTreeMap::new();
    for (name, block) in blocks(&plan) {
        for (place, node) in block.nodes.iter().enumerate() {
            let own: BTreeSet<Label> = node.labels.iter().copied().collect();
            assert_eq!(own.len(), node.labels.len(), "{name} {place}");
            let leaves = node.leaves.iter().map(|x| (x.tensor, &x.labels, None));
            let products = node.products.iter();
            let products = products.map(|x| (x.tensor, &x.labels, Some(x.node)));
            let mut fixed = true;
            for (tensor, labels, child) in leaves.chain(products) {
                let spaces: Vec<_> = labels.iter().map(|x| letter(*x)).collect();
                let want = axes(tensor);
                assert_eq!(spaces.len(), want.len(), "{name} {place}");
                for (got, want) in spaces.iter().zip(want) {
                    let fits = want.map_or(*got != "k", |want| *got == want);
                    assert!(fits, "{name} {place}: {tensor:?} at {labels:?}");
                }
                // What the factors give is the node's and nothing else open:
                // a label of the child is the node's or the tensor's.
                let mut given: BTreeSet<Label> = labels.iter().copied().collect();
                if let Some(child) = child {
                    assert!(child < place, "{name} {place}");
                    let child = &block.nodes[child];
                    let met = |x: &Label| own.contains(x) || labels.contains(x);
                    assert!(child.labels.iter().all(met), "{name} {place}");
                    given.extend(&child.labels);
                    fixed &= child.fixed;
                }
                assert!(own.is_subset(&given), "{name} {place}");
                if let Tensor::Amplitude(class) = tensor {
                    amplitudes.entry(name).or_default().insert(class);
                    fixed = false;
                }
            }
            assert_eq!(node.fixed, fixed, "{name} {place}");
        }
    }
    let every: BTreeSet<Class> = Class::ALL.into_iter().collect();
    assert_eq!(amplitudes["active"], every);
    let closed = [Class::Ia, Class::Sijrs].into();
    assert_eq!(amplitudes["region_singles"], closed);
    // H_eff's Sijrs terms have no active label, and are the closed shell's.
    let mut open = every;
    open.remove(&Class::Sijrs);
    assert_eq!(amplitudes["heff"], open);
    assert!(!amplitudes.contains_key("first_order") && !amplitudes.contains_key("metric"));
}

/// The field stands in for h in the closed-shell terms alone, so no active
/// label is ever on it; and the integrals come in the one order that asks for
/// the fewest blocks.
#[test]
fn the_field_and_the_integrals_blocks() {
    let plan = committed().unwrap();
    let mut seen: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for (_, block) in blocks(&plan) {
        for node in &block.nodes {
            let leaves = node.leaves.iter().map(|x| (x.tensor, &x.labels));
            let products = node.products.iter().map(|x| (x.tensor, &x.labels));
            for (tensor, labels) in leaves.chain(products) {
                let name = match tensor {
                    Tensor::H => "h",
                    Tensor::FActive => "f_active",
                    Tensor::G => "g",
                    _ => continue,
                };
                let spaces = labels.iter().map(|x| letter(*x)).collect();
                seen.entry(name).or_default().insert(spaces);
            }
        }
    }
    let set = |all: &str| all.split(' ').map(str::to_owned).collect();
    assert_eq!(seen["f_active"], set("cc cv vv"));
    assert_eq!(seen["h"], set("cc ca cv aa av vv"));
    let g = "cccc ccca cccv ccaa ccav ccvv caca cacv caaa caav cavv cvcv cvaa cvav cvvv \
             aaaa aaav aavv avav avvv vvvv";
    assert_eq!(seen["g"], set(g));
}

/// A file of one term, `2 h[i, r] t_ia[i, r]` in `heff`'s place, and
/// `2 h[i, r]` in the others'.
const SMALL: &str = r#"{"format":1,"nominal":[1,1,1],"blocks":{
"active":{"outputs":[["ia","c0v0",0]],"nodes":[["c0v0",1,[[2,"h","c0v0"]],[]]]},
"region_singles":{"outputs":[["ia","c0v0",0]],"nodes":[["c0v0",1,[[2,"h","c0v0"]],[]]]},
"first_order":{"outputs":[["Sir","c0v0k1a0a1",0]],"nodes":[["c0v0",1,[[2,"h","c0v0"]],[]]]},
"heff":{"outputs":[["W0","",1]],"nodes":[["c0v0",1,[[2,"h","c0v0"]],[]],["",0,[],[["t_ia","c0v0",0]]]]},
"metric":{"outputs":[["it,Si","c0a0c0a1a2a2",0]],"nodes":[["a0a1",1,[[1,"gamma1","a0a1"]],[]]]}}}"#;

fn packed(text: &str) -> Vec<u8> {
    let mut out = GzEncoder::new(Vec::new(), Compression::fast());
    out.write_all(text.as_bytes()).unwrap();
    out.finish().unwrap()
}

#[test]
fn a_file_that_does_not_agree_is_refused() {
    read(&packed(SMALL)).unwrap();
    assert!(read(SMALL.as_bytes()).is_err(), "not packed");
    let cases = [
        ("the format", r#""format":1"#, r#""format":2"#),
        ("nominal", "[1,1,1]", "[1,1]"),
        ("a block missing", r#""metric""#, r#""norm""#),
        ("no such class", "t_ia", "t_ai"),
        ("no such tensor", "gamma1", "gamma6"),
        ("a class's spaces", r#""t_ia","c0v0""#, r#""t_ia","v0c0""#),
        (
            "a density over the core",
            r#""a0a1",1,[[1,"gamma1","a0a1"#,
            r#""a0c1",1,[[1,"gamma1","a0c1"#,
        ),
        (
            "a tensor's rank",
            r#""h","c0v0"]],[]],["#,
            r#""h","c0v0c1v1"]],[]],["#,
        ),
        (
            "a leaf without a label",
            r#""gamma1","a0a1""#,
            r#""gamma1","a0a2""#,
        ),
        ("a node's label twice", r#"["a0a1",1,"#, r#"["a0a0",1,"#),
        ("a node of itself", r#""c0v0",0]]]]"#, r#""c0v0",1]]]]"#),
        (
            "an open label",
            r#"["t_ia","c0v0",0]"#,
            r#"["t_ia","c1v0",0]"#,
        ),
        (
            "a product lacking its node's",
            r#"["",0,[],"#,
            r#"["c1",0,[],"#,
        ),
        ("fixed with an amplitude", r#"["",0,"#, r#"["",1,"#),
        (
            "not fixed without one",
            r#""nodes":[["a0a1",1"#,
            r#""nodes":[["a0a1",0"#,
        ),
        ("no such node", r#"["W0","",1]"#, r#"["W0","",7]"#),
        (
            "a node never used",
            r#"["a0a1",1,[[1,"gamma1","a0a1"]],[]]"#,
            r#"["a0a1",1,[[1,"gamma1","a0a1"]],[]],["",1,[[1,"1",""]],[]]"#,
        ),
        ("no such output", "W0", "W5"),
        ("an output's spaces", "c0v0k1a0a1", "c0v0a1a0a1"),
        ("an output without a label", "c0a0c0a1a2a2", "c0a0c0a0a2a2"),
        ("an operator past 1", "k1", "k2"),
        ("half a label", "k1a0a1", "k1a0a"),
    ];
    for (what, from, to) in cases {
        let text = SMALL.replacen(from, to, 1);
        assert_ne!(text, SMALL, "{what}");
        assert!(read(&packed(&text)).is_err(), "{what}");
    }
}
