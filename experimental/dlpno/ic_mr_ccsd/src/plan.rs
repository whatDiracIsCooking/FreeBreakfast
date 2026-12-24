//! The generated equations as data, and their reader (#6313).
//!
//! `reference/plan.py` writes `experimental/ic_mr_ccsd`'s committed term
//! lists, split into five blocks and regrouped, to
//! `reference/data/plan.json.gz`, and [`committed`] reads it: no equation is
//! written in Rust. `notes/plan.md` is the format, the tensors and what each
//! block means.

use std::io::Read;

use fb_core::error_handling::{Error, Result};
use flate2::read::GzDecoder;
use serde_json::Value;

const FILE: &[u8] = include_bytes!("../reference/data/plan.json.gz");
const FORMAT: u64 = 1;
/// The highest rank of an active density matrix in the lists.
const MAX_RANK: u8 = 5;

/// One of the three orbital spaces.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Space {
    /// Doubly occupied in the reference: the LMOs.
    Core,
    /// The CAS's.
    Active,
    /// Empty in the reference.
    Virtual,
}

/// What stands on one axis of a tensor, a node or an output.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Label {
    /// An index over one space, told from the others of that space by its
    /// number. It means the same within one node and what the node names.
    Orbital(Space, u8),
    /// `Sir`'s operator, 0 or 1: one entry of the axis, not an index.
    Operator(u8),
}

/// The eleven classes of the cluster operator, in
/// `experimental/ic_mr_ccsd`'s order.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[allow(missing_docs, reason = "the names are the method's")]
pub enum Class {
    Ia,
    It,
    At,
    Sijrs,
    Sijr,
    Srsi,
    Srs,
    Sij,
    Sir,
    Sr,
    Si,
}

impl Class {
    /// Every class, in the order the equations list them.
    pub const ALL: [Self; 11] = [
        Self::Ia,
        Self::It,
        Self::At,
        Self::Sijrs,
        Self::Sijr,
        Self::Srsi,
        Self::Srs,
        Self::Sij,
        Self::Sir,
        Self::Sr,
        Self::Si,
    ];

    /// The class's name in the file and in the notes, `"Sijr"`.
    #[must_use]
    pub fn name(self) -> &'static str {
        self.described().0
    }

    /// The space of each axis of its amplitudes and its residual, `None` for
    /// `Sir`'s operator axis, of length 2.
    #[must_use]
    pub fn axes(self) -> Vec<Option<Space>> {
        self.described().1.chars().map(space).collect()
    }

    /// The class of that name.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.name() == name)
    }

    fn described(self) -> (&'static str, &'static str) {
        match self {
            Self::Ia => ("ia", "cv"),
            Self::It => ("it", "ca"),
            Self::At => ("at", "va"),
            Self::Sijrs => ("Sijrs", "ccvv"),
            Self::Sijr => ("Sijr", "ccva"),
            Self::Srsi => ("Srsi", "vvca"),
            Self::Srs => ("Srs", "vvaa"),
            Self::Sij => ("Sij", "ccaa"),
            Self::Sir => ("Sir", "cvkaa"),
            Self::Sr => ("Sr", "vaaa"),
            Self::Si => ("Si", "caaa"),
        }
    }
}

/// A tensor the equations are made from.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Tensor {
    /// The number 1, of no axes.
    One,
    /// The one-electron Hamiltonian, symmetric.
    H,
    /// What the closed-shell part has over `H` in its Fock matrix, symmetric.
    FActive,
    /// `(pq|rs)`, eight-fold symmetric.
    G,
    /// The active density matrix of this rank, 1 to 5: axes p1, q1, p2, …
    Gamma(u8),
    /// A class's amplitudes.
    Amplitude(Class),
}

impl Tensor {
    fn named(name: &str) -> Option<Self> {
        match name {
            "1" => Some(Self::One),
            "h" => Some(Self::H),
            "f_active" => Some(Self::FActive),
            "g" => Some(Self::G),
            _ => {
                if let Some(class) = name.strip_prefix("t_") {
                    return Class::named(class).map(Self::Amplitude);
                }
                let rank = name.strip_prefix("gamma")?.parse().ok()?;
                (1..=MAX_RANK).contains(&rank).then_some(Self::Gamma(rank))
            }
        }
    }

    /// Whether `labels` can stand on its axes: as many, each of the axis's
    /// space.
    #[must_use]
    pub fn takes(self, labels: &[Label]) -> bool {
        let any = |count: usize| {
            labels.len() == count && labels.iter().all(|x| matches!(x, Label::Orbital(..)))
        };
        match self {
            Self::One => any(0),
            Self::H | Self::FActive => any(2),
            Self::G => any(4),
            Self::Gamma(rank) => fit(&active_axes(rank), labels),
            Self::Amplitude(class) => fit(&class.axes(), labels),
        }
    }
}

/// `coefficient × tensor`, its labels that the node does not have summed.
#[derive(Clone, Debug, PartialEq)]
pub struct Leaf {
    /// The factor.
    pub coefficient: f64,
    /// What is added.
    pub tensor: Tensor,
    /// One a tensor's axis; one that comes twice is a diagonal.
    pub labels: Vec<Label>,
}

/// `tensor × node`, the labels that the node it is added to lacks summed.
#[derive(Clone, Debug, PartialEq)]
pub struct Product {
    /// The left factor.
    pub tensor: Tensor,
    /// One a tensor's axis; one that comes twice is a diagonal.
    pub labels: Vec<Label>,
    /// The right factor, a node earlier in the list.
    pub node: usize,
}

/// A sum of leaves and products over its labels.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// Its axes, all different, none an operator's.
    pub labels: Vec<Label>,
    /// No amplitude is anywhere in it: made once a CI vector.
    pub fixed: bool,
    /// The sum's single tensors.
    pub leaves: Vec<Leaf>,
    /// The sum's products.
    pub products: Vec<Product>,
}

/// One node added into a named array.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    /// The array: a class, `W0` to `W4`, or two classes and a comma.
    pub name: String,
    /// The array's axes. One that comes twice is a diagonal; over one the
    /// node lacks, the node's values are repeated.
    pub labels: Vec<Label>,
    /// The node added.
    pub node: usize,
}

/// One set of equations.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// What the block makes; outputs of one name are summed.
    pub outputs: Vec<Output>,
    /// Each after the ones it is made of. One can be in several products.
    pub nodes: Vec<Node>,
}

/// The generated equations (`notes/plan.md`, "The blocks").
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The core, active and virtual orbitals the grouping was chosen for.
    pub nominal: [usize; 3],
    /// The raw residual less the closed-shell one at `h + f_active`.
    pub active: Block,
    /// The closed-shell raw residual of `ia`.
    pub region_singles: Block,
    /// The raw residual at no amplitudes.
    pub first_order: Block,
    /// The effective Hamiltonian's coefficients, `W0` without the
    /// closed-shell scalar at `h + f_active`.
    pub heff: Block,
    /// The raw metric.
    pub metric: Block,
}

/// The committed equations.
///
/// # Errors
///
/// [`read`]'s, which a test holds the committed file free of.
pub fn committed() -> Result<Plan> {
    read(FILE)
}

/// The equations in a gzipped file of `reference/plan.py`'s, everything the
/// types' documentation says of them checked.
///
/// # Errors
///
/// The bytes are not such a file, or a node or an output is not consistent:
/// a tensor's name or its labels' spaces, a label that nothing gives, a node
/// that is not earlier in the list, is never used or is wrongly marked fixed.
pub fn read(packed: &[u8]) -> Result<Plan> {
    let mut text = String::new();
    GzDecoder::new(packed)
        .read_to_string(&mut text)
        .map_err(|e| Error::io(format!("the plan does not unpack: {e}")))?;
    let file: Value =
        serde_json::from_str(&text).map_err(|e| Error::io(format!("the plan: {e}")))?;
    if file["format"].as_u64() != Some(FORMAT) {
        return Err(wrong(&format!("the format is not {FORMAT}")));
    }
    let nominal = list(&file["nominal"])?
        .iter()
        .map(count)
        .collect::<Result<Vec<_>>>()?;
    let block =
        |name: &str| read_block(name, &file["blocks"][name]).map_err(|e| e.with_context(name));
    Ok(Plan {
        nominal: nominal
            .try_into()
            .map_err(|_| wrong("three nominal sizes"))?,
        active: block("active")?,
        region_singles: block("region_singles")?,
        first_order: block("first_order")?,
        heff: block("heff")?,
        metric: block("metric")?,
    })
}

fn read_block(name: &str, block: &Value) -> Result<Block> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut used = Vec::new();
    for (place, value) in list(&block["nodes"])?.iter().enumerate() {
        let node = read_node(value, &nodes).map_err(|e| e.with_context(format!("node {place}")))?;
        for product in &node.products {
            used[product.node] = true;
        }
        nodes.push(node);
        used.push(false);
    }
    let mut outputs = Vec::new();
    for value in list(&block["outputs"])? {
        let output = read_output(name, value, &nodes)?;
        used[output.node] = true;
        outputs.push(output);
    }
    match used.iter().position(|used| !used) {
        Some(place) => Err(wrong(&format!("node {place} is never used"))),
        None => Ok(Block { outputs, nodes }),
    }
}

/// `[labels, fixed, leaves, products]`, `earlier` the nodes before it.
fn read_node(value: &Value, earlier: &[Node]) -> Result<Node> {
    let [labels, fixed, leaves, products] = fields(value)?;
    let labels = read_labels(labels)?;
    let once = (1..labels.len()).all(|k| !labels[..k].contains(&labels[k]));
    if !once || labels.iter().any(|x| matches!(x, Label::Operator(_))) {
        return Err(wrong("its labels are not different indices"));
    }
    let leaves = list(leaves)?
        .iter()
        .map(|leaf| read_leaf(leaf, &labels))
        .collect::<Result<Vec<_>>>()?;
    let products = list(products)?
        .iter()
        .map(|product| read_product(product, &labels, earlier))
        .collect::<Result<Vec<_>>>()?;
    let made = |tensor| !matches!(tensor, Tensor::Amplitude(_));
    let without = leaves.iter().all(|x| made(x.tensor))
        && products
            .iter()
            .all(|x| made(x.tensor) && earlier[x.node].fixed);
    let fixed = count(fixed)? == 1;
    if fixed != without {
        return Err(wrong("it is wrongly marked fixed or not"));
    }
    Ok(Node {
        labels,
        fixed,
        leaves,
        products,
    })
}

/// `[coefficient, tensor, labels]` in a node over `out`.
fn read_leaf(value: &Value, out: &[Label]) -> Result<Leaf> {
    let [coefficient, tensor, labels] = fields(value)?;
    let coefficient = coefficient
        .as_f64()
        .ok_or_else(|| wrong("a coefficient is no number"))?;
    let (tensor, labels) = read_factor(tensor, labels)?;
    if !out.iter().all(|x| labels.contains(x)) {
        return Err(wrong("a leaf lacks a label of its node"));
    }
    Ok(Leaf {
        coefficient,
        tensor,
        labels,
    })
}

/// `[tensor, labels, node]` in a node over `out`.
fn read_product(value: &Value, out: &[Label], earlier: &[Node]) -> Result<Product> {
    let [tensor, labels, node] = fields(value)?;
    let (tensor, labels) = read_factor(tensor, labels)?;
    let node = count(node)?;
    let inner = earlier
        .get(node)
        .ok_or_else(|| wrong("a product's node is not an earlier one"))?;
    let given = |x| labels.contains(x) || inner.labels.contains(x);
    let met = |x| labels.contains(x) || out.contains(x);
    if !out.iter().all(given) || !inner.labels.iter().all(met) {
        return Err(wrong("a product's labels do not make its node's"));
    }
    Ok(Product {
        tensor,
        labels,
        node,
    })
}

/// `[name, labels, node]` of the block `block`.
fn read_output(block: &str, value: &Value, nodes: &[Node]) -> Result<Output> {
    let [name, labels, node] = fields(value)?;
    let (name, labels, node) = (text(name)?, read_labels(labels)?, count(node)?);
    let axes = output_axes(block, name)
        .ok_or_else(|| wrong(&format!("'{name}' is not one of its outputs")))?;
    let made = nodes
        .get(node)
        .ok_or_else(|| wrong(&format!("the output {name}: no node {node}")))?;
    if !fit(&axes, &labels) || !made.labels.iter().all(|x| labels.contains(x)) {
        return Err(wrong(&format!("the output {name}: its labels")));
    }
    Ok(Output {
        name: name.to_owned(),
        labels,
        node,
    })
}

/// The spaces of the axes of a block's output, if it can have one so named.
fn output_axes(block: &str, name: &str) -> Option<Vec<Option<Space>>> {
    match block {
        "heff" => {
            let rank = name.strip_prefix('W')?.parse().ok()?;
            (rank < MAX_RANK).then(|| active_axes(rank))
        }
        "metric" => {
            let (bra, ket) = name.split_once(',')?;
            Some([Class::named(bra)?.axes(), Class::named(ket)?.axes()].concat())
        }
        _ => Some(Class::named(name)?.axes()),
    }
}

fn active_axes(rank: u8) -> Vec<Option<Space>> {
    vec![Some(Space::Active); 2 * usize::from(rank)]
}

/// Whether each label is of its axis's space, or an operator where that is
/// `None`.
fn fit(axes: &[Option<Space>], labels: &[Label]) -> bool {
    axes.len() == labels.len()
        && axes.iter().zip(labels).all(|(axis, label)| match label {
            Label::Orbital(space, _) => *axis == Some(*space),
            Label::Operator(_) => axis.is_none(),
        })
}

fn read_factor(tensor: &Value, labels: &Value) -> Result<(Tensor, Vec<Label>)> {
    let (name, labels) = (text(tensor)?, read_labels(labels)?);
    let tensor = Tensor::named(name).ok_or_else(|| wrong(&format!("no tensor '{name}'")))?;
    if !tensor.takes(&labels) {
        return Err(wrong(&format!("{name} does not take its labels")));
    }
    Ok((tensor, labels))
}

/// Two characters a label: a space and a hexadecimal digit, or `k` and 0 or 1.
fn read_labels(value: &Value) -> Result<Vec<Label>> {
    let bytes = text(value)?.as_bytes();
    let label = |pair: &[u8]| {
        let [kind, digit] = pair else { return None };
        let number = u8::try_from(char::from(*digit).to_digit(16)?).ok()?;
        match space(char::from(*kind)) {
            Some(space) => Some(Label::Orbital(space, number)),
            None => (*kind == b'k' && number < 2).then_some(Label::Operator(number)),
        }
    };
    bytes
        .chunks(2)
        .map(label)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| wrong(&format!("the labels {value}")))
}

fn space(letter: char) -> Option<Space> {
    match letter {
        'c' => Some(Space::Core),
        'a' => Some(Space::Active),
        'v' => Some(Space::Virtual),
        _ => None,
    }
}

fn fields<const N: usize>(value: &Value) -> Result<[&Value; N]> {
    let items: Vec<&Value> = list(value)?.iter().collect();
    items
        .try_into()
        .map_err(|_| wrong(&format!("an entry of not {N} fields")))
}

fn list(value: &Value) -> Result<&Vec<Value>> {
    value.as_array().ok_or_else(|| wrong("a list is missing"))
}

fn text(value: &Value) -> Result<&str> {
    value.as_str().ok_or_else(|| wrong("a name is missing"))
}

fn count(value: &Value) -> Result<usize> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| wrong("a count is missing"))
}

fn wrong(what: &str) -> Error {
    Error::config(format!("the plan: {what}"))
}
