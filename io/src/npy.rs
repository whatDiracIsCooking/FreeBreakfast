//! `cpp-final:src/io/npy` (module `free_breakfast.io.npy`): NumPy's `.npy`
//! binary array format, both directions, for the slice the tree holds:
//! float64 (`'<f8'`), column-major.
//!
//! The format
//! (<https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html>):
//! the 6-byte magic `"\x93NUMPY"`, a 2-byte version, a little-endian header
//! length (2 bytes in version 1, 4 in versions 2 and 3), a Python-dict
//! header carrying `descr`, `fortran_order` and `shape`, then the raw
//! element bytes. The SAD stamps of `data/sad/` are such files, and a
//! product matrix is written as one, so a file written here loads with a
//! plain `np.load` and an `np.save`d float64 array of either layout reads
//! back here.
//!
//! | C++ (`free_breakfast`) | Here |
//! |---|---|
//! | `:shared`: `NpyArray` (`shape`, `data`) | [`NpyArray`], the same two fields |
//! | `:shared`: `element_count(shape)` | [`element_count`]`(shape)` |
//! | `:reader`: `parse_npy(string_view)` | [`parse_npy`]`(&[u8])` |
//! | `:reader`: `read_npy(path)` | [`read_npy`]`(path)` |
//! | nothing: the C++ reads a whole file | [`read_npy_shape`]`(path)`, a file's shape from its header alone |
//! | nothing: the C++ returns a new array | [`read_npy_into`]`(path, shape, out)`, a file of a known shape into a buffer already held |
//! | nothing | [`read_npy_lower_into`]`(path, n, out)`, a square file's lower triangle packed row by row into a buffer already held (a step's pinned staging), no square copy held |
//! | nothing | [`read_npy_c_into`]`(path, shape, out)` and [`write_npy_c`]`(path, shape, data)`, the pair for a row-major array (`b.npy`): a buffer in C order, read into and written as it is |
//! | nothing | the private `header_bounds` and `header_fields`, the header's checks, which [`parse_npy`], [`read_npy_shape`] and the readers into a buffer share, the last through `open_payload`; `read_into`, `header_of` and `write_payload`, each pair's body |
//! | `:writer`: `npy_header(shape)`, a `std::string` | [`npy_header`]`(shape)`, a `Vec<u8>` |
//! | `:writer`: `npy_to_bytes(array)`, a `std::string` | [`npy_to_bytes`]`(array)`, a `Vec<u8>` |
//! | `:writer`: `write_npy(path, array)` | [`write_npy`]`(path, shape, data)`, the data borrowed, so a CPU node writes a row of its view in place, under a temporary name then renamed |
//! | `:format`: `kMagic` | the private `MAGIC` |
//! | the reader's and writer's private helpers (`read_le`, `value_start`, `quoted_value`, `bool_value`, `shape_value`, `c_to_fortran_order`, `format_shape`, `layouts_differ`) | the private functions of those names here |
//! | the `static_assert`s of a little-endian IEEE-754 host, which the C++ `memcpy` relies on | nothing: [`f64::from_le_bytes`] and [`f64::to_le_bytes`] are right on any host, and keep every bit, a NaN's payload included |
//! | `io/base`'s `read_file` / `write_file`, which `read_npy` / `write_npy` go through | [`std::fs::read`] / a buffered [`std::fs::File`], a failure an [`ErrorKind::Io`] error naming the path |
//!
//! **The reader** accepts versions 1.0 through 3.0 and both layouts: a
//! Fortran-order payload is taken as is, a C-order one is reordered into
//! column-major. Every refusal of a document is an [`ErrorKind::Io`] error,
//! as in the C++: a bad magic, a version outside 1 to 3, a truncated header
//! length or header, a `descr` that is not quoted or not `'<f8'`, a
//! `fortran_order` that is not `True` / `False`, a missing or unterminated
//! shape tuple or an entry of it that is not a non-negative integer, and a
//! payload whose length the shape disagrees with. One is not: a shape whose
//! element count (or byte count) overflows `usize` is
//! [`ErrorKind::InvalidConfig`], as `element_count`'s is in the C++.
//!
//! **The writer** always emits version 1.0 with NumPy's own canonical
//! header, padded with spaces and a newline so the payload begins on a
//! 64-byte boundary, then the column-major payload as is.
//! `'fortran_order'` is `True` only where the C and Fortran layouts differ,
//! as `np.save` writes it, so for every ordinary shape the bytes are
//! `np.save(path, np.asfortranarray(a))`'s. A shape the data disagrees
//! with, or whose element count overflows, or whose header outgrows the
//! 16-bit length field, is [`ErrorKind::InvalidConfig`]: a malformed array,
//! not a file problem.
//!
//! **The header is text only where it is searched.** The C++ reads it as a
//! `string_view` of raw bytes; here it is decoded with
//! [`String::from_utf8_lossy`], which leaves every ASCII byte in place, so
//! the keys and values found, and the documents accepted, are the same.

use std::io::{Read, Write};
use std::path::Path;

use contracts::debug_ensures;
use fb_core::error_handling::{Error, Result, Status};

#[cfg(doc)]
use fb_core::error_handling::ErrorKind;

/// The 6-byte magic that opens every `.npy` file: `kMagic`.
const MAGIC: &[u8; 6] = b"\x93NUMPY";

/// The bytes of one element, `sizeof(double)`.
const ELEMENT_BYTES: usize = std::mem::size_of::<f64>();

/// An n-dimensional float64 array in Fortran (column-major) order:
/// `NpyArray`.
///
/// `shape` carries the dimensions exactly as the header spells them: `[]`
/// is a NumPy scalar (one element), `[n]` a vector, `[rows, cols]` a
/// matrix. `data` holds the elements flattened in Fortran order, the first
/// axis fastest, so a matrix's element (i, j) sits at `data[i + j * rows]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NpyArray {
    /// The dimensions, as the header spells them.
    pub shape: Vec<usize>,
    /// The elements, first axis fastest.
    pub data: Vec<f64>,
}

/// The number of elements `shape` describes: the product of its
/// dimensions, the empty shape (a NumPy scalar) counting one:
/// `element_count`.
///
/// An overflowing product is an [`ErrorKind::InvalidConfig`] error: such a
/// shape cannot describe a real in-memory array.
pub fn element_count(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |count, &dim| {
        count
            .checked_mul(dim)
            .ok_or_else(|| Error::config("NPY shape element count overflows"))
    })
}

/// The little-endian unsigned integer of `nbytes` bytes at `offset`:
/// `read_le`.
fn read_le(bytes: &[u8], offset: usize, nbytes: usize) -> u64 {
    bytes[offset..offset + nbytes]
        .iter()
        .rev()
        .fold(0, |value, &byte| (value << 8) | u64::from(byte))
}

/// Where the header-dict value after `'key'` starts, spaces after the colon
/// skipped, or `None` with no such key, colon or value: `value_start`.
fn value_start(header: &str, key: &str) -> Option<usize> {
    let key_pos = header.find(&format!("'{key}'"))?;
    let mut pos = key_pos + header[key_pos..].find(':')? + 1;
    let bytes = header.as_bytes();
    while pos < bytes.len() && bytes[pos] == b' ' {
        pos += 1;
    }
    (pos < bytes.len()).then_some(pos)
}

/// The quoted string value of `key` (`descr`'s `<f8`): `quoted_value`.
fn quoted_value<'h>(header: &'h str, key: &str) -> Result<&'h str> {
    let start = value_start(header, key)
        .filter(|&start| header.as_bytes()[start] == b'\'')
        .ok_or_else(|| Error::io(format!("NPY header has no quoted '{key}'")))?;
    let close = header[start + 1..]
        .find('\'')
        .ok_or_else(|| Error::io(format!("NPY header '{key}' quote is unterminated")))?;
    Ok(&header[start + 1..start + 1 + close])
}

/// The `True` / `False` value of `key` (`fortran_order`): `bool_value`.
fn bool_value(header: &str, key: &str) -> Result<bool> {
    match value_start(header, key).map(|start| &header[start..]) {
        Some(value) if value.starts_with("True") => Ok(true),
        Some(value) if value.starts_with("False") => Ok(false),
        _ => Err(Error::io(format!("NPY header has no boolean '{key}'"))),
    }
}

/// The shape tuple: `()` is `[]`, `(5,)` is `[5]`, `(2, 3)` is `[2, 3]`:
/// `shape_value`.
///
/// An entry is the run of ASCII digits where it starts, as `from_chars`
/// reads it, so `(2x)` is refused at the `x`; a run past `usize` is refused
/// too.
fn shape_value(header: &str) -> Result<Vec<usize>> {
    let bytes = header.as_bytes();
    let start = value_start(header, "shape")
        .filter(|&start| bytes[start] == b'(')
        .ok_or_else(|| Error::io("NPY header has no shape tuple"))?;
    let close = start
        + header[start..]
            .find(')')
            .ok_or_else(|| Error::io("NPY header shape tuple is unterminated"))?;
    let mut shape = Vec::new();
    let mut pos = start + 1;
    while pos < close {
        while pos < close && matches!(bytes[pos], b' ' | b',') {
            pos += 1;
        }
        if pos == close {
            break;
        }
        let digits = bytes[pos..close]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        let dim = header[pos..pos + digits]
            .parse::<usize>()
            .map_err(|_| Error::io("NPY header shape entry is not a non-negative integer"))?;
        shape.push(dim);
        pos += digits;
    }
    Ok(shape)
}

/// A C-order payload of `shape`, reordered into Fortran order:
/// `c_to_fortran_order`.
///
/// Walks the output in Fortran order with an odometer over the
/// multi-index, first axis fastest, carrying the matching C-order offset
/// along with it.
fn c_to_fortran_order(c_order: &[f64], shape: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; c_order.len()];
    if out.is_empty() {
        return out;
    }
    let mut c_stride = vec![1_usize; shape.len()];
    for k in (1..shape.len()).rev() {
        c_stride[k - 1] = c_stride[k] * shape[k];
    }
    let mut index = vec![0_usize; shape.len()];
    let mut c_offset = 0;
    for element in &mut out {
        *element = c_order[c_offset];
        for k in 0..shape.len() {
            c_offset += c_stride[k];
            index[k] += 1;
            if index[k] < shape[k] {
                break;
            }
            c_offset -= c_stride[k] * shape[k];
            index[k] = 0;
        }
    }
    out
}

/// Where the header dict of a document opening with `npy_bytes` starts and
/// where its payload does: the magic, the version and the length field
/// checked, the payload's offset not yet checked against the bytes held.
#[debug_ensures(
    ret.as_ref().ok().is_none_or(|&(dict, payload)| MAGIC.len() + 4 <= dict && dict <= payload),
    "the dict starts past the magic, the version and the length field, and no later than the payload"
)]
fn header_bounds(npy_bytes: &[u8]) -> Result<(usize, usize)> {
    if npy_bytes.len() < 8 || &npy_bytes[..6] != MAGIC {
        return Err(Error::io("not an NPY file: bad magic"));
    }
    let major = npy_bytes[6];
    if !(1..=3).contains(&major) {
        return Err(Error::io(format!("unsupported NPY format version {major}")));
    }
    let len_bytes = if major == 1 { 2 } else { 4 };
    if npy_bytes.len() < 8 + len_bytes {
        return Err(Error::io("truncated NPY header length"));
    }
    let header_len = read_le(npy_bytes, 8, len_bytes);
    let data_offset = usize::try_from(header_len)
        .ok()
        .and_then(|header_len| (8 + len_bytes).checked_add(header_len))
        .ok_or_else(|| Error::io("truncated NPY header"))?;
    Ok((8 + len_bytes, data_offset))
}

/// The header dict's `fortran_order` and `shape`, its `descr` checked to
/// be `'<f8'`, and the shape's element and byte counts checked not to
/// overflow; returns the payload's byte count too.
fn header_fields(header: &[u8]) -> Result<(bool, Vec<usize>, usize)> {
    let header = String::from_utf8_lossy(header);
    let descr = quoted_value(&header, "descr")?;
    if descr != "<f8" {
        return Err(Error::io(format!(
            "unsupported NPY dtype '{descr}' (only '<f8')"
        )));
    }
    let fortran = bool_value(&header, "fortran_order")?;
    let shape = shape_value(&header)?;
    let bytes = element_count(&shape)?
        .checked_mul(ELEMENT_BYTES)
        .ok_or_else(|| Error::config("NPY shape element count overflows"))?;
    Ok((fortran, shape, bytes))
}

/// Parse a `.npy` document from its bytes: `parse_npy`.
///
/// Every refusal is an [`ErrorKind::Io`] error but an overflowing shape's,
/// [`ErrorKind::InvalidConfig`]; the module doc lists them.
pub fn parse_npy(npy_bytes: &[u8]) -> Result<NpyArray> {
    let (header_start, data_offset) = header_bounds(npy_bytes)?;
    if data_offset > npy_bytes.len() {
        return Err(Error::io("truncated NPY header"));
    }
    let (fortran, shape, expected) = header_fields(&npy_bytes[header_start..data_offset])?;
    let payload = &npy_bytes[data_offset..];
    if payload.len() != expected {
        return Err(Error::io(format!(
            "NPY payload is {} bytes but the shape needs {expected}",
            payload.len()
        )));
    }

    let data: Vec<f64> = payload
        .as_chunks::<ELEMENT_BYTES>()
        .0
        .iter()
        .map(|&chunk| f64::from_le_bytes(chunk))
        .collect();
    let data = if fortran {
        data
    } else {
        c_to_fortran_order(&data, &shape)
    };
    Ok(NpyArray { shape, data })
}

/// Read the `.npy` file at `path` through [`parse_npy`]: `read_npy`. A file
/// that cannot be read is an [`ErrorKind::Io`] error naming it.
pub fn read_npy(path: &Path) -> Result<NpyArray> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::io(format!("cannot open '{}': {e}", path.display())))?;
    parse_npy(&bytes)
}

/// The shape of the `.npy` file at `path`, read from its header alone: the
/// payload is neither read nor checked against it, so a file this accepts
/// [`read_npy`] can still refuse for its length. For a check before the
/// data is wanted, as a planner makes one.
///
/// The header's refusals are [`parse_npy`]'s, of the same kinds; every one,
/// and a file that cannot be read, names `path`.
pub fn read_npy_shape(path: &Path) -> Result<Vec<usize>> {
    let named = |mut e: Error| {
        e.message = format!("'{}': {}", path.display(), e.message);
        e
    };
    let cannot = |e: std::io::Error| Error::io(format!("cannot open '{}': {e}", path.display()));
    let mut file = std::fs::File::open(path).map_err(cannot)?;
    // The magic, the version and the longest length field.
    let mut bytes = Vec::new();
    (&mut file)
        .take(12)
        .read_to_end(&mut bytes)
        .map_err(cannot)?;
    let (header_start, data_offset) = header_bounds(&bytes).map_err(named)?;
    if data_offset > bytes.len() {
        let rest = (data_offset - bytes.len()) as u64;
        file.take(rest).read_to_end(&mut bytes).map_err(cannot)?;
    }
    if data_offset > bytes.len() {
        return Err(named(Error::io("truncated NPY header")));
    }
    let (_, shape, _) = header_fields(&bytes[header_start..data_offset]).map_err(named)?;
    Ok(shape)
}

/// Read the `.npy` file at `path`, an array of `shape`, into `out`, in
/// Fortran order: [`read_npy`] with no array of its own, for a reader
/// whose buffer is already held (a step's pinned staging). The payload is
/// streamed through a small stack buffer, a C-order one placed element by
/// element at its column-major offset.
///
/// The header's refusals are [`parse_npy`]'s, of the same kinds, and a
/// file whose shape is not `shape`, or whose payload is shorter than it,
/// is refused too: each names `path`, a shape refused as
/// [`ErrorKind::InvalidConfig`]. A `shape` that disagrees with
/// `out.len()` is [`ErrorKind::InvalidConfig`], as [`write_npy`]'s is.
pub fn read_npy_into(path: &Path, shape: &[usize], out: &mut [f64]) -> Status {
    read_into(path, shape, out, true)
}

/// [`read_npy_into`] into `out` in C order, the last axis fastest: a
/// C-order payload is copied as it is, a Fortran-order one placed element
/// by element at its row-major offset. The pair of [`write_npy_c`], for
/// an array whose home is row-major (B's slab, `b.npy`). The same
/// refusals.
pub fn read_npy_c_into(path: &Path, shape: &[usize], out: &mut [f64]) -> Status {
    read_into(path, shape, out, false)
}

/// Read the `.npy` file at `path`, a square array of order `n`, into
/// `out` as its packed lower triangle: element (p, q), `q <= p`, at
/// `p (p + 1) / 2 + q`, row by row, the layout a step's pinned staging
/// takes. The payload is streamed through a small stack buffer in the
/// header's order, C or Fortran, each lower element placed as it passes
/// and the upper ones skipped, so no square copy is held. For a load into
/// the buffer the build fills (`docs/step_files.md`, "Loading").
///
/// [`read_npy_into`]'s refusals, of the same kinds, against the shape
/// `[n, n]`; an `out` that is not `n (n + 1) / 2` long is
/// [`ErrorKind::InvalidConfig`].
pub fn read_npy_lower_into(path: &Path, n: usize, out: &mut [f64]) -> Status {
    let len = n
        .checked_add(1)
        .and_then(|m| m.checked_mul(n))
        .ok_or_else(|| Error::config("NPY shape element count overflows"))?
        / 2;
    if len != out.len() {
        return Err(Error::config(format!(
            "the lower triangle of order {n} is {len} elements but the buffer holds {}",
            out.len()
        )));
    }
    let shape = [n, n];
    let (mut file, file_fortran) = open_payload(path, &shape)?;
    let count = n * n;
    // (row, col) of the element read, the file's fastest axis stepped.
    let (mut row, mut col) = (0, 0);
    let mut chunk = [0_u8; 4096];
    let mut read = 0;
    while read < count {
        let take = (count - read).min(chunk.len() / ELEMENT_BYTES);
        let bytes = &mut chunk[..take * ELEMENT_BYTES];
        file.read_exact(bytes).map_err(|_| short(path, count))?;
        for &element in bytes.as_chunks::<ELEMENT_BYTES>().0 {
            if col <= row {
                out[row * (row + 1) / 2 + col] = f64::from_le_bytes(element);
            }
            let (fast, slow) = if file_fortran {
                (&mut row, &mut col)
            } else {
                (&mut col, &mut row)
            };
            *fast += 1;
            if *fast == n {
                *fast = 0;
                *slow += 1;
            }
        }
        read += take;
    }
    Ok(())
}

/// `e` with its message prefixed by `path`.
fn named(path: &Path, mut e: Error) -> Error {
    e.message = format!("'{}': {}", path.display(), e.message);
    e
}

/// The refusal of a payload of `path` shorter than its `count` elements.
fn short(path: &Path, count: usize) -> Error {
    named(
        path,
        Error::io(format!(
            "NPY payload is shorter than the shape's {count} elements"
        )),
    )
}

/// The file at `path` opened at its payload, its header checked and its
/// shape `shape`, and whether the payload is in Fortran order: the
/// readers into a buffer share it. Their header refusals, each naming
/// `path`.
fn open_payload(path: &Path, shape: &[usize]) -> Result<(std::fs::File, bool)> {
    let cannot = |e: std::io::Error| Error::io(format!("cannot read '{}': {e}", path.display()));
    let mut file = std::fs::File::open(path).map_err(cannot)?;
    // The magic, the version and the longest length field, then the rest
    // of the dict, which NumPy pads to 64 bytes: a few lines at most.
    let mut header = Vec::new();
    (&mut file)
        .take(12)
        .read_to_end(&mut header)
        .map_err(cannot)?;
    let (header_start, data_offset) = header_bounds(&header).map_err(|e| named(path, e))?;
    if data_offset > header.len() {
        let rest = (data_offset - header.len()) as u64;
        (&mut file)
            .take(rest)
            .read_to_end(&mut header)
            .map_err(cannot)?;
    }
    if data_offset > header.len() {
        return Err(named(path, Error::io("truncated NPY header")));
    }
    let (file_fortran, file_shape, _) =
        header_fields(&header[header_start..data_offset]).map_err(|e| named(path, e))?;
    if file_shape != shape {
        return Err(named(
            path,
            Error::config(format!(
                "the array is {}, not {}",
                format_shape(&file_shape),
                format_shape(shape)
            )),
        ));
    }
    Ok((file, file_fortran))
}

/// [`read_npy_into`]'s body, into `out` in Fortran order when `fortran`,
/// else in C order.
fn read_into(path: &Path, shape: &[usize], out: &mut [f64], fortran: bool) -> Status {
    let count = element_count(shape)?;
    if count != out.len() {
        return Err(Error::config(format!(
            "NPY shape {} describes {count} elements but the buffer holds {}",
            format_shape(shape),
            out.len()
        )));
    }
    let (mut file, file_fortran) = open_payload(path, shape)?;
    // The payload walks its own order's fastest axis first (C the last,
    // Fortran the first): an odometer over the multi-index carries the
    // element's offset in `out`'s order.
    let reorder = file_fortran != fortran && layouts_differ(shape);
    let n = shape.len();
    let mut stride = vec![1_usize; n];
    if fortran {
        for k in 1..n {
            stride[k] = stride[k - 1] * shape[k - 1];
        }
    } else {
        for k in (0..n.saturating_sub(1)).rev() {
            stride[k] = stride[k + 1] * shape[k + 1];
        }
    }
    let walk: Vec<usize> = if file_fortran {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    let mut index = vec![0_usize; n];
    let mut offset = 0;
    let mut chunk = [0_u8; 4096];
    let mut filled = 0;
    while filled < count {
        let take = (count - filled).min(chunk.len() / ELEMENT_BYTES);
        let bytes = &mut chunk[..take * ELEMENT_BYTES];
        file.read_exact(bytes).map_err(|_| short(path, count))?;
        for &element in bytes.as_chunks::<ELEMENT_BYTES>().0 {
            let value = f64::from_le_bytes(element);
            if !reorder {
                out[filled] = value;
            } else {
                out[offset] = value;
                for &k in &walk {
                    offset += stride[k];
                    index[k] += 1;
                    if index[k] < shape[k] {
                        break;
                    }
                    offset -= stride[k] * shape[k];
                    index[k] = 0;
                }
            }
            filled += 1;
        }
    }
    Ok(())
}

/// A shape as the header spells it, `()`, `(5,)` or `(2, 3)`:
/// `format_shape`. The one-dimensional trailing comma and the `", "`
/// separator are NumPy's tuple repr, byte for byte.
fn format_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_owned(),
        [n] => format!("({n},)"),
        _ => {
            let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", dims.join(", "))
        }
    }
}

/// Whether the C and Fortran layouts of `shape` differ: only when the array
/// is non-empty and at least two axes are longer than one:
/// `layouts_differ`. `np.save` writes `'fortran_order': True` only then.
fn layouts_differ(shape: &[usize]) -> bool {
    !shape.contains(&0) && shape.iter().filter(|&&dim| dim > 1).count() > 1
}

/// The `.npy` header for a float64 array of `shape`: magic, version, length
/// field and the padded dict, ending where the payload begins, on a
/// multiple of 64 bytes: `npy_header`. [`npy_to_bytes`] is this followed by
/// the payload, so a writer that streams the payload emits the same file.
///
/// An overflowing element count, or a header past the 16-bit length field,
/// is an [`ErrorKind::InvalidConfig`] error.
pub fn npy_header(shape: &[usize]) -> Result<Vec<u8>> {
    header_of(shape, layouts_differ(shape))
}

/// [`npy_header`]'s body, its dict's `fortran_order` given: a C-order
/// writer's is always `False`.
fn header_of(shape: &[usize], fortran: bool) -> Result<Vec<u8>> {
    element_count(shape)?;

    // The canonical dict, then space padding so magic + version + length
    // field + header is a multiple of 64, the final byte a newline.
    let dict = format!(
        "{{'descr': '<f8', 'fortran_order': {}, 'shape': {}, }}",
        if fortran { "True" } else { "False" },
        format_shape(shape)
    );
    let unpadded = MAGIC.len() + 2 + 2 + dict.len() + 1;
    let padded = unpadded.next_multiple_of(64);
    let header_len = u16::try_from(padded - (MAGIC.len() + 2 + 2))
        .map_err(|_| Error::config("NPY header does not fit format version 1.0"))?;

    let mut out = Vec::with_capacity(padded);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]); // format version 1.0
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.resize(padded - 1, b' ');
    out.push(b'\n');
    Ok(out)
}

/// Serialize `array` to `.npy` bytes: `npy_to_bytes`.
///
/// A shape whose element count disagrees with `data.len()`, or overflows,
/// is an [`ErrorKind::InvalidConfig`] error naming the shape.
pub fn npy_to_bytes(array: &NpyArray) -> Result<Vec<u8>> {
    let fortran = layouts_differ(&array.shape);
    let mut out = checked_header(&array.shape, array.data.len(), fortran)?;
    out.reserve(array.data.len() * ELEMENT_BYTES);
    for value in &array.data {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

/// [`header_of`] for `shape` and `fortran`, once `shape` is checked to
/// describe `len` elements: an [`ErrorKind::InvalidConfig`] error naming
/// the shape when it does not.
fn checked_header(shape: &[usize], len: usize, fortran: bool) -> Result<Vec<u8>> {
    let count = element_count(shape)?;
    if count != len {
        return Err(Error::config(format!(
            "NPY shape {} describes {count} elements but data has {len}",
            format_shape(shape)
        )));
    }
    header_of(shape, fortran)
}

/// Write `data`, an array of `shape` in Fortran order, to `path` as a
/// `.npy` file: `write_npy`, the bytes [`npy_to_bytes`] would form. The
/// data is borrowed, so a CPU node writes a row of its view with no copy
/// of it. The shape is checked against the data and the header formed
/// first, so a malformed array leaves no file; the payload is then
/// written through a buffer under a temporary name beside `path`,
/// `<name>.tmp`, then renamed over `path`, so `path` never names a
/// half-written file; there is no fsync (`docs/step_files.md`,
/// "Writing"). A file that cannot be written is an [`ErrorKind::Io`]
/// error naming it, and leaves `path` as it was.
pub fn write_npy(path: &Path, shape: &[usize], data: &[f64]) -> Status {
    write_payload(path, shape, data, layouts_differ(shape))
}

/// [`write_npy`] of `data` in C order, the last axis fastest, its header
/// `'fortran_order': False`: the bytes `np.save(path, a)` writes for a
/// C-contiguous `a`. For an array whose home is row-major (B's slab,
/// `b.npy`), written as it is with no reordering; [`read_npy_c_into`]
/// reads it back. The same refusals, and the same temporary name.
pub fn write_npy_c(path: &Path, shape: &[usize], data: &[f64]) -> Status {
    write_payload(path, shape, data, false)
}

/// [`write_npy`]'s body: `data` as it is, under a header whose
/// `fortran_order` is `fortran`.
fn write_payload(path: &Path, shape: &[usize], data: &[f64], fortran: bool) -> Status {
    let header = checked_header(shape, data.len(), fortran)?;
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = Path::new(&temporary);
    let io = |e: std::io::Error| Error::io(format!("cannot write '{}': {e}", path.display()));
    let mut out = std::io::BufWriter::new(std::fs::File::create(temporary).map_err(io)?);
    out.write_all(&header).map_err(io)?;
    for value in data {
        out.write_all(&value.to_le_bytes()).map_err(io)?;
    }
    out.flush().map_err(io)?;
    drop(out);
    std::fs::rename(temporary, path).map_err(io)
}
