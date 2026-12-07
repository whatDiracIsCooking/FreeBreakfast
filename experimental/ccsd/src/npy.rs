//! The one `.npy` this reads: little-endian float64, version 1 to 3,
//! either order. Returns the shape and the data in C (row-major) order, a
//! Fortran-ordered file transposed on the way in.

use std::path::Path;

pub fn read(path: &Path) -> Result<(Vec<usize>, Vec<f64>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |why: &str| format!("{}: {why}", path.display());
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(bad("not a .npy"));
    }
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        v => return Err(bad(&format!("version {v}"))),
    };
    let header =
        std::str::from_utf8(&bytes[start..start + header_len]).map_err(|_| bad("header"))?;
    let field = |key: &str| -> Result<&str, String> {
        let at = header
            .find(&format!("'{key}'"))
            .ok_or_else(|| bad(&format!("no {key}")))?;
        let rest = header[at + key.len() + 2..].trim_start_matches([':', ' ']);
        Ok(rest)
    };
    if !field("descr")?.starts_with("'<f8'") {
        return Err(bad("not little-endian float64"));
    }
    let fortran = field("fortran_order")?.starts_with("True");
    let shape_text = field("shape")?;
    let shape_text = &shape_text[1..shape_text.find(')').ok_or_else(|| bad("shape"))?];
    let shape: Vec<usize> = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| bad("shape")))
        .collect::<Result<_, _>>()?;
    let n: usize = shape.iter().product();
    let body = &bytes[start + header_len..];
    if body.len() != 8 * n {
        return Err(bad(&format!("{} data bytes for {n} doubles", body.len())));
    }
    let data: Vec<f64> = body
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    if !fortran || shape.len() < 2 {
        return Ok((shape, data));
    }
    // Fortran order: the first index fastest. Lay it out row-major.
    let rank = shape.len();
    let mut c_order = vec![0.0; n];
    let mut idx = vec![0usize; rank];
    for &value in &data {
        let mut off = 0;
        for k in 0..rank {
            off = off * shape[k] + idx[k];
        }
        c_order[off] = value;
        for k in 0..rank {
            idx[k] += 1;
            if idx[k] < shape[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    Ok((shape, c_order))
}
