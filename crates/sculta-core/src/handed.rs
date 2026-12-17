//! Left-handed, Y-up output (`--handed left`) for the `.obj`, `.stl` and `.glb` writers, as
//! Direct3D-style renderers expect it. The writers are untouched: their bytes are mirrored here.
//!
//! Sculta models are right-handed and Z-up with counter-clockwise front faces. The left-handed
//! point for model `(x, y, z)` is `(x, z, y)`:
//!
//! - `.obj` and `.stl` hold model coordinates, so Y and Z are swapped.
//! - `.glb` already holds right-handed Y-up `(x, z, -y)`, so Z is negated.
//!
//! Either way the result is a mirror image, and a mirror turns every triangle over. The index
//! order is therefore reversed too, which leaves front faces clockwise on a left-handed screen:
//! what Direct3D 9 draws under its default `D3DCULL_CCW`. Tangent `w` changes sign with the mirror.
//! glTF UVs are already V-down, as Direct3D samples them; an `.obj` `vt` line gets `v = 1 - v`.

/// Coordinate system of exported `.obj`, `.stl` and `.glb` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Handedness {
    /// Each writer's own right-handed output (the default).
    #[default]
    Right,
    /// Left-handed Y-up with clockwise front faces.
    Left,
}

impl Handedness {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "right" | "rh" => Ok(Self::Right),
            "left" | "lh" => Ok(Self::Left),
            other => Err(format!("unknown handedness '{other}' (expected right|left)")),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Right => "right",
            Self::Left => "left",
        }
    }

    /// True when `ext` is a format this option changes (`obj`, `stl`, `glb`).
    pub fn applies_to(ext: &str) -> bool {
        matches!(
            ext.trim_start_matches('.').to_ascii_lowercase().as_str(),
            "obj" | "stl" | "glb"
        )
    }

    /// Convert bytes a writer produced for `ext`. Right-handed output and other formats pass through.
    pub fn apply(self, ext: &str, bytes: Vec<u8>) -> Result<Vec<u8>, String> {
        if self == Self::Right {
            return Ok(bytes);
        }
        match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "obj" => Ok(obj_to_left_handed(&bytes)),
            "stl" => stl_to_left_handed(bytes),
            "glb" => glb_to_left_handed(&bytes),
            _ => Ok(bytes),
        }
    }
}

/// Mirror Wavefront OBJ text: swap Y/Z on `v` and `vn`, flip V on `vt`, reverse each face.
/// Coordinates are moved as text, so no digit changes.
pub fn obj_to_left_handed(obj: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(obj);
    let mut out = String::with_capacity(text.len() + 64);
    for line in text.lines() {
        let mut tok = line.split_whitespace();
        let head = tok.next().unwrap_or("");
        let rest: Vec<&str> = tok.collect();
        match head {
            "v" | "vn" if rest.len() >= 3 => {
                out.push_str(head);
                for t in [rest[0], rest[2], rest[1]].iter().chain(&rest[3..]) {
                    out.push(' ');
                    out.push_str(t);
                }
            }
            "vt" if rest.len() >= 2 => match rest[1].parse::<f64>() {
                Ok(v) => {
                    out.push_str(&format!("vt {} {:.6}", rest[0], 1.0 - v));
                    for t in &rest[2..] {
                        out.push(' ');
                        out.push_str(t);
                    }
                }
                Err(_) => out.push_str(line),
            },
            "f" if rest.len() >= 3 => {
                // Keep the first corner, walk the others backwards.
                out.push_str("f ");
                out.push_str(rest[0]);
                for t in rest[1..].iter().rev() {
                    out.push(' ');
                    out.push_str(t);
                }
            }
            _ => out.push_str(line),
        }
        out.push('\n');
    }
    out.into_bytes()
}

/// Mirror a binary STL: swap Y/Z on each facet normal and vertex, and reverse the vertex order.
pub fn stl_to_left_handed(mut stl: Vec<u8>) -> Result<Vec<u8>, String> {
    if stl.len() < 84 {
        return Err("not a binary STL file".into());
    }
    let count = u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]]) as usize;
    if count.checked_mul(50).and_then(|n| n.checked_add(84)) != Some(stl.len()) {
        return Err("binary STL length does not match its triangle count".into());
    }
    for tri in stl[84..].chunks_exact_mut(50) {
        for vec in tri[..48].chunks_exact_mut(12) {
            let (y, z) = vec[4..].split_at_mut(4);
            y.swap_with_slice(z);
        }
        // Layout: normal, a, b, c. Swap b and c.
        let (b, c) = tri[24..48].split_at_mut(12);
        b.swap_with_slice(c);
    }
    Ok(stl)
}

/// Where an accessor's elements live in the binary chunk.
struct Span {
    start: usize,
    stride: usize,
    count: usize,
    component: u64,
}

fn accessor_span(root: &serde_json::Value, acc: u64, elem_len: usize, bin_len: usize) -> Result<Span, String> {
    let a = &root["accessors"][acc as usize];
    let bv = a["bufferView"]
        .as_u64()
        .map(|i| &root["bufferViews"][i as usize])
        .ok_or_else(|| format!("glTF accessor {acc} has no bufferView"))?;
    let count = a["count"].as_u64().unwrap_or(0) as usize;
    let stride = bv["byteStride"].as_u64().map_or(elem_len, |s| s as usize);
    let start = (bv["byteOffset"].as_u64().unwrap_or(0) + a["byteOffset"].as_u64().unwrap_or(0)) as usize;
    let end = match count {
        0 => start,
        n => start + (n - 1) * stride + elem_len,
    };
    if stride < elem_len || end > bin_len {
        return Err(format!("glTF accessor {acc} does not fit its buffer"));
    }
    Ok(Span { start, stride, count, component: a["componentType"].as_u64().unwrap_or(0) })
}

/// Flip the sign of the f32 components `which` of every element of a float accessor.
fn negate_components(
    root: &serde_json::Value,
    bin: &mut [u8],
    acc: u64,
    width: usize,
    which: &[usize],
) -> Result<(), String> {
    let span = accessor_span(root, acc, width * 4, bin.len())?;
    if span.component != 5126 {
        return Err(format!("glTF accessor {acc} is not 32-bit float; cannot mirror it"));
    }
    for i in 0..span.count {
        for &c in which {
            // Little-endian f32: the sign is the top bit of the last byte.
            bin[span.start + i * span.stride + c * 4 + 3] ^= 0x80;
        }
    }
    Ok(())
}

/// Swap the second and third index of every triangle.
fn reverse_triangles(root: &serde_json::Value, bin: &mut [u8], acc: u64) -> Result<(), String> {
    let size = match root["accessors"][acc as usize]["componentType"].as_u64() {
        Some(5121) => 1,
        Some(5123) => 2,
        Some(5125) => 4,
        other => return Err(format!("glTF index accessor {acc} has component type {other:?}")),
    };
    let span = accessor_span(root, acc, size, bin.len())?;
    for t in 0..span.count / 3 {
        let b = span.start + (t * 3 + 1) * span.stride;
        let c = b + span.stride;
        for k in 0..size {
            bin.swap(b + k, c + k);
        }
    }
    Ok(())
}

fn negate_json_number(v: &mut serde_json::Value) {
    if let Some(x) = v.as_f64() {
        *v = serde_json::json!(if x == 0.0 { 0.0 } else { -x });
    }
}

/// Mirror the vectors of a decal anchor (`origin`, `right`, `up`, `normal`).
fn mirror_decal(decal: &mut serde_json::Value) {
    for key in ["origin", "right", "up", "normal"] {
        if let Some(z) = decal.get_mut(key).and_then(|v| v.get_mut(2)) {
            negate_json_number(z);
        }
    }
}

/// Mirror a Y-up `.glb` across its XY plane (negate Z) and reverse its triangles: vertex
/// positions, normals and tangents, node and instance transforms, and decal anchors.
/// `asset.extras.sculta_handedness` is set to `"left"`; glTF itself is defined as right-handed,
/// so a glTF viewer shows such a file mirrored.
pub fn glb_to_left_handed(glb: &[u8]) -> Result<Vec<u8>, String> {
    if glb.len() < 20 || &glb[0..4] != b"glTF" || &glb[16..20] != b"JSON" {
        return Err("not a binary glTF file".into());
    }
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let json_end = 20usize
        .checked_add(json_len)
        .filter(|e| *e <= glb.len())
        .ok_or("truncated glTF JSON chunk")?;
    let mut root: serde_json::Value =
        serde_json::from_slice(&glb[20..json_end]).map_err(|e| format!("glTF JSON: {e}"))?;
    if root["asset"]["extras"]["sculta_yup"] == serde_json::json!(false) {
        return Err("left-handed export needs a Y-up glTF".into());
    }
    if root["asset"]["extras"]["sculta_handedness"] == "left" {
        return Ok(glb.to_vec());
    }
    let mut bin: Vec<u8> = match glb.get(json_end..json_end + 8) {
        Some(head) if &head[4..8] == b"BIN\0" => {
            let len = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
            glb.get(json_end + 8..json_end + 8 + len)
                .ok_or("truncated glTF binary chunk")?
                .to_vec()
        }
        _ => Vec::new(),
    };

    // An accessor can be shared (deduplicated meshes); mirror each one once.
    let mut vec3 = std::collections::BTreeSet::new();
    let mut tangents = std::collections::BTreeSet::new();
    let mut rotations = std::collections::BTreeSet::new();
    let mut indices = std::collections::BTreeSet::new();
    for prim in root["meshes"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|m| m["primitives"].as_array().into_iter().flatten())
    {
        if prim["mode"].as_u64().unwrap_or(4) != 4 {
            return Err("left-handed export supports triangle primitives only".into());
        }
        vec3.extend(["POSITION", "NORMAL"].iter().filter_map(|k| prim["attributes"][*k].as_u64()));
        tangents.extend(prim["attributes"]["TANGENT"].as_u64());
        match prim["indices"].as_u64() {
            Some(i) => indices.insert(i),
            None => return Err("left-handed export needs indexed triangles".into()),
        };
    }
    for node in root["nodes"].as_array().into_iter().flatten() {
        let inst = &node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
        vec3.extend(inst["TRANSLATION"].as_u64());
        rotations.extend(inst["ROTATION"].as_u64());
    }
    for &acc in &vec3 {
        negate_components(&root, &mut bin, acc, 3, &[2])?;
    }
    for &acc in &tangents {
        negate_components(&root, &mut bin, acc, 4, &[2, 3])?;
    }
    // A rotation about axis `a` becomes one about the mirrored axis, turning the other way.
    for &acc in &rotations {
        negate_components(&root, &mut bin, acc, 4, &[0, 1])?;
    }
    for &acc in &indices {
        reverse_triangles(&root, &mut bin, acc)?;
    }
    for acc in vec3 {
        let a = &mut root["accessors"][acc as usize];
        if let (Some(lo), Some(hi)) = (a["min"][2].as_f64(), a["max"][2].as_f64()) {
            a["min"][2] = serde_json::json!(if hi == 0.0 { 0.0 } else { -hi });
            a["max"][2] = serde_json::json!(if lo == 0.0 { 0.0 } else { -lo });
        }
    }

    for node in root["nodes"].as_array_mut().into_iter().flatten() {
        if let Some(z) = node.get_mut("translation").and_then(|t| t.get_mut(2)) {
            negate_json_number(z);
        }
        if let Some(q) = node.get_mut("rotation").and_then(|q| q.as_array_mut()) {
            q.iter_mut().take(2).for_each(negate_json_number);
        }
        if let Some(m) = node.get_mut("matrix").and_then(|m| m.as_array_mut()) {
            // Column-major S * M * S with S = diag(1, 1, -1, 1).
            for (i, v) in m.iter_mut().enumerate() {
                if (i / 4 == 2) != (i % 4 == 2) {
                    negate_json_number(v);
                }
            }
        }
        if let Some(list) = node
            .get_mut("extras")
            .and_then(|e| e.get_mut("sculta"))
            .and_then(|s| s.get_mut("decal_anchors"))
            .and_then(|d| d.as_array_mut())
        {
            list.iter_mut().for_each(mirror_decal);
        }
    }
    if let Some(list) = root["asset"]["extras"]
        .get_mut("sculta_decals")
        .and_then(|d| d.as_array_mut())
    {
        list.iter_mut().for_each(mirror_decal);
    }
    if !root["asset"]["extras"].is_object() {
        root["asset"]["extras"] = serde_json::json!({});
    }
    root["asset"]["extras"]["sculta_handedness"] = serde_json::json!("left");

    let mut json = serde_json::to_vec(&root).map_err(|e| format!("glTF JSON: {e}"))?;
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let bin_chunk = if bin.is_empty() { 0 } else { 8 + bin.len() };
    let total = 20 + json.len() + bin_chunk;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&glb[0..8]);
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    if !bin.is_empty() {
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glb_from_json(json: &serde_json::Value) -> Vec<u8> {
        let mut body = serde_json::to_vec(json).unwrap();
        while body.len() % 4 != 0 {
            body.push(b' ');
        }
        let mut out = b"glTF".to_vec();
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((20 + body.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&body);
        out
    }

    fn glb_json(glb: &[u8]) -> serde_json::Value {
        let len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        serde_json::from_slice(&glb[20..20 + len]).unwrap()
    }

    #[test]
    fn parses_names_and_leaves_right_handed_bytes_alone() {
        assert_eq!(Handedness::parse(" Left "), Ok(Handedness::Left));
        assert_eq!(Handedness::parse("right"), Ok(Handedness::Right));
        assert!(Handedness::parse("up").unwrap_err().contains("right|left"));
        assert_eq!(Handedness::default(), Handedness::Right);
        assert!(Handedness::applies_to(".GLB") && !Handedness::applies_to("step"));
        let bytes = b"not a mesh".to_vec();
        assert_eq!(Handedness::Right.apply("stl", bytes.clone()), Ok(bytes.clone()));
        assert_eq!(Handedness::Left.apply("step", bytes.clone()), Ok(bytes.clone()));
        assert!(Handedness::Left.apply("stl", bytes.clone()).is_err());
        assert!(Handedness::Left.apply("glb", bytes).is_err());
    }

    #[test]
    fn obj_lines_are_mirrored_as_text() {
        let obj = b"# c\no part\nv 1.000000 2.000000 3.000000\nvn 0 0 1\nvt 0.25 0.75\nf 1/1/1 2/2/2 3/3/3 4/4/4\n";
        let left = String::from_utf8(obj_to_left_handed(obj)).unwrap();
        assert_eq!(
            left,
            "# c\no part\nv 1.000000 3.000000 2.000000\nvn 0 1 0\nvt 0.25 0.250000\nf 1/1/1 4/4/4 3/3/3 2/2/2\n"
        );
    }

    #[test]
    fn stl_triangle_is_mirrored_and_turned_over() {
        let mut stl = vec![0u8; 80];
        stl.extend_from_slice(&1u32.to_le_bytes());
        for v in [[0.0f32, 0.0, 1.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]] {
            v.iter().for_each(|x| stl.extend_from_slice(&x.to_le_bytes()));
        }
        stl.extend_from_slice(&0u16.to_le_bytes());
        let left = stl_to_left_handed(stl).unwrap();
        let floats: Vec<f32> = left[84..132]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(floats, [0.0, 1.0, 0.0, 1.0, 3.0, 2.0, 7.0, 9.0, 8.0, 4.0, 6.0, 5.0]);
    }

    #[test]
    fn glb_node_transforms_are_mirrored_once() {
        // A quarter turn about +Y, and a matrix that moves by (1, 2, 3).
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let glb = glb_from_json(&serde_json::json!({
            "asset": {"version": "2.0", "extras": {"sculta_yup": true}},
            "nodes": [
                {"name": "a", "translation": [1.0, 2.0, 3.0], "rotation": [0.0, h, 0.0, h]},
                {"name": "b", "matrix": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 1.0]}
            ]
        }));
        let left = glb_to_left_handed(&glb).unwrap();
        let json = glb_json(&left);
        assert_eq!(json["asset"]["extras"]["sculta_handedness"], "left");
        assert_eq!(json["nodes"][0]["translation"], serde_json::json!([1.0, 2.0, -3.0]));
        // The mirror keeps the Y axis and reverses the turn.
        assert_eq!(json["nodes"][0]["rotation"], serde_json::json!([0.0, -h, 0.0, h]));
        assert_eq!(
            json["nodes"][1]["matrix"],
            serde_json::json!([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, -3.0, 1.0])
        );
        // A file that is already left-handed is not mirrored back.
        assert_eq!(glb_to_left_handed(&left).unwrap(), left);

        let zup = glb_from_json(&serde_json::json!({"asset": {"version": "2.0", "extras": {"sculta_yup": false}}}));
        assert!(glb_to_left_handed(&zup).unwrap_err().contains("Y-up"));
    }
}
