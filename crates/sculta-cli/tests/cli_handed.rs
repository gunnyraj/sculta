//! `--handed left` on `sculta eval`: left-handed Y-up `.obj` / `.stl` / `.glb` with clockwise
//! front faces, and unchanged right-handed output without the flag.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

type V3 = [f64; 3];

const CUBE: &str = "cube = box(2, 2, 2)\n";
/// A 4 x 2 x 1 plate with a 1 x 1 x 3 tower in its +X +Y corner: no mirror symmetry maps it onto
/// itself, so a wrong axis or a missing mirror shows up in the coordinates.
const BRACKET: &str = "bracket = box(4, 2, 1, z0=0) | add(box(1, 1, 3, z0=0), at=[(1.5, 0.5, 0)])\n";
const BRACKET_VOLUME: f64 = 10.0;

fn run_sculta(args: &[&str], stdin_data: &str) -> (i32, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta binary");
    // On a usage error sculta exits before it reads the script, and the write then meets a closed pipe.
    if let Err(e) = child.stdin.as_mut().expect("test setup").write_all(stdin_data.as_bytes()) {
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe, "{e}");
    }
    let out = child.wait_with_output().expect("test setup");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn tmp(tag: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sculta_cli_handed_{tag}_{}.{ext}", std::process::id()))
}

/// Export `script` as `ext`, right-handed when `handed` is `None`.
fn export(script: &str, ext: &str, handed: Option<&str>, extra: &[&str]) -> Vec<u8> {
    // Tests run in parallel: every export gets its own file.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let serial = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let out = tmp(&format!("{}_{serial}", handed.unwrap_or("default")), ext);
    let mut args = vec!["eval", "--strict"];
    args.extend_from_slice(extra);
    if let Some(h) = handed {
        args.extend_from_slice(&["--handed", h]);
    }
    args.extend_from_slice(&["--out", out.to_str().unwrap(), "-"]);
    let (code, err) = run_sculta(&args, script);
    assert_eq!(code, 0, "{err}");
    let bytes = std::fs::read(&out).expect("exported file");
    let _ = std::fs::remove_file(&out);
    bytes
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}
fn swap_yz(p: V3) -> V3 {
    [p[0], p[2], p[1]]
}

/// Triangles with the normal the file stores for them.
struct Tris {
    tris: Vec<[V3; 3]>,
    normals: Vec<Option<V3>>,
    /// The file's own faces with their stored normal, when they are polygons (`.obj`): a fan
    /// cut from a concave face has triangles that turn the other way, so winding is read here.
    polygons: Vec<(Vec<V3>, V3)>,
}

impl Tris {
    fn bbox(&self) -> (V3, V3) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in self.tris.iter().flatten() {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }

    /// Volume from the stored vertex order with the plain cross-product formula. It is positive
    /// when `(b - a) x (c - a)` points out of the solid: the rule a right-handed counter-clockwise
    /// mesh and a left-handed clockwise mesh both follow.
    fn signed_volume(&self) -> f64 {
        self.tris.iter().map(|[a, b, c]| dot(*a, cross(*b, *c)) / 6.0).sum()
    }

    /// Look at the model from `eye` and count the triangles that face the camera (by the stored
    /// normal, else by the cross product) as (clockwise, counter-clockwise) on screen.
    /// `left_handed` picks the view basis of `D3DXMatrixLookAtLH` or of `gluLookAt`.
    fn screen_winding(&self, eye: V3, left_handed: bool) -> (usize, usize) {
        let up = [0.0, 1.0, 0.0];
        let (lo, hi) = self.bbox();
        let at = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
        let forward = unit(sub(at, eye));
        // Left-handed: x = up x z with z forward. Right-handed: x = up x z with z backward.
        let zaxis = if left_handed { forward } else { [-forward[0], -forward[1], -forward[2]] };
        let xaxis = unit(cross(up, zaxis));
        let yaxis = cross(zaxis, xaxis);
        let project = |p: V3| -> [f64; 2] {
            let d = sub(p, eye);
            let depth = dot(d, forward);
            [dot(d, xaxis) / depth, dot(d, yaxis) / depth]
        };
        let (mut cw, mut ccw) = (0, 0);
        let faces: Vec<(Vec<V3>, V3)> = if self.polygons.is_empty() {
            self.tris
                .iter()
                .zip(&self.normals)
                .map(|(t, n)| (t.to_vec(), n.unwrap_or_else(|| cross(sub(t[1], t[0]), sub(t[2], t[0])))))
                .collect()
        } else {
            self.polygons.clone()
        };
        for (outline, n) in &faces {
            if dot(*n, sub(eye, outline[0])) <= 1e-9 {
                continue; // faces away from the camera
            }
            let q: Vec<[f64; 2]> = outline.iter().map(|p| project(*p)).collect();
            let area: f64 = (0..q.len())
                .map(|i| {
                    let (a, b) = (q[i], q[(i + 1) % q.len()]);
                    a[0] * b[1] - b[0] * a[1]
                })
                .sum();
            if area < 0.0 {
                cw += 1;
            } else {
                ccw += 1;
            }
        }
        (cw, ccw)
    }
}

/// The `v`, `vt` and `vn` lines of an OBJ file and its faces as `(v, vt, vn)` corner indices.
struct Obj {
    v: Vec<V3>,
    vt: Vec<[f64; 2]>,
    vn: Vec<V3>,
    faces: Vec<Vec<(usize, Option<usize>, usize)>>,
}

impl Obj {
    fn parse(bytes: &[u8]) -> Self {
        let text = std::str::from_utf8(bytes).expect("utf-8 obj");
        let mut obj = Obj { v: Vec::new(), vt: Vec::new(), vn: Vec::new(), faces: Vec::new() };
        for line in text.lines() {
            let mut tok = line.split_whitespace();
            let head = tok.next();
            let nums = |tok: std::str::SplitWhitespace| -> Vec<f64> {
                tok.map(|t| t.parse().expect("number")).collect()
            };
            match head {
                Some("v") => {
                    let c = nums(tok);
                    obj.v.push([c[0], c[1], c[2]]);
                }
                Some("vn") => {
                    let c = nums(tok);
                    obj.vn.push([c[0], c[1], c[2]]);
                }
                Some("vt") => {
                    let c = nums(tok);
                    obj.vt.push([c[0], c[1]]);
                }
                Some("f") => obj.faces.push(
                    tok.map(|t| {
                        let part: Vec<&str> = t.split('/').collect();
                        assert_eq!(part.len(), 3, "face corner '{t}' must be v/vt/vn or v//vn");
                        let index = |s: &str| s.parse::<usize>().expect("index") - 1;
                        (index(part[0]), (!part[1].is_empty()).then(|| index(part[1])), index(part[2]))
                    })
                    .collect(),
                ),
                _ => {}
            }
        }
        obj
    }

    /// A triangle fan of every face, each triangle with the sum of its corner normals.
    fn tris(&self) -> Tris {
        let mut out = Tris { tris: Vec::new(), normals: Vec::new(), polygons: Vec::new() };
        for f in &self.faces {
            let n: V3 = std::array::from_fn(|i| f.iter().map(|(_, _, vn)| self.vn[*vn][i]).sum());
            out.polygons.push((f.iter().map(|(v, _, _)| self.v[*v]).collect(), n));
            for k in 1..f.len() - 1 {
                let c = [f[0], f[k], f[k + 1]];
                out.tris.push(c.map(|(v, _, _)| self.v[v]));
                let n: V3 = std::array::from_fn(|i| c.iter().map(|(_, _, vn)| self.vn[*vn][i]).sum());
                out.normals.push(Some(n));
            }
        }
        out
    }
}

fn parse_obj(bytes: &[u8]) -> Tris {
    Obj::parse(bytes).tris()
}

fn parse_stl(bytes: &[u8]) -> Tris {
    let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), 84 + count * 50);
    let vec3 = |o: usize| -> V3 {
        std::array::from_fn(|k| f32::from_le_bytes(bytes[o + k * 4..o + k * 4 + 4].try_into().unwrap()) as f64)
    };
    let mut out = Tris { tris: Vec::new(), normals: Vec::new(), polygons: Vec::new() };
    for t in 0..count {
        let o = 84 + t * 50;
        out.normals.push(Some(vec3(o)));
        out.tris.push([vec3(o + 12), vec3(o + 24), vec3(o + 36)]);
    }
    out
}

struct Glb {
    json: serde_json::Value,
    bin: Vec<u8>,
}

impl Glb {
    fn parse(bytes: &[u8]) -> Self {
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json = serde_json::from_slice(&bytes[20..20 + json_len]).expect("glTF JSON");
        let bin_at = 20 + json_len;
        let bin_len = u32::from_le_bytes(bytes[bin_at..bin_at + 4].try_into().unwrap()) as usize;
        Self { json, bin: bytes[bin_at + 8..bin_at + 8 + bin_len].to_vec() }
    }

    fn floats(&self, acc: &serde_json::Value, width: usize) -> Vec<Vec<f64>> {
        let a = &self.json["accessors"][acc.as_u64().expect("accessor") as usize];
        assert_eq!(a["componentType"], 5126);
        let view = &self.json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        (0..a["count"].as_u64().unwrap() as usize)
            .map(|i| {
                (0..width)
                    .map(|k| {
                        let o = start + (i * width + k) * 4;
                        f32::from_le_bytes(self.bin[o..o + 4].try_into().unwrap()) as f64
                    })
                    .collect()
            })
            .collect()
    }

    fn indices(&self, acc: &serde_json::Value) -> Vec<usize> {
        let a = &self.json["accessors"][acc.as_u64().expect("index accessor") as usize];
        let view = &self.json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let size = if a["componentType"] == 5123 { 2 } else { 4 };
        (0..a["count"].as_u64().unwrap() as usize)
            .map(|i| {
                let o = start + i * size;
                if size == 2 {
                    u16::from_le_bytes(self.bin[o..o + 2].try_into().unwrap()) as usize
                } else {
                    u32::from_le_bytes(self.bin[o..o + 4].try_into().unwrap()) as usize
                }
            })
            .collect()
    }

    fn prim(&self) -> &serde_json::Value {
        &self.json["meshes"][0]["primitives"][0]
    }

    /// Triangles of every primitive of mesh 0, each with the mean of its vertex normals.
    fn tris(&self) -> Tris {
        let mut out = Tris { tris: Vec::new(), normals: Vec::new(), polygons: Vec::new() };
        for prim in self.json["meshes"][0]["primitives"].as_array().unwrap() {
            let pos = self.floats(&prim["attributes"]["POSITION"], 3);
            let nrm = self.floats(&prim["attributes"]["NORMAL"], 3);
            let v = |list: &Vec<Vec<f64>>, i: usize| -> V3 { [list[i][0], list[i][1], list[i][2]] };
            for t in self.indices(&prim["indices"]).chunks(3) {
                out.tris.push([v(&pos, t[0]), v(&pos, t[1]), v(&pos, t[2])]);
                let n: V3 = std::array::from_fn(|k| nrm[t[0]][k] + nrm[t[1]][k] + nrm[t[2]][k]);
                out.normals.push(Some(n));
            }
        }
        out
    }
}

fn parse(ext: &str, bytes: &[u8]) -> Tris {
    match ext {
        "obj" => parse_obj(bytes),
        "stl" => parse_stl(bytes),
        _ => Glb::parse(bytes).tris(),
    }
}

fn assert_close(a: V3, b: V3, what: &str) {
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() < 1e-5, "{what}: {a:?} != {b:?}");
    }
}

/// Camera positions around the model, none of them edge-on to a bracket face.
const EYES: [V3; 4] = [[9.0, 7.0, 11.0], [-8.0, 6.0, -10.0], [7.0, -9.0, -6.0], [-10.0, -5.0, 8.0]];

#[test]
fn default_output_is_right_handed_with_counter_clockwise_front_faces() {
    // `.obj` and `.stl` keep model coordinates (Z-up); `.glb` is Y-up, (x, y, z) -> (x, z, -y).
    for (ext, lo, hi) in [
        ("obj", [-2.0, -1.0, 0.0], [2.0, 1.0, 3.0]),
        ("stl", [-2.0, -1.0, 0.0], [2.0, 1.0, 3.0]),
        ("glb", [-2.0, 0.0, -1.0], [2.0, 3.0, 1.0]),
    ] {
        let mesh = parse(ext, &export(BRACKET, ext, None, &[]));
        let (got_lo, got_hi) = mesh.bbox();
        assert_close(got_lo, lo, ext);
        assert_close(got_hi, hi, ext);
        assert!((mesh.signed_volume() - BRACKET_VOLUME).abs() < 1e-4, "{ext}: {}", mesh.signed_volume());
        for eye in EYES {
            let (cw, ccw) = mesh.screen_winding(eye, false);
            assert!(ccw > 0 && cw == 0, "{ext} from {eye:?}: cw={cw} ccw={ccw}");
        }
    }
    // An explicit `--handed right` is the same bytes.
    for ext in ["obj", "stl", "glb"] {
        assert_eq!(export(CUBE, ext, None, &[]), export(CUBE, ext, Some("right"), &[]), "{ext}");
    }
}

#[test]
fn left_handed_output_is_y_up_with_clockwise_front_faces() {
    for script in [CUBE, BRACKET] {
        for ext in ["obj", "stl", "glb"] {
            let right = parse(ext, &export(script, ext, None, &[]));
            let left = parse(ext, &export(script, ext, Some("left"), &[]));
            assert_eq!(left.tris.len(), right.tris.len(), "{ext}");

            // Same triangles, mirrored, with the second and third corner exchanged. (`.obj` faces
            // are polygons, so the fan this test cuts them into starts from another edge: compare
            // the triangles as a set.)
            let mirror = |p: V3| if ext == "glb" { [p[0], p[1], -p[2]] } else { swap_yz(p) };
            let key = |tri: [V3; 3], n: Option<V3>| -> Vec<i64> {
                // Start each triangle at its smallest corner, keeping the turning direction.
                let q = |p: V3| p.map(|x| (x * 1e4).round() as i64);
                let c = tri.map(q);
                let first = (0..3).min_by_key(|&i| c[i]).unwrap();
                let mut out: Vec<i64> = (0..3).flat_map(|i| c[(first + i) % 3]).collect();
                out.extend(n.map(|n| q(unit(n))).into_iter().flatten());
                out
            };
            let mut got: Vec<Vec<i64>> =
                left.tris.iter().zip(&left.normals).map(|(t, n)| key(*t, *n)).collect();
            let mut want: Vec<Vec<i64>> = right
                .tris
                .iter()
                .zip(&right.normals)
                .map(|(t, n)| key([mirror(t[0]), mirror(t[2]), mirror(t[1])], n.map(mirror)))
                .collect();
            got.sort();
            want.sort();
            assert_eq!(got, want, "{ext}");

            // Stored normals still point out of the solid, and the vertex order agrees with them.
            assert!(left.signed_volume() > 0.0, "{ext}: {}", left.signed_volume());
            assert!((left.signed_volume() - right.signed_volume()).abs() < 1e-4, "{ext}");

            // Seen through a left-handed camera every front face is clockwise (Direct3D's default
            // `D3DCULL_CCW` keeps it); the right-handed file is counter-clockwise in its own camera.
            for eye in EYES {
                let (cw, ccw) = left.screen_winding(eye, true);
                assert!(cw > 0 && ccw == 0, "{ext} left from {eye:?}: cw={cw} ccw={ccw}");
            }
        }
    }
}

#[test]
fn left_handed_formats_agree_on_where_the_model_is() {
    // Model (x, y, z) lands on (x, z, y) in all three formats: up is +Y, and the tower that stands
    // in the model's +X +Y corner stands in the +X +Z corner.
    for ext in ["obj", "stl", "glb"] {
        let left = parse(ext, &export(BRACKET, ext, Some("left"), &[]));
        let (lo, hi) = left.bbox();
        assert_close(lo, [-2.0, 0.0, -1.0], ext);
        assert_close(hi, [2.0, 3.0, 1.0], ext);
        let tower: Vec<V3> = left.tris.iter().flatten().copied().filter(|p| p[1] > 2.5).collect();
        assert!(!tower.is_empty(), "{ext}");
        for p in tower {
            assert!((1.0 - 1e-5..=2.0 + 1e-5).contains(&p[0]), "{ext}: {p:?}");
            assert!((-1e-5..=1.0 + 1e-5).contains(&p[2]), "{ext}: {p:?}");
        }
    }
}

#[test]
fn left_handed_glb_mirrors_tangents_and_keeps_uvs() {
    let script = "cube = box(2, 2, 2) | unwrap()\n";
    let right = Glb::parse(&export(script, "glb", None, &[]));
    let left = Glb::parse(&export(script, "glb", Some("left"), &[]));
    assert_eq!(left.json["asset"]["extras"]["sculta_handedness"], "left");
    assert!(right.json["asset"]["extras"].get("sculta_handedness").is_none());

    let attr = |g: &Glb, name: &str, width: usize| g.floats(&g.prim()["attributes"][name], width);
    // glTF UVs are V-down already, as Direct3D samples them: they do not change.
    assert_eq!(attr(&left, "TEXCOORD_0", 2), attr(&right, "TEXCOORD_0", 2));

    let (nr, tr) = (attr(&right, "NORMAL", 3), attr(&right, "TANGENT", 4));
    let (nl, tl) = (attr(&left, "NORMAL", 3), attr(&left, "TANGENT", 4));
    assert!(!tr.is_empty() && tr.len() == tl.len());
    for i in 0..tr.len() {
        assert_close([tl[i][0], tl[i][1], tl[i][2]], [tr[i][0], tr[i][1], -tr[i][2]], "tangent");
        assert_eq!(tl[i][3], -tr[i][3], "tangent w");
        // The bitangent a shader derives, cross(n, t) * w, is the mirror image of the original.
        let bitangent = |n: &[f64], t: &[f64]| -> V3 {
            let b = cross([n[0], n[1], n[2]], [t[0], t[1], t[2]]);
            [b[0] * t[3], b[1] * t[3], b[2] * t[3]]
        };
        let (bl, br) = (bitangent(&nl[i], &tl[i]), bitangent(&nr[i], &tr[i]));
        assert_close(bl, [br[0], br[1], -br[2]], "bitangent");
    }

    // The POSITION bounds follow the mirror.
    let bounds = |g: &Glb, key: &str| g.json["accessors"][g.prim()["attributes"]["POSITION"].as_u64().unwrap() as usize][key].clone();
    assert_eq!(bounds(&left, "min")[2].as_f64().unwrap(), -bounds(&right, "max")[2].as_f64().unwrap());
    assert_eq!(bounds(&left, "max")[2].as_f64().unwrap(), -bounds(&right, "min")[2].as_f64().unwrap());
}

#[test]
fn left_handed_scene_glb_mirrors_node_placement() {
    let script = "base = box(4, 2, 1, z0=0)\npin = cyl(0.25, 2, z0=1) | move(1, 0.5, 0)\n";
    let node = |bytes: &[u8]| -> serde_json::Value {
        let glb = Glb::parse(bytes);
        let nodes = glb.json["nodes"].as_array().unwrap().clone();
        nodes.into_iter().find(|n| n["name"] == "pin").expect("pin node")
    };
    let flags = ["--scene", "--pivot", "base"];
    let right = node(&export(script, "glb", None, &flags));
    let left = node(&export(script, "glb", Some("left"), &flags));
    // Model (1, 0.5, 1) is (1, 1, -0.5) in right-handed Y-up and (1, 1, 0.5) in left-handed Y-up.
    assert_eq!(right["translation"], serde_json::json!([1.0, 1.0, -0.5]));
    assert_eq!(left["translation"], serde_json::json!([1.0, 1.0, 0.5]));

    // Multi-object `.obj` and merged `.stl` scenes are mirrored too.
    for ext in ["obj", "stl"] {
        let mesh = parse(ext, &export(script, ext, Some("left"), &["--scene"]));
        let (lo, hi) = mesh.bbox();
        assert_close(lo, [-2.0, 0.0, -1.0], ext);
        assert_close(hi, [2.0, 3.0, 1.0], ext);
        assert!(mesh.signed_volume() > 0.0, "{ext}");
    }
}

#[test]
fn handed_flag_rejects_bad_values_and_notes_formats_it_does_not_change() {
    for args in [&["eval", "--handed", "sideways", "-"][..], &["eval", "--handed"][..]] {
        let (code, err) = run_sculta(args, CUBE);
        assert_eq!(code, 2, "{args:?}: {err}");
        assert!(err.contains("handed"), "{err}");
    }
    let step = tmp("note", "step");
    let (code, err) = run_sculta(&["eval", "--handed", "left", "--out", step.to_str().unwrap(), "-"], CUBE);
    let _ = std::fs::remove_file(&step);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("--handed left applies to .obj, .stl and .glb"), "{err}");
}

#[test]
fn obj_carries_normals_always_and_uvs_after_unwrap() {
    // Without UVs: `v//vn` corners, no `vt` lines, six flat normals for a cube.
    let plain = Obj::parse(&export(CUBE, "obj", None, &[]));
    assert!(plain.vt.is_empty());
    assert_eq!(plain.vn.len(), 6);
    assert!(plain.faces.iter().flatten().all(|(_, vt, _)| vt.is_none()));

    let script = "cube = box(2, 2, 2) | unwrap()\n";
    let right = Obj::parse(&export(script, "obj", None, &[]));
    let left = Obj::parse(&export(script, "obj", Some("left"), &[]));
    assert!(!right.vt.is_empty());
    assert!(right.faces.iter().flatten().all(|(_, vt, _)| vt.is_some()));
    for uv in &right.vt {
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]), "{uv:?}");
    }

    // Left-handed: the same lines in the same order, with Y/Z swapped on `v` and `vn` and
    // `v = 1 - v` on `vt` (OBJ is V-up, Direct3D samples V-down).
    assert_eq!((left.v.len(), left.vt.len(), left.vn.len()), (right.v.len(), right.vt.len(), right.vn.len()));
    for (l, r) in left.v.iter().zip(&right.v).chain(left.vn.iter().zip(&right.vn)) {
        assert_close(*l, swap_yz(*r), "obj v/vn");
    }
    for (l, r) in left.vt.iter().zip(&right.vt) {
        assert!((l[0] - r[0]).abs() < 1e-6 && (l[1] - (1.0 - r[1])).abs() < 1e-6, "{l:?} vs {r:?}");
    }
    // Each face keeps its first corner and walks the rest backwards, `v/vt/vn` staying together.
    for (l, r) in left.faces.iter().zip(&right.faces) {
        let mut turned = r.clone();
        turned[1..].reverse();
        assert_eq!(*l, turned);
    }

    // The UV layout is not mirrored: a face covers the same signed area of the texture as seen
    // from outside. Right-handed counter-clockwise in V-up equals left-handed clockwise in V-down.
    let uv_area = |obj: &Obj, face: &Vec<(usize, Option<usize>, usize)>| -> f64 {
        let uv: Vec<[f64; 2]> = face.iter().map(|(_, vt, _)| obj.vt[vt.unwrap()]).collect();
        (0..uv.len())
            .map(|i| {
                let (a, b) = (uv[i], uv[(i + 1) % uv.len()]);
                (a[0] * b[1] - b[0] * a[1]) / 2.0
            })
            .sum()
    };
    for (l, r) in left.faces.iter().zip(&right.faces) {
        let (al, ar) = (uv_area(&left, l), uv_area(&right, r));
        assert!(ar.abs() > 1e-6 && (al - ar).abs() < 1e-5, "uv area {al} vs {ar}");
    }

    // Normals point out of the solid in both files.
    for obj in [&right, &left] {
        for f in &obj.faces {
            let centre: V3 = std::array::from_fn(|k| f.iter().map(|(v, _, _)| obj.v[*v][k]).sum::<f64>() / f.len() as f64);
            for (_, _, vn) in f {
                assert!(dot(obj.vn[*vn], centre) > 0.5, "{:?} at {centre:?}", obj.vn[*vn]);
            }
        }
    }
}

#[test]
fn obj_scene_indices_stay_global_across_parts() {
    let script = "base = box(4, 2, 1, z0=0) | unwrap()\npin = cyl(0.25, 2, z0=1) | move(1, 0.5, 0)\n";
    for handed in [None, Some("left")] {
        let obj = Obj::parse(&export(script, "obj", handed, &["--scene"]));
        assert!(!obj.vt.is_empty() && obj.vn.len() > 6);
        let mut with_uv = 0;
        for (v, vt, vn) in obj.faces.iter().flatten() {
            assert!(*v < obj.v.len() && *vn < obj.vn.len());
            if let Some(vt) = vt {
                assert!(*vt < obj.vt.len());
                with_uv += 1;
            }
        }
        // Only the unwrapped base has UVs: six quads.
        assert_eq!(with_uv, 24, "{handed:?}");
        let mesh = obj.tris();
        assert!(mesh.signed_volume() > 0.0);
        // Every stored normal agrees with its triangle's vertex order.
        for (t, n) in mesh.tris.iter().zip(&mesh.normals) {
            assert!(dot(n.unwrap(), cross(sub(t[1], t[0]), sub(t[2], t[0]))) > 0.0, "{handed:?}");
        }
    }
}
