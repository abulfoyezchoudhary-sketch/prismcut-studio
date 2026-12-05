//! Software Z-Buffered Cook-Torrance GGX PBR 3D Scene Renderer:
//! - Primitive Meshes: `Cube`, `Plane`, `Sphere`, `Cylinder`, `Cone`,
//!   Earcut Concave/Hole-Bridged Beveled `ExtrudedText`, Cached `.obj`/`.mtl`
//! - Textured Double-Sided 3D Layers (2D Layers positioned in 3D comp space)
//! - Near-Plane Triangle Clipping, 3x3 PCF Soft Shadows, Equirectangular Studio IBL Reflection
//! - 3D Cameras (`fov_deg`, `depth_of_field`, `aperture`, `focus_distance`) + View Presets

use crate::text::extract_text_outlines_for_3d;
use crate::CameraViewPreset;
use prism_color::PixelBuffer;
use prism_effects::blur::gaussian_blur;
use prism_math::{Mat4, Vec3};
use prism_project::{LightKind, Primitive3D};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use vello_cpu::kurbo::Shape;

#[derive(Clone)]
pub struct SceneCamera3D {
    pub position: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub depth_of_field: bool,
    pub aperture: f32,
    pub focus_distance: f32,
}

impl SceneCamera3D {
    pub fn default_for_comp(width: u32, height: u32) -> Self {
        let fov = 45.0f32;
        let dist = (height.max(1) as f64 * 0.5) / (fov.to_radians() as f64 * 0.5).tan();
        let cx = width as f64 * 0.5;
        let cy = height as f64 * 0.5;
        Self {
            position: Vec3::new(cx, cy, dist),
            target: Vec3::new(cx, cy, 0.0),
            fov_deg: fov,
            depth_of_field: false,
            aperture: 0.4,
            focus_distance: dist as f32,
        }
    }
}

#[derive(Clone)]
pub struct SceneLight3D {
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub cone_angle_deg: f32,
    pub casts_shadows: bool,
}

#[derive(Clone)]
pub struct Mesh3DItem {
    pub world_matrix: Mat4,
    pub texture: Option<PixelBuffer>,
    pub primitive: Option<Primitive3D>,
    /// When `texture.is_some()` and `primitive.is_none()`, renders a textured card of `(card_w, card_h)`.
    pub card_size: [f32; 2],
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub wireframe: bool,
}

/// Complete 3D scene raster output alongside camera Z-depth, surface normal, and 1-based Object ID AOV buffers.
#[derive(Clone)]
pub struct Scene3dAovOutput {
    pub rgba: PixelBuffer,
    pub depth: Vec<f32>,
    pub normals: Vec<[f32; 3]>,
    pub object_ids: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct Vertex3D {
    pub pos: Vec3,
    pub normal: Vec3,
    pub u: f32,
    pub v: f32,
}

#[derive(Clone, Copy)]
struct Triangle3D {
    v: [Vertex3D; 3],
}

#[derive(Clone)]
pub struct ObjMaterial {
    pub kd: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

static OBJ_MESH_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Vec<[Vertex3D; 3]>>>>> = OnceLock::new();

/// Parses optional Wavefront `.mtl` material file referenced by `mtllib`.
pub fn parse_mtl_file(path: &Path) -> HashMap<String, ObjMaterial> {
    let mut map = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return map;
    };
    let mut cur_name: Option<String> = None;
    let mut cur_mat = ObjMaterial {
        kd: [0.8, 0.8, 0.8],
        metallic: 0.1,
        roughness: 0.45,
    };
    for line in text.lines() {
        let parts: Vec<&str> = line.trim().split_whitespace().collect();
        match parts.as_slice() {
            ["newmtl", name, ..] => {
                if let Some(prev) = cur_name.replace((*name).to_string()) {
                    map.insert(prev, cur_mat.clone());
                }
                cur_mat = ObjMaterial {
                    kd: [0.8, 0.8, 0.8],
                    metallic: 0.1,
                    roughness: 0.45,
                };
            }
            ["Kd", r, g, b, ..] => {
                if let (Ok(r), Ok(g), Ok(b)) = (r.parse(), g.parse(), b.parse()) {
                    cur_mat.kd = [r, g, b];
                }
            }
            ["Pr", v, ..] => {
                if let Ok(r) = v.parse::<f32>() {
                    cur_mat.roughness = r.clamp(0.05, 1.0);
                }
            }
            ["Pm", v, ..] => {
                if let Ok(m) = v.parse::<f32>() {
                    cur_mat.metallic = m.clamp(0.0, 1.0);
                }
            }
            ["Ns", v, ..] => {
                if let Ok(ns) = v.parse::<f32>() {
                    cur_mat.roughness = (1.0 - (ns / 1000.0).sqrt()).clamp(0.05, 0.95);
                }
            }
            _ => {}
        }
    }
    if let Some(last) = cur_name {
        map.insert(last, cur_mat);
    }
    map
}

/// Cached Wavefront `.obj` parser (`v`, `vt`, `vn`, `f`, `mtllib`).
pub fn parse_obj_mesh(path: &Path) -> Vec<[Vertex3D; 3]> {
    let cache = OBJ_MESH_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock() {
        if let Some(hit) = g.get(path) {
            return (**hit).clone();
        }
    }

    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut positions: Vec<Vec3> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut tris: Vec<[Vertex3D; 3]> = Vec::new();
    let mut _materials: HashMap<String, ObjMaterial> = HashMap::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["mtllib", fname, ..] => {
                if let Some(dir) = path.parent() {
                    _materials = parse_mtl_file(&dir.join(fname));
                }
            }
            ["v", x, y, z, ..] => {
                if let (Ok(x), Ok(y), Ok(z)) = (x.parse::<f64>(), y.parse::<f64>(), z.parse::<f64>()) {
                    positions.push(Vec3::new(x, -y, z));
                }
            }
            ["vt", u, v, ..] => {
                if let (Ok(u), Ok(v)) = (u.parse::<f32>(), v.parse::<f32>()) {
                    uvs.push([u, 1.0 - v]);
                }
            }
            ["vn", x, y, z, ..] => {
                if let (Ok(x), Ok(y), Ok(z)) = (x.parse::<f64>(), y.parse::<f64>(), z.parse::<f64>()) {
                    normals.push(Vec3::new(x, -y, z).normalize());
                }
            }
            ["f", rest @ ..] if rest.len() >= 3 => {
                let mut poly = Vec::with_capacity(rest.len());
                for tok in rest {
                    let mut seg = tok.split('/');
                    let vi = seg.next().and_then(|s| s.parse::<isize>().ok()).unwrap_or(1);
                    let ti = seg.next().and_then(|s| s.parse::<isize>().ok());
                    let ni = seg.next().and_then(|s| s.parse::<isize>().ok());
                    let idx_p = if vi < 0 {
                        (positions.len() as isize + vi).max(0) as usize
                    } else {
                        (vi - 1).max(0) as usize
                    };
                    let p = positions.get(idx_p).copied().unwrap_or(Vec3::ZERO);
                    let uv = ti
                        .and_then(|i| {
                            let ui = if i < 0 { uvs.len() as isize + i } else { i - 1 };
                            uvs.get(ui as usize).copied()
                        })
                        .unwrap_or([0.0, 0.0]);
                    let n = ni
                        .and_then(|i| {
                            let nidx = if i < 0 { normals.len() as isize + i } else { i - 1 };
                            normals.get(nidx as usize).copied()
                        })
                        .unwrap_or(Vec3::ZERO);
                    poly.push(Vertex3D { pos: p, normal: n, u: uv[0], v: uv[1] });
                }
                for k in 1..(poly.len() - 1) {
                    let mut tri = [poly[0], poly[k], poly[k + 1]];
                    if tri[0].normal.length() < 0.1 {
                        let fnrm = tri[1]
                            .pos
                            .sub(tri[0].pos)
                            .cross(tri[2].pos.sub(tri[0].pos))
                            .normalize();
                        tri[0].normal = fnrm;
                        tri[1].normal = fnrm;
                        tri[2].normal = fnrm;
                    }
                    tris.push(tri);
                }
            }
            _ => {}
        }
    }

    if let Ok(mut g) = cache.lock() {
        g.insert(path.to_path_buf(), Arc::new(tris.clone()));
    }
    tris
}

fn push_quad(tris: &mut Vec<Triangle3D>, a: Vec3, b: Vec3, c: Vec3, d: Vec3, n: Vec3) {
    tris.push(Triangle3D {
        v: [
            Vertex3D { pos: a, normal: n, u: 0.0, v: 0.0 },
            Vertex3D { pos: b, normal: n, u: 1.0, v: 0.0 },
            Vertex3D { pos: c, normal: n, u: 1.0, v: 1.0 },
        ],
    });
    tris.push(Triangle3D {
        v: [
            Vertex3D { pos: a, normal: n, u: 0.0, v: 0.0 },
            Vertex3D { pos: c, normal: n, u: 1.0, v: 1.0 },
            Vertex3D { pos: d, normal: n, u: 0.0, v: 1.0 },
        ],
    });
}

fn build_cube_mesh(size: f64) -> Vec<Triangle3D> {
    let h = size * 0.5;
    let p = [
        Vec3::new(-h, -h, h), Vec3::new(h, -h, h), Vec3::new(h, h, h), Vec3::new(-h, h, h),
        Vec3::new(-h, -h, -h), Vec3::new(h, -h, -h), Vec3::new(h, h, -h), Vec3::new(-h, h, -h),
    ];
    let mut tris = Vec::with_capacity(12);
    push_quad(&mut tris, p[0], p[1], p[2], p[3], Vec3::new(0.0, 0.0, 1.0));
    push_quad(&mut tris, p[5], p[4], p[7], p[6], Vec3::new(0.0, 0.0, -1.0));
    push_quad(&mut tris, p[4], p[0], p[3], p[7], Vec3::new(-1.0, 0.0, 0.0));
    push_quad(&mut tris, p[1], p[5], p[6], p[2], Vec3::new(1.0, 0.0, 0.0));
    push_quad(&mut tris, p[4], p[5], p[1], p[0], Vec3::new(0.0, -1.0, 0.0));
    push_quad(&mut tris, p[3], p[2], p[6], p[7], Vec3::new(0.0, 1.0, 0.0));
    tris
}

fn build_plane_mesh(w: f64, h: f64, grid: usize) -> Vec<Triangle3D> {
    let mut tris = Vec::new();
    let n = Vec3::new(0.0, 0.0, 1.0);
    for iy in 0..grid {
        let v0 = iy as f64 / grid as f64;
        let v1 = (iy + 1) as f64 / grid as f64;
        let y0 = (v0 - 0.5) * h;
        let y1 = (v1 - 0.5) * h;
        for ix in 0..grid {
            let u0 = ix as f64 / grid as f64;
            let u1 = (ix + 1) as f64 / grid as f64;
            let x0 = (u0 - 0.5) * w;
            let x1 = (u1 - 0.5) * w;
            let a = Vertex3D { pos: Vec3::new(x0, y0, 0.0), normal: n, u: u0 as f32, v: v0 as f32 };
            let b = Vertex3D { pos: Vec3::new(x1, y0, 0.0), normal: n, u: u1 as f32, v: v0 as f32 };
            let c = Vertex3D { pos: Vec3::new(x1, y1, 0.0), normal: n, u: u1 as f32, v: v1 as f32 };
            let d = Vertex3D { pos: Vec3::new(x0, y1, 0.0), normal: n, u: u0 as f32, v: v1 as f32 };
            tris.push(Triangle3D { v: [a, b, c] });
            tris.push(Triangle3D { v: [a, c, d] });
        }
    }
    tris
}

fn build_sphere_mesh(radius: f64, rings: usize, segs: usize) -> Vec<Triangle3D> {
    let mut tris = Vec::new();
    let pt = |r_idx: usize, s_idx: usize| -> Vertex3D {
        let phi = (r_idx as f64 / rings as f64) * std::f64::consts::PI;
        let theta = (s_idx as f64 / segs as f64) * std::f64::consts::TAU;
        let nx = phi.sin() * theta.cos();
        let ny = -phi.cos();
        let nz = phi.sin() * theta.sin();
        let n = Vec3::new(nx, ny, nz);
        Vertex3D {
            pos: n.scale(radius),
            normal: n,
            u: s_idx as f32 / segs as f32,
            v: r_idx as f32 / rings as f32,
        }
    };
    for r in 0..rings {
        for s in 0..segs {
            let a = pt(r, s);
            let b = pt(r, s + 1);
            let c = pt(r + 1, s + 1);
            let d = pt(r + 1, s);
            tris.push(Triangle3D { v: [a, b, c] });
            tris.push(Triangle3D { v: [a, c, d] });
        }
    }
    tris
}

fn build_cylinder_mesh(radius: f64, height: f64, segs: usize, top_radius_scale: f64) -> Vec<Triangle3D> {
    let mut tris = Vec::new();
    let hy = height * 0.5;
    let r_top = radius * top_radius_scale;
    for i in 0..segs {
        let a0 = (i as f64 / segs as f64) * std::f64::consts::TAU;
        let a1 = ((i + 1) as f64 / segs as f64) * std::f64::consts::TAU;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let p_b0 = Vec3::new(c0 * radius, hy, s0 * radius);
        let p_b1 = Vec3::new(c1 * radius, hy, s1 * radius);
        let p_t0 = Vec3::new(c0 * r_top, -hy, s0 * r_top);
        let p_t1 = Vec3::new(c1 * r_top, -hy, s1 * r_top);
        let n0 = Vec3::new(c0, 0.0, s0).normalize();
        let n1 = Vec3::new(c1, 0.0, s1).normalize();
        tris.push(Triangle3D {
            v: [
                Vertex3D { pos: p_t0, normal: n0, u: i as f32 / segs as f32, v: 0.0 },
                Vertex3D { pos: p_t1, normal: n1, u: (i + 1) as f32 / segs as f32, v: 0.0 },
                Vertex3D { pos: p_b1, normal: n1, u: (i + 1) as f32 / segs as f32, v: 1.0 },
            ],
        });
        tris.push(Triangle3D {
            v: [
                Vertex3D { pos: p_t0, normal: n0, u: i as f32 / segs as f32, v: 0.0 },
                Vertex3D { pos: p_b1, normal: n1, u: (i + 1) as f32 / segs as f32, v: 1.0 },
                Vertex3D { pos: p_b0, normal: n0, u: i as f32 / segs as f32, v: 1.0 },
            ],
        });
        let bn = Vec3::new(0.0, 1.0, 0.0);
        tris.push(Triangle3D {
            v: [
                Vertex3D { pos: Vec3::new(0.0, hy, 0.0), normal: bn, u: 0.5, v: 0.5 },
                Vertex3D { pos: p_b0, normal: bn, u: 0.0, v: 1.0 },
                Vertex3D { pos: p_b1, normal: bn, u: 1.0, v: 1.0 },
            ],
        });
        if r_top > 1e-2 {
            let tn = Vec3::new(0.0, -1.0, 0.0);
            tris.push(Triangle3D {
                v: [
                    Vertex3D { pos: Vec3::new(0.0, -hy, 0.0), normal: tn, u: 0.5, v: 0.5 },
                    Vertex3D { pos: p_t1, normal: tn, u: 1.0, v: 0.0 },
                    Vertex3D { pos: p_t0, normal: tn, u: 0.0, v: 0.0 },
                ],
            });
        }
    }
    tris
}

fn build_torus_mesh(major_r: f64, minor_r: f64, major_segs: usize, minor_segs: usize) -> Vec<Triangle3D> {
    let mut tris = Vec::new();
    let pt = |u_i: usize, v_i: usize| -> Vertex3D {
        let u = (u_i as f64 / major_segs as f64) * std::f64::consts::TAU;
        let v = (v_i as f64 / minor_segs as f64) * std::f64::consts::TAU;
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let ring_r = major_r + minor_r * cv;
        let pos = Vec3::new(ring_r * cu, minor_r * sv, ring_r * su);
        let center = Vec3::new(major_r * cu, 0.0, major_r * su);
        let normal = pos.sub(center).normalize();
        Vertex3D {
            pos,
            normal,
            u: u_i as f32 / major_segs as f32,
            v: v_i as f32 / minor_segs as f32,
        }
    };
    for i in 0..major_segs {
        for j in 0..minor_segs {
            let a = pt(i, j);
            let b = pt(i + 1, j);
            let c = pt(i + 1, j + 1);
            let d = pt(i, j + 1);
            tris.push(Triangle3D { v: [a, b, c] });
            tris.push(Triangle3D { v: [a, c, d] });
        }
    }
    tris
}

fn build_icosahedron_mesh(radius: f64) -> Vec<Triangle3D> {
    let t = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let raw = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ];
    let verts: Vec<Vec3> = raw.iter().map(|p| Vec3::new(p[0], p[1], p[2]).normalize().scale(radius)).collect();
    let faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    faces.iter().map(|&[i0, i1, i2]| {
        let p0 = verts[i0];
        let p1 = verts[i1];
        let p2 = verts[i2];
        let n = p1.sub(p0).cross(p2.sub(p0)).normalize();
        Triangle3D {
            v: [
                Vertex3D { pos: p0, normal: n, u: 0.0, v: 0.0 },
                Vertex3D { pos: p1, normal: n, u: 1.0, v: 0.0 },
                Vertex3D { pos: p2, normal: n, u: 0.5, v: 1.0 },
            ],
        }
    }).collect()
}

// ============================================================================
// CONCAVE POLYGON EAR-CLIPPING WITH HOLE BRIDGING + EXTRUSION BEVELS
// ============================================================================

fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for i in 0..pts.len() {
        let p = pts[i];
        let q = pts[(i + 1) % pts.len()];
        a += p[0] * q[1] - q[0] * p[1];
    }
    a * 0.5
}

fn point_in_poly_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if ((a[1] > pt[1]) != (b[1] > pt[1]))
            && (pt[0] < (b[0] - a[0]) * (pt[1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
        {
            inside = !inside;
        }
    }
    inside
}

fn pt_in_tri(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let cross = |o: [f64; 2], u: [f64; 2], v: [f64; 2]| (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0]);
    let s1 = cross(a, b, p);
    let s2 = cross(b, c, p);
    let s3 = cross(c, a, p);
    s1 >= -1e-6 && s2 >= -1e-6 && s3 >= -1e-6
}

fn bridge_hole_to_outer(outer: &mut Vec<[f64; 2]>, hole: &[[f64; 2]]) {
    if outer.is_empty() || hole.is_empty() {
        return;
    }
    let Some((hm_idx, _)) = hole
        .iter()
        .enumerate()
        .max_by(|a, b| a.1[0].total_cmp(&b.1[0]))
    else {
        return;
    };
    let hp = hole[hm_idx];
    let mut best_o = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &op) in outer.iter().enumerate() {
        let d = (op[0] - hp[0]).hypot(op[1] - hp[1]);
        if d < best_d {
            best_d = d;
            best_o = i;
        }
    }
    let mut spliced = Vec::with_capacity(outer.len() + hole.len() + 2);
    spliced.extend_from_slice(&outer[..=best_o]);
    for k in 0..hole.len() {
        spliced.push(hole[(hm_idx + k) % hole.len()]);
    }
    spliced.push(hp);
    spliced.push(outer[best_o]);
    spliced.extend_from_slice(&outer[best_o + 1..]);
    *outer = spliced;
}

/// Ear-clips a simple (possibly concave and hole-bridged) CCW contour into triangle `[p0, p1, p2]`.
fn earcut_ccw(mut poly: Vec<[f64; 2]>) -> Vec<[[f64; 2]; 3]> {
    let mut tris = Vec::new();
    if signed_area_2d(&poly) < 0.0 {
        poly.reverse();
    }
    let mut guard = poly.len() * poly.len() + 64;
    while poly.len() > 3 && guard > 0 {
        guard -= 1;
        let n = poly.len();
        let mut clipped = false;
        for i in 0..n {
            let a = poly[(i + n - 1) % n];
            let b = poly[i];
            let c = poly[(i + 1) % n];
            let cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cr <= 1e-6 {
                continue;
            }
            let any_inside = poly.iter().enumerate().any(|(k, &p)| {
                k != i && k != (i + n - 1) % n && k != (i + 1) % n && pt_in_tri(p, a, b, c)
            });
            if !any_inside {
                tris.push([a, b, c]);
                poly.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if poly.len() == 3 {
        tris.push([poly[0], poly[1], poly[2]]);
    }
    tris
}

fn build_extruded_text_mesh(text: &str, depth: f32) -> Vec<Triangle3D> {
    let paths = extract_text_outlines_for_3d(text, 96.0);
    let mut tris = Vec::new();
    let hz = (depth as f64 * 0.5).max(2.0);
    let bevel_w = 1.2f64;
    let bevel_z = (hz * 0.12).min(2.0);

    for gp in paths {
        // Extract all closed subpaths inside glyph (`outer` + inner `holes`)
        let mut loops: Vec<Vec<[f64; 2]>> = Vec::new();
        let mut cur: Vec<[f64; 2]> = Vec::new();
        vello_cpu::kurbo::flatten(&gp, 1.5, |el| match el {
            vello_cpu::kurbo::PathEl::MoveTo(p) => {
                if cur.len() >= 3 {
                    loops.push(std::mem::take(&mut cur));
                }
                cur.clear();
                cur.push([p.x, p.y]);
            }
            vello_cpu::kurbo::PathEl::LineTo(p) => {
                if cur.last().map(|l| (l[0] - p.x).hypot(l[1] - p.y) > 0.2).unwrap_or(true) {
                    cur.push([p.x, p.y]);
                }
            }
            vello_cpu::kurbo::PathEl::ClosePath => {
                if cur.len() >= 3 {
                    loops.push(std::mem::take(&mut cur));
                }
                cur.clear();
            }
            _ => {}
        });
        if cur.len() >= 3 {
            loops.push(cur);
        }
        if loops.is_empty() {
            continue;
        }

        // Pair holes into enclosing outer contours via point-in-polygon check & largest area first
        loops.sort_by(|a, b| signed_area_2d(b).abs().total_cmp(&signed_area_2d(a).abs()));
        let mut used = vec![false; loops.len()];
        let n_front = Vec3::new(0.0, 0.0, 1.0);
        let n_back = Vec3::new(0.0, 0.0, -1.0);

        // Emit beveled side walls for every contour ring
        for lp in &loops {
            let area = signed_area_2d(lp);
            let sign = if area >= 0.0 { 1.0 } else { -1.0 };
            for i in 0..lp.len() {
                let a = lp[i];
                let b = lp[(i + 1) % lp.len()];
                let ex = b[0] - a[0];
                let ey = b[1] - a[1];
                let elen = ex.hypot(ey).max(1e-4);
                let out_x = sign * (-ey / elen);
                let out_y = sign * (ex / elen);
                let af = Vec3::new(a[0], a[1], hz - bevel_z);
                let bf = Vec3::new(b[0], b[1], hz - bevel_z);
                let ab = Vec3::new(a[0] + out_x * bevel_w * 0.15, a[1] + out_y * bevel_w * 0.15, -hz + bevel_z);
                let bb = Vec3::new(b[0] + out_x * bevel_w * 0.15, b[1] + out_y * bevel_w * 0.15, -hz + bevel_z);
                let side_n = Vec3::new(out_x, out_y, 0.0).normalize();
                push_quad(&mut tris, af, bf, bb, ab, side_n);
                // Front & back subtle bevel chamfers
                let af_cap = Vec3::new(a[0] - out_x * bevel_w * 0.3, a[1] - out_y * bevel_w * 0.3, hz);
                let bf_cap = Vec3::new(b[0] - out_x * bevel_w * 0.3, b[1] - out_y * bevel_w * 0.3, hz);
                let bev_n = Vec3::new(out_x * 0.5, out_y * 0.5, 0.86).normalize();
                push_quad(&mut tris, af_cap, bf_cap, bf, af, bev_n);
            }
        }

        // Earcut caps (with holes properly bridged!)
        for i in 0..loops.len() {
            if used[i] {
                continue;
            }
            used[i] = true;
            let mut outer = loops[i].clone();
            if signed_area_2d(&outer) < 0.0 {
                outer.reverse();
            }
            for j in (i + 1)..loops.len() {
                if !used[j] && point_in_poly_2d(loops[j][0], &outer) {
                    used[j] = true;
                    let mut hole = loops[j].clone();
                    if signed_area_2d(&hole) > 0.0 {
                        hole.reverse();
                    }
                    bridge_hole_to_outer(&mut outer, &hole);
                }
            }
            for [t0, t1, t2] in earcut_ccw(outer) {
                tris.push(Triangle3D {
                    v: [
                        Vertex3D { pos: Vec3::new(t0[0], t0[1], hz), normal: n_front, u: 0.5, v: 0.5 },
                        Vertex3D { pos: Vec3::new(t1[0], t1[1], hz), normal: n_front, u: 0.0, v: 1.0 },
                        Vertex3D { pos: Vec3::new(t2[0], t2[1], hz), normal: n_front, u: 1.0, v: 1.0 },
                    ],
                });
                tris.push(Triangle3D {
                    v: [
                        Vertex3D { pos: Vec3::new(t0[0], t0[1], -hz), normal: n_back, u: 0.5, v: 0.5 },
                        Vertex3D { pos: Vec3::new(t2[0], t2[1], -hz), normal: n_back, u: 1.0, v: 1.0 },
                        Vertex3D { pos: Vec3::new(t1[0], t1[1], -hz), normal: n_back, u: 0.0, v: 1.0 },
                    ],
                });
            }
        }
        let _ = gp.bounding_box();
    }
    if tris.is_empty() {
        build_cube_mesh(80.0)
    } else {
        tris
    }
}

fn transform_normal(m: &Mat4, n: Vec3) -> Vec3 {
    Vec3::new(
        m.m[0] * n.x + m.m[4] * n.y + m.m[8] * n.z,
        m.m[1] * n.x + m.m[5] * n.y + m.m[9] * n.z,
        m.m[2] * n.x + m.m[6] * n.y + m.m[10] * n.z,
    )
    .normalize()
}

struct CameraBasis {
    eye: Vec3,
    right: Vec3,
    down: Vec3,
    forward: Vec3,
    tan_half_fov: f64,
    aspect: f64,
    ortho_half_h: Option<f64>,
}

impl CameraBasis {
    fn from_preset(cam: &SceneCamera3D, preset: CameraViewPreset, width: u32, height: u32) -> Self {
        let aspect = (width.max(1) as f64) / (height.max(1) as f64);
        let mut eye = cam.position;
        let target = cam.target;
        let mut up_ref = Vec3::new(0.0, -1.0, 0.0);
        let mut ortho = None;
        match preset {
            CameraViewPreset::ActiveCamera => {}
            CameraViewPreset::Perspective => {
                eye = Vec3::new(target.x + 320.0, target.y - 260.0, cam.position.z * 1.15);
            }
            CameraViewPreset::Front => {
                eye = Vec3::new(target.x, target.y, cam.position.z.abs().max(600.0));
                ortho = Some((height.max(1) as f64) * 0.6);
            }
            CameraViewPreset::Top => {
                eye = Vec3::new(target.x, target.y - 800.0, target.z + 1.0);
                up_ref = Vec3::new(0.0, 0.0, -1.0);
                ortho = Some((height.max(1) as f64) * 0.75);
            }
            CameraViewPreset::Left => {
                eye = Vec3::new(target.x - 800.0, target.y, target.z);
                ortho = Some((height.max(1) as f64) * 0.6);
            }
        }
        let forward = target.sub(eye).normalize();
        let right = up_ref.cross(forward).normalize();
        let down = forward.cross(right).normalize();
        let tan_half_fov = (cam.fov_deg.clamp(10.0, 120.0) as f64 * 0.5).to_radians().tan();
        Self {
            eye,
            right,
            down,
            forward,
            tan_half_fov,
            aspect,
            ortho_half_h: ortho,
        }
    }

    fn world_to_cam(&self, p: Vec3) -> Vec3 {
        let d = p.sub(self.eye);
        Vec3::new(d.dot(self.right), d.dot(self.down), d.dot(self.forward))
    }

    fn project(&self, cam_p: Vec3, wf: f32, hf: f32) -> [f32; 3] {
        let (ndc_x, ndc_y) = if let Some(oh) = self.ortho_half_h {
            let ow = oh * self.aspect;
            (cam_p.x / ow.max(1.0), cam_p.y / oh.max(1.0))
        } else {
            let z = cam_p.z.max(1.0);
            let scale_y = 1.0 / (z * self.tan_half_fov);
            let scale_x = scale_y / self.aspect;
            (cam_p.x * scale_x, cam_p.y * scale_y)
        };
        [
            ((ndc_x + 1.0) * 0.5) as f32 * wf,
            ((ndc_y + 1.0) * 0.5) as f32 * hf,
            cam_p.z as f32,
        ]
    }
}

struct ClipVert<'a> {
    p: Vec3,
    n: Vec3,
    c: Vec3,
    uv: [f32; 2],
    item: &'a Mesh3DItem,
    obj_id: u32,
}

fn lerp_clip_vert<'a>(a: &ClipVert<'a>, b: &ClipVert<'a>, t: f64) -> ClipVert<'a> {
    let tf = t as f32;
    ClipVert {
        p: a.p.add(b.p.sub(a.p).scale(t)),
        n: a.n.add(b.n.sub(a.n).scale(t)).normalize(),
        c: a.c.add(b.c.sub(a.c).scale(t)),
        uv: [
            a.uv[0] + (b.uv[0] - a.uv[0]) * tf,
            a.uv[1] + (b.uv[1] - a.uv[1]) * tf,
        ],
        item: a.item,
        obj_id: a.obj_id,
    }
}

/// Clips a triangle against camera near plane `c.z >= near_z`, returning 0, 1, or 2 triangles.
fn clip_tri_near_z<'a>(v0: ClipVert<'a>, v1: ClipVert<'a>, v2: ClipVert<'a>, near_z: f64) -> Vec<[ClipVert<'a>; 3]> {
    let inside = [v0.c.z >= near_z, v1.c.z >= near_z, v2.c.z >= near_z];
    let cnt = inside[0] as u8 + inside[1] as u8 + inside[2] as u8;
    if cnt == 0 {
        return Vec::new();
    }
    if cnt == 3 {
        return vec![[v0, v1, v2]];
    }
    let verts = [v0, v1, v2];
    let mut in_v = Vec::with_capacity(3);
    let mut out_v = Vec::with_capacity(2);
    for (idx, v) in verts.into_iter().enumerate() {
        if inside[idx] {
            in_v.push(v);
        } else {
            out_v.push(v);
        }
    }
    if in_v.len() == 1 {
        let a = &in_v[0];
        let b = &out_v[0];
        let c = &out_v[1];
        let t_ab = (near_z - a.c.z) / (b.c.z - a.c.z).min(-1e-6);
        let t_ac = (near_z - a.c.z) / (c.c.z - a.c.z).min(-1e-6);
        let nb = lerp_clip_vert(a, b, t_ab.clamp(0.0, 1.0));
        let nc = lerp_clip_vert(a, c, t_ac.clamp(0.0, 1.0));
        vec![[
            ClipVert { p: a.p, n: a.n, c: a.c, uv: a.uv, item: a.item, obj_id: a.obj_id },
            nb,
            nc,
        ]]
    } else {
        let a = &in_v[0];
        let b = &in_v[1];
        let c = &out_v[0];
        let t_ac = (near_z - a.c.z) / (c.c.z - a.c.z).min(-1e-6);
        let t_bc = (near_z - b.c.z) / (c.c.z - b.c.z).min(-1e-6);
        let na = lerp_clip_vert(a, c, t_ac.clamp(0.0, 1.0));
        let nb = lerp_clip_vert(b, c, t_bc.clamp(0.0, 1.0));
        vec![
            [
                ClipVert { p: a.p, n: a.n, c: a.c, uv: a.uv, item: a.item, obj_id: a.obj_id },
                ClipVert { p: b.p, n: b.n, c: b.c, uv: b.uv, item: b.item, obj_id: b.obj_id },
                ClipVert { p: na.p, n: na.n, c: na.c, uv: na.uv, item: na.item, obj_id: na.obj_id },
            ],
            [
                ClipVert { p: b.p, n: b.n, c: b.c, uv: b.uv, item: b.item, obj_id: b.obj_id },
                nb,
                na,
            ],
        ]
    }
}

/// Equirectangular procedural studio HDRI IBL sky-floor radiance sample modulated by roughness.
#[inline]
fn sample_studio_ibl(refl_dir: Vec3, roughness: f32) -> [f32; 3] {
    let y = (-refl_dir.y as f32).clamp(-1.0, 1.0); // screen Y-down -> world Y-up
    let az = refl_dir.z.atan2(refl_dir.x) as f32;
    let horizon = (1.0 - y.abs()).powf(3.0);
    let softbox = ((az * 2.0).cos().max(0.0).powi(4) * (y + 0.5).clamp(0.0, 1.0)) * (1.0 - roughness * 0.75);
    let sky = if y > 0.0 {
        [0.24 + y * 0.35 + softbox * 0.85, 0.30 + y * 0.40 + softbox * 0.85, 0.42 + y * 0.50 + softbox * 0.9]
    } else {
        [0.09 + horizon * 0.14, 0.08 + horizon * 0.14, 0.10 + horizon * 0.18]
    };
    sky
}

/// Cook-Torrance GGX PBR shader response from one light direction.
#[inline]
fn cook_torrance_brdf(
    n: Vec3,
    v: Vec3,
    l: Vec3,
    albedo: [f32; 3],
    metallic: f32,
    roughness: f32,
) -> [f32; 3] {
    let ndotl = (n.dot(l) as f32).max(0.0);
    if ndotl <= 1e-4 {
        return [0.0; 3];
    }
    let ndotv = (n.dot(v) as f32).max(1e-4);
    let h = l.add(v).normalize();
    let ndoth = (n.dot(h) as f32).max(0.0);
    let hdotv = (h.dot(v) as f32).max(0.0);

    let r = roughness.clamp(0.06, 0.98);
    let a = r * r;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (std::f32::consts::PI * denom * denom + 1e-6);

    let k = ((r + 1.0) * (r + 1.0)) / 8.0;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl / (ndotl * (1.0 - k) + k);
    let g = g_v * g_l;

    let one_minus = (1.0 - hdotv).powi(5);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let f0 = 0.04 * (1.0 - metallic) + albedo[c] * metallic;
        let f = f0 + (1.0 - f0) * one_minus;
        let spec = (d_ggx * g * f) / (4.0 * ndotv * ndotl + 1e-4);
        let kd = (1.0 - f) * (1.0 - metallic);
        let diff = kd * albedo[c] * std::f32::consts::FRAC_1_PI;
        out[c] = (diff + spec) * ndotl * std::f32::consts::PI * 0.45;
    }
    out
}

/// Renders all 3D primitives, Earcut-extruded beveled text, cached `.obj` models, and textured
/// 3D layers with near-plane clipping, Cook-Torrance GGX + IBL, 3x3 PCF soft shadows, and DOF.
pub fn render_3d_scene(
    width: u32,
    height: u32,
    items: &[Mesh3DItem],
    camera: &SceneCamera3D,
    lights: &[SceneLight3D],
    view_preset: CameraViewPreset,
    force_wireframe: bool,
) -> PixelBuffer {
    render_3d_scene_with_aovs(width, height, items, camera, lights, view_preset, force_wireframe).rgba
}

/// Renders all 3D primitives, Earcut-extruded beveled text, cached `.obj` models, and textured
/// 3D layers while returning RGBA + camera Z-depth, world normals, and 1-based Object ID AOV buffers.
pub fn render_3d_scene_with_aovs(
    width: u32,
    height: u32,
    items: &[Mesh3DItem],
    camera: &SceneCamera3D,
    lights: &[SceneLight3D],
    view_preset: CameraViewPreset,
    force_wireframe: bool,
) -> Scene3dAovOutput {
    if width == 0 || height == 0 || items.is_empty() {
        let w = width.max(1);
        let h = height.max(1);
        let len = w as usize * h as usize;
        return Scene3dAovOutput {
            rgba: PixelBuffer::new(w, h),
            depth: vec![f32::INFINITY; len],
            normals: vec![[0.0; 3]; len],
            object_ids: vec![0; len],
        };
    }
    let wf = width as f32;
    let hf = height as f32;
    let wu = width as usize;
    let hu = height as usize;
    let basis = CameraBasis::from_preset(camera, view_preset, width, height);

    struct WorldTri<'a> {
        p: [Vec3; 3],
        n: [Vec3; 3],
        uv: [[f32; 2]; 3],
        item: &'a Mesh3DItem,
        obj_id: u32,
    }
    let mut world_tris: Vec<WorldTri<'_>> = Vec::new();

    for (item_idx, item) in items.iter().enumerate() {
        let obj_id = item_idx as u32 + 1;
        let local_tris: Vec<Triangle3D> = match &item.primitive {
            Some(Primitive3D::Cube) => build_cube_mesh(120.0),
            Some(Primitive3D::Plane) => build_plane_mesh(item.card_size[0] as f64, item.card_size[1] as f64, 4),
            Some(Primitive3D::Sphere) => build_sphere_mesh(80.0, 12, 20),
            Some(Primitive3D::Cylinder) => build_cylinder_mesh(65.0, 140.0, 20, 1.0),
            Some(Primitive3D::Cone) => build_cylinder_mesh(75.0, 150.0, 20, 0.0),
            Some(Primitive3D::Torus { radius, tube_radius }) => {
                build_torus_mesh((*radius as f64).max(12.0), (*tube_radius as f64).max(4.0), 24, 14)
            }
            Some(Primitive3D::Icosahedron) => build_icosahedron_mesh(85.0),
            Some(Primitive3D::ExtrudedText { text, depth }) => build_extruded_text_mesh(text, *depth),
            Some(Primitive3D::ObjMesh { obj_path }) => parse_obj_mesh(obj_path)
                .into_iter()
                .map(|v| Triangle3D { v })
                .collect(),
            None => build_plane_mesh(item.card_size[0].max(2.0) as f64, item.card_size[1].max(2.0) as f64, 2),
        };
        for tri in local_tris {
            world_tris.push(WorldTri {
                p: [
                    item.world_matrix.transform_point(tri.v[0].pos),
                    item.world_matrix.transform_point(tri.v[1].pos),
                    item.world_matrix.transform_point(tri.v[2].pos),
                ],
                n: [
                    transform_normal(&item.world_matrix, tri.v[0].normal),
                    transform_normal(&item.world_matrix, tri.v[1].normal),
                    transform_normal(&item.world_matrix, tri.v[2].normal),
                ],
                uv: [
                    [tri.v[0].u, tri.v[0].v],
                    [tri.v[1].u, tri.v[1].v],
                    [tri.v[2].u, tri.v[2].v],
                ],
                item,
                obj_id,
            });
        }
    }

    // Shadow map for PCF soft shadows
    let shadow_light = lights.iter().find(|l| l.casts_shadows && l.kind != LightKind::Ambient);
    let shadow_res = 256usize;
    let (shadow_basis, shadow_map) = if let Some(sl) = shadow_light {
        let mut l_cam = SceneCamera3D::default_for_comp(shadow_res as u32, shadow_res as u32);
        l_cam.position = sl.position;
        l_cam.target = camera.target;
        l_cam.fov_deg = if sl.kind == LightKind::Spot { sl.cone_angle_deg.max(30.0) } else { 60.0 };
        let mut sbasis = CameraBasis::from_preset(&l_cam, CameraViewPreset::ActiveCamera, shadow_res as u32, shadow_res as u32);
        if sl.kind == LightKind::Directional {
            sbasis.ortho_half_h = Some(420.0);
        }
        let mut smap = vec![f32::INFINITY; shadow_res * shadow_res];
        for wt in &world_tris {
            let c0 = sbasis.world_to_cam(wt.p[0]);
            let c1 = sbasis.world_to_cam(wt.p[1]);
            let c2 = sbasis.world_to_cam(wt.p[2]);
            if c0.z < 5.0 || c1.z < 5.0 || c2.z < 5.0 {
                continue;
            }
            let s0 = sbasis.project(c0, shadow_res as f32, shadow_res as f32);
            let s1 = sbasis.project(c1, shadow_res as f32, shadow_res as f32);
            let s2 = sbasis.project(c2, shadow_res as f32, shadow_res as f32);
            rasterize_depth_only(&mut smap, shadow_res, shadow_res, s0, s1, s2);
        }
        (Some(sbasis), smap)
    } else {
        (None, Vec::new())
    };

    let default_lights;
    let active_lights: &[SceneLight3D] = if lights.is_empty() {
        default_lights = [
            SceneLight3D {
                kind: LightKind::Ambient,
                position: Vec3::ZERO,
                direction: Vec3::ZERO,
                color: [1.0, 1.0, 1.0],
                intensity: 0.25,
                cone_angle_deg: 60.0,
                casts_shadows: false,
            },
            SceneLight3D {
                kind: LightKind::Directional,
                position: Vec3::new(camera.target.x + 300.0, camera.target.y - 400.0, 600.0),
                direction: Vec3::new(-0.4, 0.5, -0.8).normalize(),
                color: [1.0, 0.98, 0.94],
                intensity: 1.25,
                cone_angle_deg: 60.0,
                casts_shadows: false,
            },
        ];
        &default_lights
    } else {
        lights
    };

    let mut out = PixelBuffer::new(width, height);
    let mut zbuf = vec![f32::INFINITY; wu * hu];
    let mut aov_normals = vec![[0.0f32; 3]; wu * hu];
    let mut aov_ids = vec![0u32; wu * hu];
    let near_z = 8.0f64;

    for wt in &world_tris {
        let cv0 = ClipVert { p: wt.p[0], n: wt.n[0], c: basis.world_to_cam(wt.p[0]), uv: wt.uv[0], item: wt.item, obj_id: wt.obj_id };
        let cv1 = ClipVert { p: wt.p[1], n: wt.n[1], c: basis.world_to_cam(wt.p[1]), uv: wt.uv[1], item: wt.item, obj_id: wt.obj_id };
        let cv2 = ClipVert { p: wt.p[2], n: wt.n[2], c: basis.world_to_cam(wt.p[2]), uv: wt.uv[2], item: wt.item, obj_id: wt.obj_id };

        for ctri in clip_tri_near_z(cv0, cv1, cv2, near_z) {
            let s = [
                basis.project(ctri[0].c, wf, hf),
                basis.project(ctri[1].c, wf, hf),
                basis.project(ctri[2].c, wf, hf),
            ];
            let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[2][0] - s[0][0]) * (s[1][1] - s[0][1]);
            if area.abs() < 0.05 {
                continue;
            }
            let min_x = s[0][0].min(s[1][0]).min(s[2][0]).floor().max(0.0) as usize;
            let max_x = (s[0][0].max(s[1][0]).max(s[2][0]).ceil() as usize).min(wu - 1);
            let min_y = s[0][1].min(s[1][1]).min(s[2][1]).floor().max(0.0) as usize;
            let max_y = (s[0][1].max(s[1][1]).max(s[2][1]).ceil() as usize).min(hu - 1);
            let inv_area = 1.0 / area;

            if !(wt.item.wireframe || force_wireframe) {
                for py in min_y..=max_y {
                    let y = py as f32 + 0.5;
                    for px in min_x..=max_x {
                        let x = px as f32 + 0.5;
                        let w0 = ((s[1][0] - x) * (s[2][1] - y) - (s[2][0] - x) * (s[1][1] - y)) * inv_area;
                        let w1 = ((s[2][0] - x) * (s[0][1] - y) - (s[0][0] - x) * (s[2][1] - y)) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                            continue;
                        }
                        let inv_z = w0 / s[0][2] + w1 / s[1][2] + w2 / s[2][2];
                        if inv_z <= 1e-6 {
                            continue;
                        }
                        let depth = 1.0 / inv_z;
                        let idx = py * wu + px;
                        if depth >= zbuf[idx] {
                            continue;
                        }
                        let bw0 = (w0 / s[0][2]) * depth;
                        let bw1 = (w1 / s[1][2]) * depth;
                        let bw2 = (w2 / s[2][2]) * depth;
                        let u = ctri[0].uv[0] * bw0 + ctri[1].uv[0] * bw1 + ctri[2].uv[0] * bw2;
                        let v = ctri[0].uv[1] * bw0 + ctri[1].uv[1] * bw1 + ctri[2].uv[1] * bw2;

                        let mut albedo = ctri[0].item.base_color;
                        if let Some(tex) = &ctri[0].item.texture {
                            let tx = (u.clamp(0.0, 1.0) * (tex.width.saturating_sub(1)) as f32).clamp(0.0, tex.width as f32);
                            let ty = (v.clamp(0.0, 1.0) * (tex.height.saturating_sub(1)) as f32).clamp(0.0, tex.height as f32);
                            albedo = tex.sample_bilinear(tx, ty, true);
                            if albedo[3] <= 0.02 {
                                continue;
                            }
                            albedo[0] /= albedo[3];
                            albedo[1] /= albedo[3];
                            albedo[2] /= albedo[3];
                        }
                        zbuf[idx] = depth;

                        let wpos = Vec3::new(
                            ctri[0].p.x * bw0 as f64 + ctri[1].p.x * bw1 as f64 + ctri[2].p.x * bw2 as f64,
                            ctri[0].p.y * bw0 as f64 + ctri[1].p.y * bw1 as f64 + ctri[2].p.y * bw2 as f64,
                            ctri[0].p.z * bw0 as f64 + ctri[1].p.z * bw1 as f64 + ctri[2].p.z * bw2 as f64,
                        );
                        let mut nrm = Vec3::new(
                            ctri[0].n.x * bw0 as f64 + ctri[1].n.x * bw1 as f64 + ctri[2].n.x * bw2 as f64,
                            ctri[0].n.y * bw0 as f64 + ctri[1].n.y * bw1 as f64 + ctri[2].n.y * bw2 as f64,
                            ctri[0].n.z * bw0 as f64 + ctri[1].n.z * bw1 as f64 + ctri[2].n.z * bw2 as f64,
                        )
                        .normalize();
                        let view_dir = basis.eye.sub(wpos).normalize();
                        if nrm.dot(view_dir) < 0.0 {
                            nrm = nrm.scale(-1.0);
                        }

                        // 3x3 PCF soft shadows
                        let shadow_vis = if let Some(sb) = &shadow_basis {
                            let lc = sb.world_to_cam(wpos);
                            if lc.z > 5.0 {
                                let ls = sb.project(lc, shadow_res as f32, shadow_res as f32);
                                let cx = ls[0].round() as i32;
                                let cy = ls[1].round() as i32;
                                let mut hits = 0.0f32;
                                let mut total = 0.0f32;
                                for sy_o in -1..=1 {
                                    for sx_o in -1..=1 {
                                        let sx = cx + sx_o;
                                        let sy = cy + sy_o;
                                        if sx >= 0 && sx < shadow_res as i32 && sy >= 0 && sy < shadow_res as i32 {
                                            let stored = shadow_map[sy as usize * shadow_res + sx as usize];
                                            hits += if ls[2] - 8.0 > stored { 0.15 } else { 1.0 };
                                            total += 1.0;
                                        }
                                    }
                                }
                                if total > 0.0 { hits / total } else { 1.0 }
                            } else {
                                1.0
                            }
                        } else {
                            1.0
                        };

                        let metallic = ctri[0].item.metallic.clamp(0.0, 1.0);
                        let roughness = ctri[0].item.roughness.clamp(0.06, 0.98);
                        let albedo_rgb = [albedo[0], albedo[1], albedo[2]];
                        let refl = nrm.scale(2.0 * nrm.dot(view_dir)).sub(view_dir).normalize();
                        let env_ibl = sample_studio_ibl(refl, roughness);

                        let mut lit = [
                            albedo[0] * env_ibl[0] * (0.15 + metallic * 0.45),
                            albedo[1] * env_ibl[1] * (0.15 + metallic * 0.45),
                            albedo[2] * env_ibl[2] * (0.15 + metallic * 0.45),
                        ];
                        for light in active_lights {
                            match light.kind {
                                LightKind::Ambient => {
                                    let i = light.intensity;
                                    lit[0] += albedo[0] * light.color[0] * i;
                                    lit[1] += albedo[1] * light.color[1] * i;
                                    lit[2] += albedo[2] * light.color[2] * i;
                                }
                                LightKind::Directional | LightKind::Point | LightKind::Spot => {
                                    let (ldir, atten) = match light.kind {
                                        LightKind::Directional => (light.direction.scale(-1.0).normalize(), 1.0f32),
                                        LightKind::Point => {
                                            let d = light.position.sub(wpos);
                                            let dist = (d.length() / 400.0).max(0.25) as f32;
                                            (d.normalize(), 1.0 / (dist * dist * 0.4 + 0.6))
                                        }
                                        LightKind::Spot => {
                                            let d = light.position.sub(wpos);
                                            let ld = d.normalize();
                                            let cos_a = ld.scale(-1.0).dot(light.direction.normalize()) as f32;
                                            let cone = (light.cone_angle_deg.to_radians() * 0.5).cos();
                                            let spot = ((cos_a - cone) / (1.0 - cone).max(0.05)).clamp(0.0, 1.0);
                                            (ld, spot)
                                        }
                                        _ => unreachable!(),
                                    };
                                    let brdf = cook_torrance_brdf(nrm, view_dir, ldir, albedo_rgb, metallic, roughness);
                                    let vis = if light.casts_shadows { shadow_vis } else { 1.0 };
                                    let f = light.intensity * atten * vis;
                                    lit[0] += light.color[0] * f * brdf[0];
                                    lit[1] += light.color[1] * f * brdf[1];
                                    lit[2] += light.color[2] * f * brdf[2];
                                }
                            }
                        }

                        let a = albedo[3].clamp(0.0, 1.0);
                        out.data[idx] = [lit[0] * a, lit[1] * a, lit[2] * a, a];
                        aov_normals[idx] = [nrm.x as f32, nrm.y as f32, nrm.z as f32];
                        aov_ids[idx] = ctri[0].obj_id;
                    }
                }
            } else {
                let col = [
                    wt.item.base_color[0] * wt.item.base_color[3],
                    wt.item.base_color[1] * wt.item.base_color[3],
                    wt.item.base_color[2] * wt.item.base_color[3],
                    wt.item.base_color[3],
                ];
                draw_line_z(&mut out, &mut zbuf, wu, hu, s[0], s[1], col);
                draw_line_z(&mut out, &mut zbuf, wu, hu, s[1], s[2], col);
                draw_line_z(&mut out, &mut zbuf, wu, hu, s[2], s[0], col);
            }
        }
    }

    if camera.depth_of_field && camera.aperture > 0.02 {
        let rad = (camera.aperture * 14.0).clamp(1.0, 24.0);
        let blurred = gaussian_blur(&out, rad, rad, true);
        let focus = camera.focus_distance.max(10.0);
        for (i, px) in out.data.iter_mut().enumerate() {
            let z = zbuf[i];
            if z.is_finite() {
                let coc = (((z - focus).abs() / focus) * camera.aperture * 3.0).clamp(0.0, 1.0);
                let b = blurred.data[i];
                px[0] = px[0] + (b[0] - px[0]) * coc;
                px[1] = px[1] + (b[1] - px[1]) * coc;
                px[2] = px[2] + (b[2] - px[2]) * coc;
                px[3] = px[3] + (b[3] - px[3]) * coc;
            }
        }
    }

    Scene3dAovOutput {
        rgba: out,
        depth: zbuf,
        normals: aov_normals,
        object_ids: aov_ids,
    }
}

fn rasterize_depth_only(zbuf: &mut [f32], w: usize, h: usize, s0: [f32; 3], s1: [f32; 3], s2: [f32; 3]) {
    let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s2[0] - s0[0]) * (s1[1] - s0[1]);
    if area.abs() < 0.05 {
        return;
    }
    let inv = 1.0 / area;
    let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as usize;
    let max_x = (s0[0].max(s1[0]).max(s2[0]).ceil() as usize).min(w - 1);
    let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as usize;
    let max_y = (s0[1].max(s1[1]).max(s2[1]).ceil() as usize).min(h - 1);
    for py in min_y..=max_y {
        let y = py as f32 + 0.5;
        for px in min_x..=max_x {
            let x = px as f32 + 0.5;
            let w0 = ((s1[0] - x) * (s2[1] - y) - (s2[0] - x) * (s1[1] - y)) * inv;
            let w1 = ((s2[0] - x) * (s0[1] - y) - (s0[0] - x) * (s2[1] - y)) * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                let d = s0[2] * w0 + s1[2] * w1 + s2[2] * w2;
                let idx = py * w + px;
                if d < zbuf[idx] {
                    zbuf[idx] = d;
                }
            }
        }
    }
}

fn draw_line_z(
    buf: &mut PixelBuffer,
    zbuf: &mut [f32],
    w: usize,
    h: usize,
    a: [f32; 3],
    b: [f32; 3],
    col: [f32; 4],
) {
    let steps = ((a[0] - b[0]).abs().max((a[1] - b[1]).abs()).ceil() as usize).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (a[0] + (b[0] - a[0]) * t).round() as i32;
        let y = (a[1] + (b[1] - a[1]) * t).round() as i32;
        let z = a[2] + (b[2] - a[2]) * t;
        if x >= 0 && x < w as i32 && y >= 0 && y < h as i32 {
            let idx = y as usize * w + x as usize;
            if z <= zbuf[idx] + 2.0 {
                zbuf[idx] = z;
                buf.data[idx] = col;
            }
        }
    }
}

