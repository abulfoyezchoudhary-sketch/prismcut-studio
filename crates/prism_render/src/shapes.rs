//! Vector Shape Layers (`Rectangle`, `Ellipse`, `Polygon`, `Star`, `CustomPath`),
//! Trim Paths, ZigZag, Repeaters, Gradients, and SVG `d` path parser using `vello_cpu`.

use crate::pixmap_to_linear_buffer;
use prism_color::PixelBuffer;
use prism_math::Vec2;
use prism_project::{MaskVertex, ShapeKind, ShapeLayerSpec};
use vello_cpu::color::{AlphaColor, Srgb};
use vello_cpu::kurbo::{
    Affine, BezPath, Ellipse, ParamCurve, ParamCurveArclen, PathEl, PathSeg, Point, RoundedRect,
    Shape, Stroke,
};
use vello_cpu::peniko::{ColorStop, ColorStops, Extend, Gradient, LinearGradientPosition};
use vello_cpu::{Pixmap, RenderContext, Resources};

fn linear_rgba_to_vello_srgb(c: [f32; 4]) -> AlphaColor<Srgb> {
    use prism_color::linear_to_srgb;
    AlphaColor::new([
        linear_to_srgb(c[0].clamp(0.0, 1.0)),
        linear_to_srgb(c[1].clamp(0.0, 1.0)),
        linear_to_srgb(c[2].clamp(0.0, 1.0)),
        c[3].clamp(0.0, 1.0),
    ])
}

/// Parses multi-subpath SVG path `d` commands (`M/m/L/l/H/h/V/v/Q/q/C/c/Z/z`)
/// into separate normalized `MaskVertex` contour vectors.
pub fn parse_svg_paths_multi(d: &str, canvas_w: f64, canvas_h: f64) -> Vec<Vec<MaskVertex>> {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in d.chars() {
        if ch.is_ascii_alphabetic() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch == ',' || ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            if ch == '-' && !cur.is_empty() && !cur.ends_with('e') && !cur.ends_with('E') {
                tokens.push(std::mem::take(&mut cur));
            }
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }

    let nw = canvas_w.max(1.0);
    let nh = canvas_h.max(1.0);
    let mut subpaths: Vec<Vec<MaskVertex>> = Vec::new();
    let mut verts: Vec<MaskVertex> = Vec::new();
    let mut idx = 0usize;
    let mut pos = Vec2::ZERO;
    let mut start_pos = Vec2::ZERO;
    let mut cmd = ' ';

    let next_f = |tokens: &[String], i: &mut usize| -> Option<f64> {
        let v = tokens.get(*i)?.parse::<f64>().ok()?;
        *i += 1;
        Some(v)
    };

    while idx < tokens.len() {
        if tokens[idx].len() == 1 && tokens[idx].chars().next().unwrap().is_ascii_alphabetic() {
            cmd = tokens[idx].chars().next().unwrap();
            idx += 1;
            if cmd == 'Z' || cmd == 'z' {
                pos = start_pos;
                if !verts.is_empty() {
                    subpaths.push(std::mem::take(&mut verts));
                }
                continue;
            }
        }
        match cmd {
            'M' | 'L' => {
                if let (Some(x), Some(y)) = (next_f(&tokens, &mut idx), next_f(&tokens, &mut idx)) {
                    if cmd == 'M' && !verts.is_empty() {
                        subpaths.push(std::mem::take(&mut verts));
                    }
                    pos = Vec2::new(x, y);
                    if cmd == 'M' {
                        start_pos = pos;
                        cmd = 'L';
                    }
                    verts.push(MaskVertex {
                        pos: Vec2::new(pos.x / nw, pos.y / nh),
                        in_tangent: Vec2::ZERO,
                        out_tangent: Vec2::ZERO,
                    });
                } else {
                    break;
                }
            }
            'm' | 'l' => {
                if let (Some(dx), Some(dy)) = (next_f(&tokens, &mut idx), next_f(&tokens, &mut idx)) {
                    if cmd == 'm' && !verts.is_empty() {
                        subpaths.push(std::mem::take(&mut verts));
                    }
                    pos = Vec2::new(pos.x + dx, pos.y + dy);
                    if cmd == 'm' {
                        start_pos = pos;
                        cmd = 'l';
                    }
                    verts.push(MaskVertex {
                        pos: Vec2::new(pos.x / nw, pos.y / nh),
                        in_tangent: Vec2::ZERO,
                        out_tangent: Vec2::ZERO,
                    });
                } else {
                    break;
                }
            }
            'H' => {
                if let Some(x) = next_f(&tokens, &mut idx) {
                    pos.x = x;
                    verts.push(MaskVertex { pos: Vec2::new(pos.x / nw, pos.y / nh), in_tangent: Vec2::ZERO, out_tangent: Vec2::ZERO });
                } else { break; }
            }
            'h' => {
                if let Some(dx) = next_f(&tokens, &mut idx) {
                    pos.x += dx;
                    verts.push(MaskVertex { pos: Vec2::new(pos.x / nw, pos.y / nh), in_tangent: Vec2::ZERO, out_tangent: Vec2::ZERO });
                } else { break; }
            }
            'V' => {
                if let Some(y) = next_f(&tokens, &mut idx) {
                    pos.y = y;
                    verts.push(MaskVertex { pos: Vec2::new(pos.x / nw, pos.y / nh), in_tangent: Vec2::ZERO, out_tangent: Vec2::ZERO });
                } else { break; }
            }
            'v' => {
                if let Some(dy) = next_f(&tokens, &mut idx) {
                    pos.y += dy;
                    verts.push(MaskVertex { pos: Vec2::new(pos.x / nw, pos.y / nh), in_tangent: Vec2::ZERO, out_tangent: Vec2::ZERO });
                } else { break; }
            }
            'Q' | 'q' => {
                let rel = cmd == 'q';
                if let (Some(qx), Some(qy), Some(x), Some(y)) = (
                    next_f(&tokens, &mut idx), next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx), next_f(&tokens, &mut idx),
                ) {
                    let base = if rel { pos } else { Vec2::ZERO };
                    let qp = Vec2::new(base.x + qx, base.y + qy);
                    let end = Vec2::new(base.x + x, base.y + y);
                    // Degree-elevate quadratic Bezier to exact cubic handles
                    let c1 = Vec2::new(pos.x + (2.0 / 3.0) * (qp.x - pos.x), pos.y + (2.0 / 3.0) * (qp.y - pos.y));
                    let c2 = Vec2::new(end.x + (2.0 / 3.0) * (qp.x - end.x), end.y + (2.0 / 3.0) * (qp.y - end.y));
                    if let Some(prev) = verts.last_mut() {
                        prev.out_tangent = Vec2::new((c1.x - pos.x) / nw, (c1.y - pos.y) / nh);
                    }
                    verts.push(MaskVertex {
                        pos: Vec2::new(end.x / nw, end.y / nh),
                        in_tangent: Vec2::new((c2.x - end.x) / nw, (c2.y - end.y) / nh),
                        out_tangent: Vec2::ZERO,
                    });
                    pos = end;
                } else { break; }
            }
            'C' | 'c' => {
                let rel = cmd == 'c';
                if let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    next_f(&tokens, &mut idx), next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx), next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx), next_f(&tokens, &mut idx),
                ) {
                    let base = if rel { pos } else { Vec2::ZERO };
                    let c1 = Vec2::new(base.x + x1, base.y + y1);
                    let c2 = Vec2::new(base.x + x2, base.y + y2);
                    let end = Vec2::new(base.x + x, base.y + y);
                    if let Some(prev) = verts.last_mut() {
                        prev.out_tangent = Vec2::new((c1.x - pos.x) / nw, (c1.y - pos.y) / nh);
                    }
                    verts.push(MaskVertex {
                        pos: Vec2::new(end.x / nw, end.y / nh),
                        in_tangent: Vec2::new((c2.x - end.x) / nw, (c2.y - end.y) / nh),
                        out_tangent: Vec2::ZERO,
                    });
                    pos = end;
                } else { break; }
            }
            _ => break,
        }
    }
    if !verts.is_empty() {
        subpaths.push(verts);
    }
    subpaths
}

/// Parses SVG path `d` commands (`M/m/L/l/H/h/V/v/Q/q/C/c/Z/z`) into normalized `MaskVertex` points.
pub fn parse_svg_path(d: &str, canvas_w: f64, canvas_h: f64) -> Vec<MaskVertex> {
    parse_svg_paths_multi(d, canvas_w, canvas_h)
        .into_iter()
        .flatten()
        .collect()
}

/// Applies Trim Paths `[trim_start, trim_end]` + `trim_offset` to any `BezPath`.
pub fn trim_bezpath(path: &BezPath, trim_start: f32, trim_end: f32, trim_offset: f32) -> BezPath {
    let lo = trim_start.clamp(0.0, 1.0) as f64;
    let hi = trim_end.clamp(0.0, 1.0) as f64;
    if (lo - 0.0).abs() < 1e-4 && (hi - 1.0).abs() < 1e-4 {
        return path.clone();
    }
    let segs: Vec<PathSeg> = path.segments().collect();
    if segs.is_empty() || hi <= lo + 1e-5 {
        return BezPath::new();
    }
    let lengths: Vec<f64> = segs.iter().map(|s| s.arclen(0.1).max(1e-4)).collect();
    let total: f64 = lengths.iter().sum();
    if total <= 1e-4 {
        return BezPath::new();
    }

    let off = (trim_offset as f64).rem_euclid(1.0);
    let s0 = (lo + off).clamp(0.0, 2.0);
    let s1 = (hi + off).clamp(0.0, 2.0);
    let ranges: Vec<(f64, f64)> = if s1 <= 1.0 {
        vec![(s0 * total, s1 * total)]
    } else if s0 >= 1.0 {
        vec![((s0 - 1.0) * total, (s1 - 1.0) * total)]
    } else {
        vec![(s0 * total, total), (0.0, (s1 - 1.0) * total)]
    };

    let mut out = BezPath::new();
    for (r_start, r_end) in ranges {
        let mut cursor = 0.0f64;
        let mut started = false;
        for (seg, &len) in segs.iter().zip(lengths.iter()) {
            let next_c = cursor + len;
            let a = r_start.max(cursor);
            let b = r_end.min(next_c);
            if b > a + 1e-4 {
                let u0 = ((a - cursor) / len).clamp(0.0, 1.0);
                let u1 = ((b - cursor) / len).clamp(0.0, 1.0);
                let sub = seg.subsegment(u0..u1);
                if !started {
                    out.move_to(sub.start());
                    started = true;
                }
                match sub {
                    PathSeg::Line(l) => out.line_to(l.p1),
                    PathSeg::Quad(q) => out.quad_to(q.p1, q.p2),
                    PathSeg::Cubic(c) => out.curve_to(c.p1, c.p2, c.p3),
                }
            }
            cursor = next_c;
        }
    }
    out
}

/// Subdivides a `BezPath` with sawtooth ZigZag peaks if `ridges > 0 && size_px > 0`.
fn apply_zigzag(path: &BezPath, ridges: u32, size_px: f32) -> BezPath {
    if ridges == 0 || size_px.abs() < 0.25 {
        return path.clone();
    }
    let mut out = BezPath::new();
    let steps = ridges.clamp(1, 32) as usize * 2;
    let amp = size_px as f64;
    let mut started = false;
    let mut sign = 1.0f64;
    for seg in path.segments() {
        let len = seg.arclen(0.5).max(1.0);
        for i in 0..steps {
            let u0 = i as f64 / steps as f64;
            let u1 = (i + 1) as f64 / steps as f64;
            let p0 = seg.eval(u0);
            let p1 = seg.eval(u1);
            let mid = seg.eval((u0 + u1) * 0.5);
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let d = (dx * dx + dy * dy).sqrt().max(1e-4);
            let nx = -dy / d;
            let ny = dx / d;
            let peak = Point::new(mid.x + nx * amp * sign * (len / 200.0).min(1.5), mid.y + ny * amp * sign * (len / 200.0).min(1.5));
            if !started {
                out.move_to(p0);
                started = true;
            }
            out.line_to(peak);
            out.line_to(p1);
            sign = -sign;
        }
    }
    out
}

/// Splits a `BezPath` into `(points, closed)` polylines by flattening curved segments.
fn bezpath_to_polylines(path: &BezPath, tolerance: f64) -> Vec<(Vec<Point>, bool)> {
    let mut contours: Vec<(Vec<Point>, bool)> = Vec::new();
    let mut cur: Vec<Point> = Vec::new();
    let mut cur_closed = false;
    vello_cpu::kurbo::flatten(path.iter(), tolerance, |el| match el {
        PathEl::MoveTo(p) => {
            if !cur.is_empty() {
                contours.push((std::mem::take(&mut cur), cur_closed));
            }
            cur.push(p);
            cur_closed = false;
        }
        PathEl::LineTo(p) => {
            if cur.last().is_none_or(|prev| prev.distance(p) > 1e-4) {
                cur.push(p);
            }
        }
        PathEl::ClosePath => {
            cur_closed = true;
            if cur.len() > 1 && cur.first().unwrap().distance(*cur.last().unwrap()) < 1e-4 {
                cur.pop();
            }
            if !cur.is_empty() {
                contours.push((std::mem::take(&mut cur), true));
            }
            cur_closed = false;
        }
        _ => {}
    });
    if !cur.is_empty() {
        contours.push((cur, cur_closed));
    }
    contours
}

/// Splits a `BezPath` into separate subpaths preserving curve segments.
fn split_bezpath_subpaths(path: &BezPath) -> Vec<BezPath> {
    let mut subs = Vec::new();
    let mut cur = BezPath::new();
    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                if !cur.elements().is_empty() {
                    subs.push(std::mem::take(&mut cur));
                }
                cur.move_to(p);
            }
            PathEl::LineTo(p) => cur.line_to(p),
            PathEl::QuadTo(p1, p2) => cur.quad_to(p1, p2),
            PathEl::CurveTo(p1, p2, p3) => cur.curve_to(p1, p2, p3),
            PathEl::ClosePath => {
                cur.close_path();
                subs.push(std::mem::take(&mut cur));
            }
        }
    }
    if !cur.elements().is_empty() {
        subs.push(cur);
    }
    subs
}

/// Smooth corner filleting (`bevel/quadratic` subdivision) on polygon/path vertices.
fn apply_round_corners(path: &BezPath, radius_px: f32) -> BezPath {
    if radius_px <= 0.25 {
        return path.clone();
    }
    let contours = bezpath_to_polylines(path, 0.35);
    let mut out = BezPath::new();
    let r_req = radius_px as f64;
    for (pts, closed) in contours {
        let n = pts.len();
        if n < 3 {
            for (i, p) in pts.iter().enumerate() {
                if i == 0 { out.move_to(*p); } else { out.line_to(*p); }
            }
            if closed && n >= 2 { out.close_path(); }
            continue;
        }
        for i in 0..n {
            if !closed && (i == 0 || i == n - 1) {
                if i == 0 { out.move_to(pts[0]); } else { out.line_to(pts[n - 1]); }
                continue;
            }
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let vx0 = prev.x - curr.x;
            let vy0 = prev.y - curr.y;
            let l0 = (vx0 * vx0 + vy0 * vy0).sqrt();
            let vx1 = next.x - curr.x;
            let vy1 = next.y - curr.y;
            let l1 = (vx1 * vx1 + vy1 * vy1).sqrt();
            if l0 < 1e-4 || l1 < 1e-4 {
                if i == 0 { out.move_to(curr); } else { out.line_to(curr); }
                continue;
            }
            let d = r_req.min(l0 * 0.45).min(l1 * 0.45);
            let a = Point::new(curr.x + (vx0 / l0) * d, curr.y + (vy0 / l0) * d);
            let b = Point::new(curr.x + (vx1 / l1) * d, curr.y + (vy1 / l1) * d);
            if i == 0 {
                out.move_to(a);
            } else {
                out.line_to(a);
            }
            out.quad_to(curr, b);
        }
        if closed {
            out.close_path();
        }
    }
    out
}

/// Normal extrusion / inset of contours using miter-clamped vertex normals.
fn apply_offset_path(path: &BezPath, offset_px: f32) -> BezPath {
    if offset_px.abs() <= 0.1 {
        return path.clone();
    }
    let contours = bezpath_to_polylines(path, 0.35);
    let mut out = BezPath::new();
    let off = offset_px as f64;
    for (pts, closed) in contours {
        let n = pts.len();
        if n < 2 {
            continue;
        }
        // Signed area determines contour winding so +offset always expands outward.
        let mut area2 = 0.0f64;
        for i in 0..n {
            let p = pts[i];
            let q = pts[(i + 1) % n];
            area2 += p.x * q.y - q.x * p.y;
        }
        let winding_sign = if area2 >= 0.0 { 1.0 } else { -1.0 };

        for i in 0..n {
            let prev = if closed { pts[(i + n - 1) % n] } else if i > 0 { pts[i - 1] } else { pts[0] };
            let curr = pts[i];
            let next = if closed { pts[(i + 1) % n] } else if i + 1 < n { pts[i + 1] } else { pts[n - 1] };

            let edge_normal = |a: Point, b: Point| -> (f64, f64) {
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let len = (dx * dx + dy * dy).sqrt().max(1e-6);
                // In Y-down screen coordinates, CW (area2 > 0) has outward normal (dy, -dx).
                (winding_sign * (dy / len), -winding_sign * (dx / len))
            };

            let (n0x, n0y) = if i > 0 || closed { edge_normal(prev, curr) } else { edge_normal(curr, next) };
            let (n1x, n1y) = if i + 1 < n || closed { edge_normal(curr, next) } else { edge_normal(prev, curr) };

            let mx = n0x + n1x;
            let my = n0y + n1y;
            let mlen = (mx * mx + my * my).sqrt();
            let (nx, ny, miter) = if mlen > 1e-4 {
                let ux = mx / mlen;
                let uy = my / mlen;
                let dot = (ux * n0x + uy * n0y).max(0.35);
                (ux, uy, (1.0 / dot).min(2.8))
            } else {
                (n0x, n0y, 1.0)
            };

            let p_off = Point::new(curr.x + nx * off * miter, curr.y + ny * off * miter);
            if i == 0 {
                out.move_to(p_off);
            } else {
                out.line_to(p_off);
            }
        }
        if closed {
            out.close_path();
        }
    }
    out
}

/// AE Pucker & Bloat: radial curve pull/push per vertex and segment handles relative to centroid.
fn apply_pucker_bloat(path: &BezPath, amount: f32) -> BezPath {
    if amount.abs() <= 1e-3 {
        return path.clone();
    }
    let a = (amount as f64).clamp(-2.0, 2.0);
    let bb = path.bounding_box();
    let cx = (bb.x0 + bb.x1) * 0.5;
    let cy = (bb.y0 + bb.y1) * 0.5;
    let pull_pt = |p: Point, scale: f64| -> Point {
        Point::new(cx + (p.x - cx) * scale, cy + (p.y - cy) * scale)
    };
    let anchor_scale = 1.0 - 0.25 * a;
    let handle_scale = 1.0 + 0.65 * a;

    let mut out = BezPath::new();
    for sub in split_bezpath_subpaths(path) {
        let mut started = false;
        let is_closed = sub.elements().iter().any(|e| matches!(e, PathEl::ClosePath));
        for seg in sub.segments() {
            let p0 = pull_pt(seg.start(), anchor_scale);
            let p1 = pull_pt(seg.end(), anchor_scale);
            let (c1, c2) = match seg {
                PathSeg::Line(l) => {
                    let q1 = l.p0.lerp(l.p1, 1.0 / 3.0);
                    let q2 = l.p0.lerp(l.p1, 2.0 / 3.0);
                    (pull_pt(q1, handle_scale), pull_pt(q2, handle_scale))
                }
                PathSeg::Quad(q) => {
                    let c1 = Point::new(
                        q.p0.x + (2.0 / 3.0) * (q.p1.x - q.p0.x),
                        q.p0.y + (2.0 / 3.0) * (q.p1.y - q.p0.y),
                    );
                    let c2 = Point::new(
                        q.p2.x + (2.0 / 3.0) * (q.p1.x - q.p2.x),
                        q.p2.y + (2.0 / 3.0) * (q.p1.y - q.p2.y),
                    );
                    (pull_pt(c1, handle_scale), pull_pt(c2, handle_scale))
                }
                PathSeg::Cubic(c) => (pull_pt(c.p1, handle_scale), pull_pt(c.p2, handle_scale)),
            };
            if !started {
                out.move_to(p0);
                started = true;
            }
            out.curve_to(c1, c2, p1);
        }
        if is_closed && started {
            out.close_path();
        }
    }
    out
}

/// Distance-weighted angular rotation around shape centroid.
fn apply_twist(path: &BezPath, twist_deg: f32) -> BezPath {
    if twist_deg.abs() <= 0.1 {
        return path.clone();
    }
    let bb = path.bounding_box();
    let cx = (bb.x0 + bb.x1) * 0.5;
    let cy = (bb.y0 + bb.y1) * 0.5;
    let r_max = ((bb.width() * 0.5).hypot(bb.height() * 0.5)).max(1.0);
    let max_rad = (twist_deg as f64).to_radians();

    let rot_pt = |p: Point| -> Point {
        let dx = p.x - cx;
        let dy = p.y - cy;
        let r = (dx * dx + dy * dy).sqrt();
        let theta = max_rad * (r / r_max);
        let (s, c) = theta.sin_cos();
        Point::new(cx + dx * c - dy * s, cy + dx * s + dy * c)
    };

    let mut out = BezPath::new();
    for sub in split_bezpath_subpaths(path) {
        let mut started = false;
        let is_closed = sub.elements().iter().any(|e| matches!(e, PathEl::ClosePath));
        for seg in sub.segments() {
            // Subdivide segments so straight edges spiral smoothly instead of staying linear chords.
            let steps = 4usize;
            for i in 0..steps {
                let u0 = i as f64 / steps as f64;
                let u1 = (i + 1) as f64 / steps as f64;
                let s = seg.subsegment(u0..u1);
                if !started {
                    out.move_to(rot_pt(s.start()));
                    started = true;
                }
                match s {
                    PathSeg::Line(l) => out.line_to(rot_pt(l.p1)),
                    PathSeg::Quad(q) => out.quad_to(rot_pt(q.p1), rot_pt(q.p2)),
                    PathSeg::Cubic(c) => out.curve_to(rot_pt(c.p1), rot_pt(c.p2), rot_pt(c.p3)),
                }
            }
        }
        if is_closed && started {
            out.close_path();
        }
    }
    out
}

/// Deterministic time-seeded multi-octave displacement along edge normals.
fn apply_wiggle_paths(path: &BezPath, wiggle_amt: f32, time_sec: f64) -> BezPath {
    if wiggle_amt.abs() <= 0.05 {
        return path.clone();
    }
    let amp = wiggle_amt as f64;
    let contours = bezpath_to_polylines(path, 0.35);
    let mut out = BezPath::new();
    let mut v_seed = 0usize;

    for (pts, closed) in contours {
        if pts.len() < 2 {
            continue;
        }
        // Subdivide long edges so wiggle produces crisp multi-octave detail.
        let mut dense: Vec<Point> = Vec::new();
        let edge_count = if closed { pts.len() } else { pts.len() - 1 };
        for i in 0..edge_count {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            let seg_steps = ((a.distance(b) / 14.0).ceil() as usize).clamp(1, 16);
            for s in 0..seg_steps {
                dense.push(a.lerp(b, s as f64 / seg_steps as f64));
            }
        }
        if !closed {
            dense.push(*pts.last().unwrap());
        }

        let n = dense.len();
        for i in 0..n {
            let prev = if closed { dense[(i + n - 1) % n] } else if i > 0 { dense[i - 1] } else { dense[0] };
            let curr = dense[i];
            let next = if closed { dense[(i + 1) % n] } else if i + 1 < n { dense[i + 1] } else { dense[n - 1] };
            let tx = next.x - prev.x;
            let ty = next.y - prev.y;
            let tlen = (tx * tx + ty * ty).sqrt().max(1e-5);
            let nx = -ty / tlen;
            let ny = tx / tlen;

            let idx_f = (v_seed + i) as f64;
            let n1 = (idx_f * 1.731 + time_sec * 3.17).sin();
            let n2 = (idx_f * 3.917 - time_sec * 5.71).sin();
            let n3 = (idx_f * 7.139 + time_sec * 9.31).cos();
            let disp = amp * (0.60 * n1 + 0.30 * n2 + 0.10 * n3);
            let displaced = Point::new(curr.x + nx * disp, curr.y + ny * disp);
            if i == 0 {
                out.move_to(displaced);
            } else {
                out.line_to(displaced);
            }
        }
        if closed {
            out.close_path();
        }
        v_seed += n + 17;
    }
    out
}

/// Builds the base `kurbo::BezPath` for `ShapeLayerSpec` centered around `(width/2, height/2)` at `time_sec`.
pub fn shape_spec_to_bezpath_at(
    spec: &ShapeLayerSpec,
    canvas_w: u32,
    canvas_h: u32,
    time_sec: f64,
) -> BezPath {
    let cx = canvas_w as f64 * 0.5;
    let cy = canvas_h as f64 * 0.5;
    let hw = (spec.size[0] as f64 * 0.5).max(1.0);
    let hh = (spec.size[1] as f64 * 0.5).max(1.0);
    let mut base = match spec.kind {
        ShapeKind::Rectangle => {
            RoundedRect::new(cx - hw, cy - hh, cx + hw, cy + hh, spec.corner_radius.max(0.0) as f64)
                .to_path(0.2)
        }
        ShapeKind::Ellipse => Ellipse::new((cx, cy), (hw, hh), 0.0).to_path(0.2),
        ShapeKind::Polygon | ShapeKind::Star => {
            let pts = spec.points.max(3) as usize;
            let is_star = spec.kind == ShapeKind::Star;
            let total = if is_star { pts * 2 } else { pts };
            let inner = spec.inner_radius_ratio.clamp(0.1, 0.95) as f64;
            let mut p = BezPath::new();
            for i in 0..total {
                let ang = (i as f64 / total as f64) * std::f64::consts::TAU - std::f64::consts::FRAC_PI_2;
                let r_scale = if is_star && i % 2 == 1 { inner } else { 1.0 };
                let x = cx + ang.cos() * hw * r_scale;
                let y = cy + ang.sin() * hh * r_scale;
                if i == 0 {
                    p.move_to((x, y));
                } else {
                    p.line_to((x, y));
                }
            }
            p.close_path();
            p
        }
        ShapeKind::CustomPath => {
            let mut p = BezPath::new();
            let n = spec.path.len();
            if n >= 2 {
                let wf = canvas_w as f64;
                let hf = canvas_h as f64;
                p.move_to((spec.path[0].pos.x * wf, spec.path[0].pos.y * hf));
                for i in 0..n {
                    let a = &spec.path[i];
                    let b = &spec.path[(i + 1) % n];
                    if a.out_tangent.length() > 1e-6 || b.in_tangent.length() > 1e-6 {
                        p.curve_to(
                            ((a.pos.x + a.out_tangent.x) * wf, (a.pos.y + a.out_tangent.y) * hf),
                            ((b.pos.x + b.in_tangent.x) * wf, (b.pos.y + b.in_tangent.y) * hf),
                            (b.pos.x * wf, b.pos.y * hf),
                        );
                    } else if i + 1 < n {
                        p.line_to((b.pos.x * wf, b.pos.y * hf));
                    }
                }
                if n >= 3 {
                    p.close_path();
                }
            } else {
                p = RoundedRect::new(cx - hw, cy - hh, cx + hw, cy + hh, 8.0).to_path(0.2);
            }
            p
        }
    };

    if spec.round_corners_px > 0.25 {
        base = apply_round_corners(&base, spec.round_corners_px);
    }
    if spec.offset_px.abs() > 0.1 {
        base = apply_offset_path(&base, spec.offset_px);
    }
    if spec.pucker_bloat.abs() > 1e-3 {
        base = apply_pucker_bloat(&base, spec.pucker_bloat);
    }
    if spec.twist_deg.abs() > 0.1 {
        base = apply_twist(&base, spec.twist_deg);
    }
    if spec.wiggle_paths.abs() > 0.05 {
        base = apply_wiggle_paths(&base, spec.wiggle_paths, time_sec);
    }
    if spec.zigzag_ridges > 0 && spec.zigzag_size_px.abs() > 0.25 {
        base = apply_zigzag(&base, spec.zigzag_ridges, spec.zigzag_size_px);
    }
    trim_bezpath(&base, spec.trim_start, spec.trim_end, spec.trim_offset)
}

/// Builds the base `kurbo::BezPath` for `ShapeLayerSpec` centered around `(width/2, height/2)`.
pub fn shape_spec_to_bezpath(spec: &ShapeLayerSpec, canvas_w: u32, canvas_h: u32) -> BezPath {
    shape_spec_to_bezpath_at(spec, canvas_w, canvas_h, spec.trim_offset as f64)
}

fn rasterize_path_mask(path: &BezPath, tx: f64, ty: f64, width: u32, height: u32, stroke_width: Option<f64>) -> Vec<f32> {
    let mut ctx = RenderContext::new(width as u16, height as u16);
    ctx.set_transform(Affine::translate((tx, ty)));
    ctx.set_paint(AlphaColor::<Srgb>::WHITE);
    if let Some(sw) = stroke_width {
        ctx.set_stroke(Stroke::new(sw));
        ctx.stroke_path(path);
    } else {
        ctx.fill_path(path);
    }
    ctx.flush();
    let mut pix = Pixmap::new(width as u16, height as u16);
    let mut res = Resources::new();
    ctx.render(&mut pix, &mut res);
    pix.data().iter().map(|px| px.a as f32 / 255.0).collect()
}

fn combine_boolean_mask(dst: &mut [f32], src: &[f32], merge_mode: u8) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = match merge_mode {
            1 => d.max(s),                              // Add / Union
            2 => (*d * (1.0 - s)).clamp(0.0, 1.0),      // Subtract
            3 => (*d * s).clamp(0.0, 1.0),              // Intersect
            4 => (*d * (1.0 - s) + s * (1.0 - *d)).clamp(0.0, 1.0), // Exclude / XOR
            _ => (s + *d * (1.0 - s)).clamp(0.0, 1.0),  // Normal Over
        };
    }
}

/// Rasterizes a `ShapeLayerSpec` at `time_sec` with all AE path operators, Fill/Gradient, Stroke,
/// Boolean Merge Mode, and Repeater into linear `PixelBuffer`.
pub fn rasterize_shape_layer_at(
    spec: &ShapeLayerSpec,
    width: u32,
    height: u32,
    time_sec: f64,
) -> PixelBuffer {
    if width == 0 || height == 0 {
        return PixelBuffer::new(1, 1);
    }
    let path = shape_spec_to_bezpath_at(spec, width, height, time_sec);
    if path.elements().is_empty() {
        return PixelBuffer::new(width, height);
    }

    let copies = spec.repeater_copies.clamp(1, 24);
    let is_trimmed = spec.trim_start > 1e-3 || spec.trim_end < 1.0 - 1e-3;
    let bbox = path.bounding_box();

    // Boolean Merge Path compositing across repeater copies or multi-subpath contours when merge_mode != 0.
    if spec.merge_mode != 0 {
        let subpaths = split_bezpath_subpaths(&path);
        let has_multi_operands = copies > 1 || subpaths.len() > 1;
        if has_multi_operands {
            let len = (width as usize) * (height as usize);
            let mut fill_mask = vec![0.0f32; len];
            let mut stroke_mask = vec![0.0f32; len];
            let mut first = true;

            if copies > 1 {
                for c in 0..copies {
                    let tx = spec.repeater_offset[0] as f64 * c as f64;
                    let ty = spec.repeater_offset[1] as f64 * c as f64;
                    if spec.fill_enabled && !is_trimmed {
                        let m = rasterize_path_mask(&path, tx, ty, width, height, None);
                        if first { fill_mask = m; } else { combine_boolean_mask(&mut fill_mask, &m, spec.merge_mode); }
                    }
                    if spec.stroke_enabled && spec.stroke_width_px > 0.1 {
                        let m = rasterize_path_mask(&path, tx, ty, width, height, Some(spec.stroke_width_px as f64));
                        if first { stroke_mask = m; } else { combine_boolean_mask(&mut stroke_mask, &m, spec.merge_mode); }
                    }
                    first = false;
                }
            } else {
                for sub in &subpaths {
                    if spec.fill_enabled && !is_trimmed {
                        let m = rasterize_path_mask(sub, 0.0, 0.0, width, height, None);
                        if first { fill_mask = m; } else { combine_boolean_mask(&mut fill_mask, &m, spec.merge_mode); }
                    }
                    if spec.stroke_enabled && spec.stroke_width_px > 0.1 {
                        let m = rasterize_path_mask(sub, 0.0, 0.0, width, height, Some(spec.stroke_width_px as f64));
                        if first { stroke_mask = m; } else { combine_boolean_mask(&mut stroke_mask, &m, spec.merge_mode); }
                    }
                    first = false;
                }
            }

            let mut out = PixelBuffer::new(width, height);
            let bw = (bbox.x1 - bbox.x0).max(1.0);
            let bh = (bbox.y1 - bbox.y0).max(1.0);
            for y in 0..height {
                for x in 0..width {
                    let idx = (y * width + x) as usize;
                    let fa = fill_mask[idx];
                    let sa = stroke_mask[idx];
                    let mut px = [0.0f32; 4];
                    if spec.fill_enabled && !is_trimmed && fa > 1e-4 {
                        let fc = if spec.gradient_enabled {
                            let u = (((x as f64 - bbox.x0) / bw + (y as f64 - bbox.y0) / bh) * 0.5).clamp(0.0, 1.0) as f32;
                            [
                                spec.fill_color[0] + (spec.gradient_end_color[0] - spec.fill_color[0]) * u,
                                spec.fill_color[1] + (spec.gradient_end_color[1] - spec.fill_color[1]) * u,
                                spec.fill_color[2] + (spec.gradient_end_color[2] - spec.fill_color[2]) * u,
                                spec.fill_color[3] + (spec.gradient_end_color[3] - spec.fill_color[3]) * u,
                            ]
                        } else {
                            spec.fill_color
                        };
                        let a = (fa * fc[3]).clamp(0.0, 1.0);
                        px = [fc[0] * a, fc[1] * a, fc[2] * a, a];
                    }
                    if spec.stroke_enabled && spec.stroke_width_px > 0.1 && sa > 1e-4 {
                        let a = (sa * spec.stroke_color[3]).clamp(0.0, 1.0);
                        let sc = [spec.stroke_color[0] * a, spec.stroke_color[1] * a, spec.stroke_color[2] * a, a];
                        let inv = 1.0 - a;
                        px = [sc[0] + px[0] * inv, sc[1] + px[1] * inv, sc[2] + px[2] * inv, sc[3] + px[3] * inv];
                    }
                    out.data[idx] = px;
                }
            }
            return out;
        }
    }

    let mut ctx = RenderContext::new(width as u16, height as u16);

    for c in 0..copies {
        let tx = spec.repeater_offset[0] as f64 * c as f64;
        let ty = spec.repeater_offset[1] as f64 * c as f64;
        ctx.set_transform(Affine::translate((tx, ty)));

        if spec.fill_enabled && !is_trimmed {
            if spec.gradient_enabled {
                let c0 = linear_rgba_to_vello_srgb(spec.fill_color);
                let c1 = linear_rgba_to_vello_srgb(spec.gradient_end_color);
                let grad = Gradient {
                    kind: LinearGradientPosition {
                        start: Point::new(bbox.x0, bbox.y0),
                        end: Point::new(bbox.x1, bbox.y1),
                    }
                    .into(),
                    stops: ColorStops::from(&[
                        ColorStop::from((0.0, c0)),
                        ColorStop::from((1.0, c1)),
                    ][..]),
                    extend: Extend::Pad,
                    ..Default::default()
                };
                ctx.set_paint(grad);
            } else {
                ctx.set_paint(linear_rgba_to_vello_srgb(spec.fill_color));
            }
            ctx.fill_path(&path);
        }

        if spec.stroke_enabled && spec.stroke_width_px > 0.1 {
            ctx.set_paint(linear_rgba_to_vello_srgb(spec.stroke_color));
            ctx.set_stroke(Stroke::new(spec.stroke_width_px as f64));
            ctx.stroke_path(&path);
        }
    }

    ctx.flush();
    let mut pix = Pixmap::new(width as u16, height as u16);
    let mut res = Resources::new();
    ctx.render(&mut pix, &mut res);
    pixmap_to_linear_buffer(&pix)
}

/// Rasterizes a `ShapeLayerSpec` with Fill/Gradient, Stroke, Trim Paths, ZigZag, AE Path Operators,
/// and Repeater into linear `PixelBuffer`.
pub fn rasterize_shape_layer(spec: &ShapeLayerSpec, width: u32, height: u32) -> PixelBuffer {
    rasterize_shape_layer_at(spec, width, height, spec.trim_offset as f64)
}

#[allow(dead_code)]
fn _path_el_unused(_e: PathEl) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_ae_operators_produce_distinct_valid_geometry() {
        let base_spec = ShapeLayerSpec {
            kind: ShapeKind::Polygon,
            points: 5,
            size: [110.0, 110.0],
            stroke_enabled: false,
            ..Default::default()
        };
        let base_img = rasterize_shape_layer(&base_spec, 160, 160);

        let mut pucker_spec = base_spec.clone();
        pucker_spec.pucker_bloat = -0.5;
        let pucker_img = rasterize_shape_layer(&pucker_spec, 160, 160);
        assert!(pucker_img.rmse(&base_img) > 0.02, "pucker_bloat did not alter geometry");

        let mut twist_spec = base_spec.clone();
        twist_spec.twist_deg = 90.0;
        let twist_img = rasterize_shape_layer(&twist_spec, 160, 160);
        assert!(twist_img.rmse(&base_img) > 0.02, "twist_deg did not alter geometry");

        let mut wiggle_spec = base_spec.clone();
        wiggle_spec.wiggle_paths = 10.0;
        let wiggle_t0 = rasterize_shape_layer_at(&wiggle_spec, 160, 160, 0.0);
        let wiggle_t1 = rasterize_shape_layer_at(&wiggle_spec, 160, 160, 1.0);
        assert!(wiggle_t0.rmse(&base_img) > 0.01);
        assert!(wiggle_t0.rmse(&wiggle_t1) > 0.005, "wiggle_paths did not animate with time");

        let mut round_spec = base_spec.clone();
        round_spec.round_corners_px = 18.0;
        let round_img = rasterize_shape_layer(&round_spec, 160, 160);
        assert!(round_img.rmse(&base_img) > 0.01, "round_corners_px did not fillet corners");

        let mut offset_spec = base_spec.clone();
        offset_spec.offset_px = 14.0;
        let offset_img = rasterize_shape_layer(&offset_spec, 160, 160);
        let base_cov: usize = base_img.data.iter().filter(|p| p[3] > 0.5).count();
        let off_cov: usize = offset_img.data.iter().filter(|p| p[3] > 0.5).count();
        assert!(off_cov > base_cov, "positive offset_px should expand shape area: {off_cov} vs {base_cov}");

        // Boolean merge_mode: Subtract (2) vs Union (1) on overlapping repeater copies
        let mut union_spec = ShapeLayerSpec {
            kind: ShapeKind::Rectangle,
            size: [60.0, 60.0],
            corner_radius: 0.0,
            repeater_copies: 2,
            repeater_offset: [25.0, 0.0],
            merge_mode: 1,
            stroke_enabled: false,
            ..Default::default()
        };
        let union_img = rasterize_shape_layer(&union_spec, 160, 160);
        union_spec.merge_mode = 2; // Subtract
        let sub_img = rasterize_shape_layer(&union_spec, 160, 160);
        union_spec.merge_mode = 3; // Intersect
        let inter_img = rasterize_shape_layer(&union_spec, 160, 160);
        union_spec.merge_mode = 4; // Exclude
        let excl_img = rasterize_shape_layer(&union_spec, 160, 160);

        let cov = |b: &PixelBuffer| b.data.iter().filter(|p| p[3] > 0.5).count();
        assert!(cov(&union_img) > cov(&sub_img));
        assert!(cov(&union_img) > cov(&inter_img));
        assert!(cov(&union_img) > cov(&excl_img));
        assert!(cov(&excl_img) > 100 && cov(&inter_img) > 100 && cov(&sub_img) > 100);
    }
}

