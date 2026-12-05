//! GPU Compute Kernels (`COLOR_WGSL`, `KEY_WGSL`, `DISTORT_WGSL`) and Pass-Chain Effect Runner
//! backing every `gpu_supported: true` effect in `prism_effects::EffectCatalog`.

use bytemuck::{Pod, Zeroable};
use prism_color::PixelBuffer;
use prism_effects::{process_effect_cpu, EffectCatalog, ParamMap, ParamValue};

use crate::GpuContext;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct FxUniforms {
    pub width: u32,
    pub height: u32,
    pub op: u32,
    pub flags: u32,
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
}

pub(crate) const COLOR_WGSL: &str = r#"
struct FxUniforms {
    width: u32,
    height: u32,
    op: u32,
    flags: u32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FxUniforms;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

fn safe_pow_c(b: f32, e: f32) -> f32 {
    if (b <= 1e-7) { return 0.0; }
    return exp2(log2(b) * e);
}

fn safe_pow3(b: vec3<f32>, e: f32) -> vec3<f32> {
    return vec3<f32>(safe_pow_c(b.r, e), safe_pow_c(b.g, e), safe_pow_c(b.b, e));
}

fn lin_to_srgb_c(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    if (x <= 0.0031308) { return x * 12.92; }
    return 1.055 * safe_pow_c(x, 1.0 / 2.4) - 0.055;
}

fn srgb_to_lin_c(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    if (x <= 0.04045) { return x / 12.92; }
    return safe_pow_c((x + 0.055) / 1.055, 2.4);
}

fn lin_to_srgb3(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(lin_to_srgb_c(c.r), lin_to_srgb_c(c.g), lin_to_srgb_c(c.b));
}

fn srgb_to_lin3(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_to_lin_c(c.r), srgb_to_lin_c(c.g), srgb_to_lin_c(c.b));
}

fn rgb_to_hsl(rgb: vec3<f32>) -> vec3<f32> {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let d = mx - mn;
    let l = 0.5 * (mx + mn);
    if (d <= 1e-6) { return vec3<f32>(0.0, 0.0, l); }
    let s = select(d / (2.0 - mx - mn), d / (mx + mn), l < 0.5);
    var h = 0.0;
    if (mx == c.r) {
        h = (c.g - c.b) / d + select(0.0, 6.0, c.g < c.b);
    } else if (mx == c.g) {
        h = (c.b - c.r) / d + 2.0;
    } else {
        h = (c.r - c.g) / d + 4.0;
    }
    return vec3<f32>(h / 6.0, s, l);
}

fn hue_to_rgb(p: f32, q: f32, t_in: f32) -> f32 {
    var t = t_in;
    if (t < 0.0) { t += 1.0; }
    if (t > 1.0) { t -= 1.0; }
    if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
    if (t < 0.5) { return q; }
    if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    return p;
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let h = hsl.x;
    let s = clamp(hsl.y, 0.0, 1.0);
    let l = clamp(hsl.z, 0.0, 1.0);
    if (s <= 1e-6) { return vec3<f32>(l); }
    let q = select(l + s - l * s, l * (1.0 + s), l < 0.5);
    let p = 2.0 * l - q;
    return vec3<f32>(
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0)
    );
}

@compute @workgroup_size(16, 16, 1)
fn cs_color_fx(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let p = src_a[idx];
    let a = clamp(p.a, 0.0, 1.0);
    if (a <= 1e-6 && u.op != 8u) {
        dst[idx] = vec4<f32>(0.0);
        return;
    }
    let inv_a = select(1.0, 1.0 / a, a > 1e-6);
    let rgb = p.rgb * inv_a;
    var out_rgb = rgb;
    var out_a = a;

    if (u.op == 0u) {
        // Brightness & Contrast (p0.x=b_off, p0.y=c_fac)
        let s = lin_to_srgb3(rgb);
        let adj = clamp((s - 0.5) * u.p0.y + 0.5 + u.p0.x, vec3<f32>(0.0), vec3<f32>(2.0));
        out_rgb = srgb_to_lin3(adj);
    } else if (u.op == 1u) {
        // Exposure / Offset / Gamma (p0.x=mul, p0.y=offset, p0.z=inv_gamma)
        out_rgb = safe_pow3(max(rgb * u.p0.x + u.p0.y, vec3<f32>(0.0)), u.p0.z);
    } else if (u.op == 2u) {
        // Levels (p0: in_black, inv_span, inv_gamma, out_black; p1.x=out_span)
        let s = lin_to_srgb3(rgb);
        let norm = clamp((s - u.p0.x) * u.p0.y, vec3<f32>(0.0), vec3<f32>(1.0));
        let g = safe_pow3(norm, u.p0.z);
        out_rgb = srgb_to_lin3(clamp(u.p0.w + g * u.p1.x, vec3<f32>(0.0), vec3<f32>(1.0)));
    } else if (u.op == 3u) {
        // Hue / Saturation / Lightness (p0: hue_shift_turns, sat_scale, light_off)
        var hsl = rgb_to_hsl(rgb);
        hsl.x = fract(hsl.x + u.p0.x + 10.0);
        hsl.y = clamp(hsl.y * u.p0.y, 0.0, 1.0);
        hsl.z = clamp(hsl.z + u.p0.z, 0.0, 1.0);
        out_rgb = hsl_to_rgb(hsl);
    } else if (u.op == 4u) {
        // White balance (p0: temperature, tint)
        let warm = u.p0.x * 0.25;
        let tn = u.p0.y * 0.20;
        out_rgb = max(vec3<f32>(
            rgb.r * (1.0 + warm + tn * 0.5),
            rgb.g * (1.0 - tn),
            rgb.b * (1.0 - warm + tn * 0.5)
        ), vec3<f32>(0.0));
    } else if (u.op == 5u) {
        // Vibrance (p0.x = amt = vibrance_pct / 100)
        let mx = max(rgb.r, max(rgb.g, rgb.b));
        let mn = min(rgb.r, min(rgb.g, rgb.b));
        let sat = mx - mn;
        let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let boost = 1.0 + u.p0.x * (1.0 - sat);
        out_rgb = max(vec3<f32>(lum) + (rgb - vec3<f32>(lum)) * boost, vec3<f32>(0.0));
    } else if (u.op == 6u) {
        // Tint dark->light map (p0=dark, p1=light, p2.x=amount)
        let l = clamp(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        let mapped = mix(u.p0.xyz, u.p1.xyz, l);
        out_rgb = mix(rgb, mapped, u.p2.x);
    } else if (u.op == 7u) {
        // Vignette (p0.x=amount, p0.y=midpoint, p0.z=feather)
        let nx = (f32(gid.x) / max(f32(u.width), 1.0) - 0.5) * 2.0;
        let ny = (f32(gid.y) / max(f32(u.height), 1.0) - 0.5) * 2.0;
        let dist = sqrt(nx * nx + ny * ny);
        let rad = max(u.p0.y, 0.05);
        let soft = max(u.p0.z, 0.05);
        let vig = 1.0 - u.p0.x * clamp((dist - rad) / soft, 0.0, 1.0);
        dst[idx] = vec4<f32>(p.rgb * clamp(vig, 0.0, 1.5), a);
        return;
    } else if (u.op == 8u) {
        // Invert channels (flags bit0=include_alpha)
        if ((u.flags & 1u) != 0u) {
            out_a = 1.0 - a;
            out_rgb = clamp(vec3<f32>(1.0) - rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            out_rgb = clamp(vec3<f32>(1.0) - rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        }
    } else if (u.op == 9u) {
        // Posterize (p0.x = levels - 1)
        let n = max(u.p0.x, 1.0);
        let s = lin_to_srgb3(rgb);
        let q = clamp(round(s * n) / n, vec3<f32>(0.0), vec3<f32>(1.0));
        out_rgb = srgb_to_lin3(q);
    } else if (u.op == 10u) {
        // Threshold (p0.x = cutoff)
        let l = lin_to_srgb_c(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
        let b = select(0.0, 1.0, l >= u.p0.x);
        out_rgb = vec3<f32>(b);
    } else if (u.op == 11u) {
        // Unsharp Mask combine src_a vs blurred src_b (p0.x=gain, p0.y=threshold)
        let blur = src_b[idx].rgb;
        var res = p.rgb;
        let d = p.rgb - blur;
        if (abs(d.r) >= u.p0.y) { res.r = max(p.r + d.r * u.p0.x, 0.0); }
        if (abs(d.g) >= u.p0.y) { res.g = max(p.g + d.g * u.p0.x, 0.0); }
        if (abs(d.b) >= u.p0.y) { res.b = max(p.b + d.b * u.p0.x, 0.0); }
        dst[idx] = vec4<f32>(res, a);
        return;
    } else if (u.op == 12u) {
        // High Pass combine src_a vs blurred src_b
        let blur = src_b[idx].rgb;
        let res = clamp(vec3<f32>(0.214 * a) + (p.rgb - blur), vec3<f32>(0.0), vec3<f32>(max(a, 1.0)));
        dst[idx] = vec4<f32>(res, a);
        return;
    }

    dst[idx] = vec4<f32>(out_rgb * out_a, out_a);
}
"#;

pub(crate) const KEY_WGSL: &str = r#"
struct FxUniforms {
    width: u32,
    height: u32,
    op: u32,
    flags: u32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FxUniforms;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

fn lin_to_srgb_c(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    if (x <= 0.0031308) { return x * 12.92; }
    return 1.055 * exp2(log2(max(x, 1e-6)) * (1.0 / 2.4)) - 0.055;
}

@compute @workgroup_size(16, 16, 1)
fn cs_key_fx(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let p = src_a[idx];
    let a = clamp(p.a, 0.0, 1.0);

    if (u.op == 2u) {
        // Simple Matte Choker (p0.x = radius i32, flags = erode>0)
        let rad = i32(u.p0.x);
        if (rad <= 0) {
            dst[idx] = p;
            return;
        }
        var ext_a = a;
        let xi = i32(gid.x);
        let yi = i32(gid.y);
        let mx_x = i32(u.width) - 1;
        let mx_y = i32(u.height) - 1;
        for (var dy: i32 = -rad; dy <= rad; dy = dy + 1) {
            let cy = u32(clamp(yi + dy, 0, mx_y));
            for (var dx: i32 = -rad; dx <= rad; dx = dx + 1) {
                if (dx * dx + dy * dy <= rad * rad) {
                    let cx = u32(clamp(xi + dx, 0, mx_x));
                    let na = src_a[cy * u.width + cx].a;
                    if (u.flags != 0u) { ext_a = min(ext_a, na); } else { ext_a = max(ext_a, na); }
                }
            }
        }
        let sc = select(0.0, ext_a / a, a > 1e-6);
        dst[idx] = vec4<f32>(p.rgb * sc, ext_a);
        return;
    }

    if (a <= 1e-6) {
        dst[idx] = vec4<f32>(0.0);
        return;
    }
    let inv_a = 1.0 / a;
    var r = p.r * inv_a;
    var g = p.g * inv_a;
    var b = p.b * inv_a;

    if (u.op == 0u) {
        // Chroma key: p0=(key_cb, key_cr, tol, soft), p1=(spill, green_dom, 0, 0)
        let sr = lin_to_srgb_c(clamp(r, 0.0, 1.0));
        let sg = lin_to_srgb_c(clamp(g, 0.0, 1.0));
        let sb = lin_to_srgb_c(clamp(b, 0.0, 1.0));
        let cb = -0.1687 * sr - 0.3313 * sg + 0.5 * sb;
        let cr = 0.5 * sr - 0.4187 * sg - 0.0813 * sb;
        let dist = sqrt((cb - u.p0.x) * (cb - u.p0.x) + (cr - u.p0.y) * (cr - u.p0.y));
        var mask = 1.0;
        if (dist <= u.p0.z) {
            mask = 0.0;
        } else if (dist < u.p0.z + u.p0.w) {
            let t = (dist - u.p0.z) / u.p0.w;
            mask = t * t * (3.0 - 2.0 * t);
        }
        let spill = u.p1.x;
        if (spill > 1e-4) {
            if (u.p1.y > 0.5) {
                let avg_rb = 0.5 * (r + b);
                if (g > avg_rb) { g = mix(g, avg_rb, spill); }
            } else {
                let avg_rg = 0.5 * (r + g);
                if (b > avg_rg) { b = mix(b, avg_rg, spill); }
            }
        }
        let na = a * mask;
        dst[idx] = vec4<f32>(r * na, g * na, b * na, na);
        return;
    }

    // Luma key (p0.x=thresh, p0.y=tol, flags=invert)
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    var matte = clamp((lum - u.p0.x) / max(u.p0.y, 0.01), 0.0, 1.0);
    if (u.flags != 0u) { matte = 1.0 - matte; }
    let na = a * matte;
    dst[idx] = vec4<f32>(r * na, g * na, b * na, na);
}
"#;

pub(crate) const DISTORT_WGSL: &str = r#"
struct FxUniforms {
    width: u32,
    height: u32,
    op: u32,
    flags: u32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FxUniforms;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

fn sample_bilerp(x: f32, y: f32, clamp_edge: bool) -> vec4<f32> {
    if (!clamp_edge && (x < 0.0 || y < 0.0 || x > f32(u.width) - 1.0 || y > f32(u.height) - 1.0)) {
        return vec4<f32>(0.0);
    }
    let fx = clamp(x, 0.0, f32(u.width) - 1.0);
    let fy = clamp(y, 0.0, f32(u.height) - 1.0);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let p00 = src_a[y0 * u.width + x0];
    let p10 = src_a[y0 * u.width + x1];
    let p01 = src_a[y1 * u.width + x0];
    let p11 = src_a[y1 * u.width + x1];
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

fn hash_f(seed: u32) -> f32 {
    var x = seed ^ (seed >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return f32(x & 0x00ffffffu) / 16777215.0;
}

fn vnoise_grad(cx: i32, cy: i32) -> f32 {
    return hash_f(u32(cx * 73856093 ^ cy * 19349663)) * 2.0 - 1.0;
}

fn vnoise(x: f32, y: f32) -> f32 {
    let ix = i32(floor(x));
    let iy = i32(floor(y));
    let fx = x - f32(ix);
    let fy = y - f32(iy);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = vnoise_grad(ix, iy);
    let b = vnoise_grad(ix + 1, iy);
    let c = vnoise_grad(ix, iy + 1);
    let d = vnoise_grad(ix + 1, iy + 1);
    return mix(mix(a, b, ux), mix(c, d, ux), uy);
}

@compute @workgroup_size(16, 16, 1)
fn cs_distort_fx(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let xf = f32(gid.x);
    let yf = f32(gid.y);
    let wf = max(f32(u.width), 1.0);
    let hf = max(f32(u.height), 1.0);

    if (u.op == 0u) {
        // Chromatic aberration matching CPU distort::chromatic_aberration
        let cx = u.p0.x * wf;
        let cy = u.p0.y * hf;
        let max_d = max(sqrt(cx * cx + cy * cy), 1.0);
        let dx = xf - cx;
        let dy = yf - cy;
        let off_x = (dx / max_d) * u.p0.z;
        let off_y = (dy / max_d) * u.p0.z;
        let pr = sample_bilerp(xf + off_x, yf + off_y, true);
        let pg = src_a[idx];
        let pb = sample_bilerp(xf - off_x, yf - off_y, true);
        dst[idx] = vec4<f32>(pr.r, pg.g, pb.b, max(pg.a, max(pr.a, pb.a)));
        return;
    } else if (u.op == 1u) {
        // RGB Split (p0.x=offset_x, p0.y=offset_y)
        let r = sample_bilerp(xf + u.p0.x, yf + u.p0.y, true).r;
        let g = src_a[idx];
        let b = sample_bilerp(xf - u.p0.x, yf - u.p0.y, true).b;
        dst[idx] = vec4<f32>(r, g.g, b, g.a);
        return;
    } else if (u.op == 2u) {
        // Digital Glitch (p0: amount, rgb_split, seed)
        let band = gid.y / 8u;
        let rn = hash_f(band * 2654435761u ^ u32(u.p0.z));
        var sx = xf;
        if (rn < u.p0.x * 0.45) {
            sx += (rn * 2.0 - 1.0) * 32.0 * u.p0.x;
        }
        let r = sample_bilerp(sx + u.p0.y, yf, true).r;
        let c = sample_bilerp(sx, yf, true);
        let b = sample_bilerp(sx - u.p0.y, yf, true).b;
        dst[idx] = vec4<f32>(r, c.g, b, c.a);
        return;
    } else if (u.op == 3u) {
        // Bulge / Pinch matching CPU distort::bulge_pinch
        let cx = u.p0.x * wf;
        let cy = u.p0.y * hf;
        let dx = xf - cx;
        let dy = yf - cy;
        let dist = sqrt(dx * dx + dy * dy);
        if (dist < u.p0.z && dist > 1e-4) {
            let u_r = dist / u.p0.z;
            let strength = u.p0.w;
            var factor = 1.0;
            if (strength >= 0.0) {
                factor = pow(u_r, strength * 1.5);
            } else {
                factor = 1.0 / (1.0 - strength * (1.0 - u_r));
            }
            let scale = clamp(factor, 0.05, 8.0);
            dst[idx] = sample_bilerp(cx + dx * scale, cy + dy * scale, true);
            return;
        }
        dst[idx] = src_a[idx];
        return;
    } else if (u.op == 4u) {
        // Twirl matching CPU distort::twirl
        let cx = u.p0.x * wf;
        let cy = u.p0.y * hf;
        let dx = xf - cx;
        let dy = yf - cy;
        let d = sqrt(dx * dx + dy * dy);
        if (d < u.p0.z) {
            let falloff = (1.0 - d / u.p0.z);
            let a = falloff * falloff * u.p0.w;
            let sa = sin(a);
            let ca = cos(a);
            dst[idx] = sample_bilerp(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, true);
            return;
        }
        dst[idx] = src_a[idx];
        return;
    } else if (u.op == 5u) {
        // Wave warp (p0: height_px, k, sa, ca; p1.x=phase)
        let proj = xf * u.p0.w + yf * u.p0.z;
        let disp = sin(proj * u.p0.y + u.p1.x) * u.p0.x;
        dst[idx] = sample_bilerp(xf - u.p0.z * disp, yf + u.p0.w * disp, true);
        return;
    } else if (u.op == 6u) {
        // Ripple (p0: cx, cy, radius_px, k; p1: amplitude, phase)
        let cx = u.p0.x * wf;
        let cy = u.p0.y * hf;
        let dx = xf - cx;
        let dy = yf - cy;
        let d = sqrt(dx * dx + dy * dy);
        if (d < u.p0.z && d > 1e-3) {
            let env = 1.0 - d / u.p0.z;
            let w = sin(d * u.p0.w - u.p1.y) * u.p1.x * env;
            dst[idx] = sample_bilerp(xf + (dx / d) * w, yf + (dy / d) * w, true);
            return;
        }
        dst[idx] = src_a[idx];
        return;
    } else if (u.op == 7u) {
        // Mirror & Tile Offset (p0: off_x, off_y; flags bit0 = mirror_h)
        var sx = xf - u.p0.x;
        let sy = yf - u.p0.y;
        if ((u.flags & 1u) != 0u && xf > wf * 0.5) {
            sx = wf - xf - u.p0.x;
        }
        let wx = ((sx % wf) + wf) % wf;
        let wy = ((sy % hf) + hf) % hf;
        dst[idx] = sample_bilerp(wx, wy, true);
        return;
    } else if (u.op == 8u) {
        // Turbulent Displace (p0: amount, inv_size, evo, octaves)
        var nx = 0.0;
        var ny = 0.0;
        var freq = u.p0.y;
        var amp = 1.0;
        let octs = u32(clamp(u.p0.w, 1.0, 5.0));
        for (var o: u32 = 0u; o < octs; o = o + 1u) {
            nx += vnoise(xf * freq + u.p0.z, yf * freq) * amp;
            ny += vnoise(xf * freq + 47.3, yf * freq + u.p0.z) * amp;
            freq *= 2.0;
            amp *= 0.5;
        }
        dst[idx] = sample_bilerp(xf + nx * u.p0.x, yf + ny * u.p0.x, true);
        return;
    } else if (u.op == 9u) {
        // Pixelate (p0.x=bw, p0.y=bh)
        let bw = max(u32(u.p0.x), 1u);
        let bh = max(u32(u.p0.y), 1u);
        let bx = (gid.x / bw) * bw + bw / 2u;
        let by = (gid.y / bh) * bh + bh / 2u;
        dst[idx] = src_a[min(by, u.height - 1u) * u.width + min(bx, u.width - 1u)];
        return;
    } else if (u.op == 10u) {
        // Halftone (p0.x=dot_size)
        let cell = max(u.p0.x, 3.0);
        let cx = (floor(xf / cell) + 0.5) * cell;
        let cy = (floor(yf / cell) + 0.5) * cell;
        let sc = sample_bilerp(cx, cy, true);
        let l = clamp(0.2126 * sc.r + 0.7152 * sc.g + 0.0722 * sc.b, 0.0, 1.0);
        let d = sqrt((xf - cx) * (xf - cx) + (yf - cy) * (yf - cy));
        let dot_r = sqrt(l) * (cell * 0.55);
        let cov = clamp(dot_r + 0.5 - d, 0.0, 1.0);
        dst[idx] = vec4<f32>(sc.rgb * cov, sc.a);
        return;
    } else if (u.op == 11u) {
        // VHS CRT matching CPU stylize::vhs_crt
        let jit = vnoise(yf * 0.35, u.p0.z * 9.0) * u.p0.y * 0.5;
        let r = sample_bilerp(xf + u.p0.y + jit, yf, true).r;
        let c = sample_bilerp(xf + jit, yf, true);
        let b = sample_bilerp(xf - u.p0.y + jit, yf, true).b;
        let scan = select(1.0, 1.0 - clamp(u.p0.x, 0.0, 0.9), (gid.y % 2u) == 1u);
        dst[idx] = vec4<f32>(r * scan, c.g * scan, b * scan, c.a);
        return;
    } else if (u.op == 12u) {
        // Lens Distortion (p0: k1, k2)
        let cx = wf * 0.5;
        let cy = hf * 0.5;
        let norm = max(cx, cy);
        let nx = (xf - cx) / norm;
        let ny = (yf - cy) / norm;
        let r2 = nx * nx + ny * ny;
        let f = 1.0 + u.p0.x * r2 + u.p0.y * r2 * r2;
        dst[idx] = sample_bilerp(cx + nx * f * norm, cy + ny * f * norm, false);
        return;
    }

    dst[idx] = src_a[idx];
}
"#;

fn pf32(params: &ParamMap, desc: &prism_effects::EffectDescriptor, id: &str) -> f32 {
    params
        .get(id)
        .map(|v| v.as_f64() as f32)
        .unwrap_or_else(|| {
            desc.params
                .iter()
                .find(|p| p.id == id)
                .map(|p| p.default.as_f64() as f32)
                .unwrap_or(0.0)
        })
}

fn pbool(params: &ParamMap, desc: &prism_effects::EffectDescriptor, id: &str) -> bool {
    params
        .get(id)
        .map(|v| v.as_bool())
        .unwrap_or_else(|| {
            desc.params
                .iter()
                .find(|p| p.id == id)
                .map(|p| p.default.as_bool())
                .unwrap_or(false)
        })
}

fn pvec2(params: &ParamMap, desc: &prism_effects::EffectDescriptor, id: &str) -> [f32; 2] {
    match params.get(id).or_else(|| desc.params.iter().find(|p| p.id == id).map(|p| &p.default)) {
        Some(ParamValue::Vec2(v)) => [v[0] as f32, v[1] as f32],
        _ => [0.5, 0.5],
    }
}

fn pcolor(params: &ParamMap, desc: &prism_effects::EffectDescriptor, id: &str) -> [f32; 4] {
    match params.get(id).or_else(|| desc.params.iter().find(|p| p.id == id).map(|p| &p.default)) {
        Some(ParamValue::Color(c)) => [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32],
        _ => [1.0, 1.0, 1.0, 1.0],
    }
}

/// Runs any of the 37 `gpu_supported: true` effects directly on GPU compute shaders
/// using `GpuContext` + `GpuResourcePool`, with seamless CPU fallback if unavailable.
pub fn apply_effect_gpu_with_fallback(
    gpu: Option<&GpuContext>,
    catalog: &EffectCatalog,
    effect_id: &str,
    params: &ParamMap,
    src: &PixelBuffer,
    time_sec: f64,
    frame_index: u32,
) -> PixelBuffer {
    if let (Some(ctx), Some(desc)) = (gpu, catalog.find(effect_id)) {
        if desc.gpu_supported {
            if let Ok(out) = ctx.dispatch_registered_effect(desc, params, src) {
                return out;
            }
        }
    }
    process_effect_cpu(catalog, effect_id, params, src, time_sec, frame_index)
}

impl GpuContext {
    pub(crate) fn dispatch_registered_effect(
        &self,
        desc: &prism_effects::EffectDescriptor,
        params: &ParamMap,
        src: &PixelBuffer,
    ) -> Result<PixelBuffer, crate::GpuError> {
        let w = src.width;
        let h = src.height;
        if w == 0 || h == 0 {
            return Err(crate::GpuError::InvalidDimensions);
        }
        match desc.id.as_str() {
            "fx.blur.gaussian" => self.apply_gaussian_blur(
                src,
                pf32(params, desc, "radius_x"),
                pf32(params, desc, "radius_y"),
            ),
            "fx.blur.fast_box" => {
                let r = pf32(params, desc, "radius");
                self.apply_gaussian_blur(src, r, r)
            }
            "fx.glow.deep" => {
                let t = pcolor(params, desc, "tint");
                self.apply_deep_glow(
                    src,
                    &prism_effects::DeepGlowParams {
                        threshold: pf32(params, desc, "threshold"),
                        soft_knee: pf32(params, desc, "soft_knee"),
                        exposure: pf32(params, desc, "exposure"),
                        intensity: pf32(params, desc, "intensity"),
                        radius_px: pf32(params, desc, "radius"),
                        spread: pf32(params, desc, "spread"),
                        saturation: pf32(params, desc, "saturation"),
                        tint_color: [t[0], t[1], t[2]],
                        tint_mix: pf32(params, desc, "tint_mix"),
                        highlight_preserve: pf32(params, desc, "highlight_preserve"),
                        composite_mode: 0,
                    },
                )
            }
            "fx.glow.bloom" | "fx.glow.halation" | "fx.glow.light_rays"
            | "fx.glow.light_sweep" | "fx.glow.anamorphic" => {
                let rad = pf32(params, desc, "radius")
                    .max(pf32(params, desc, "width") * 0.5)
                    .max(24.0);
                let inten = pf32(params, desc, "intensity").max(pf32(params, desc, "strength"));
                let thr = pf32(params, desc, "threshold");
                let t = pcolor(params, desc, "tint");
                self.apply_deep_glow(
                    src,
                    &prism_effects::DeepGlowParams {
                        threshold: thr,
                        soft_knee: 0.45,
                        exposure: 1.25,
                        intensity: inten,
                        radius_px: rad,
                        spread: 1.0,
                        saturation: 1.1,
                        tint_color: [t[0], t[1], t[2]],
                        tint_mix: pf32(params, desc, "tint_mix"),
                        highlight_preserve: 0.3,
                        composite_mode: 0,
                    },
                )
            }
            "fx.sharpen.unsharp" => {
                let gain = pf32(params, desc, "amount") / 100.0;
                let rad = pf32(params, desc, "radius").max(0.5);
                let thresh = pf32(params, desc, "threshold");
                self.run_fx_pass_chained_with_blur(
                    src,
                    rad,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 11,
                        flags: 0,
                        p0: [gain, thresh, 0.0, 0.0],
                        p1: [0.0; 4],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.sharpen.highpass" => {
                let rad = pf32(params, desc, "radius").max(0.5);
                self.run_fx_pass_chained_with_blur(
                    src,
                    rad,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 12,
                        flags: 0,
                        p0: [0.0; 4],
                        p1: [0.0; 4],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.color.brightness_contrast" => {
                let b = pf32(params, desc, "brightness") / 100.0;
                let c = pf32(params, desc, "contrast");
                let cf = if c >= 0.0 { 1.0 + c / 50.0 } else { (1.0 + c / 100.0).max(0.0) };
                self.run_quad_fx_kernel(
                    0,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 0,
                        flags: 0,
                        p0: [b, cf, 0.0, 0.0],
                        p1: [0.0; 4],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.color.exposure" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 1,
                    flags: 0,
                    p0: [
                        2.0f32.powf(pf32(params, desc, "exposure")),
                        pf32(params, desc, "offset"),
                        1.0 / pf32(params, desc, "gamma").clamp(0.1, 5.0),
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.color.levels" => {
                let ib = pf32(params, desc, "in_black");
                let iw = pf32(params, desc, "in_white");
                let g = pf32(params, desc, "gamma").clamp(0.1, 5.0);
                let ob = pf32(params, desc, "out_black");
                let ow = pf32(params, desc, "out_white");
                self.run_quad_fx_kernel(
                    0,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 2,
                        flags: 0,
                        p0: [ib, 1.0 / (iw - ib).max(1e-4), 1.0 / g, ob],
                        p1: [ow - ob, 0.0, 0.0, 0.0],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.color.hue_saturation" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 3,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "hue") / 360.0,
                        (1.0 + pf32(params, desc, "saturation") / 100.0).max(0.0),
                        pf32(params, desc, "lightness") / 100.0 * 0.5,
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.color.white_balance" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 4,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "temperature"),
                        pf32(params, desc, "tint"),
                        0.0,
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.color.vibrance" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 5,
                    flags: 0,
                    p0: [pf32(params, desc, "amount") / 100.0, 0.0, 0.0, 0.0],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.color.tint" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 6,
                    flags: 0,
                    p0: pcolor(params, desc, "dark"),
                    p1: pcolor(params, desc, "light"),
                    p2: [pf32(params, desc, "amount"), 0.0, 0.0, 0.0],
                },
            ),
            "fx.color.vignette" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 7,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "amount"),
                        pf32(params, desc, "midpoint"),
                        pf32(params, desc, "feather").max(0.05),
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.channel.invert" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 8,
                    flags: u32::from(pbool(params, desc, "include_alpha")),
                    p0: [0.0; 4],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.stylize.posterize" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 9,
                    flags: 0,
                    p0: [(pf32(params, desc, "levels").clamp(2.0, 64.0) - 1.0), 0.0, 0.0, 0.0],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.stylize.threshold" => self.run_quad_fx_kernel(
                0,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 10,
                    flags: 0,
                    p0: [pf32(params, desc, "level"), 0.0, 0.0, 0.0],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.key.chroma" => {
                let k = pcolor(params, desc, "key_color");
                let sr = prism_color::linear_to_srgb(k[0].clamp(0.0, 1.0));
                let sg = prism_color::linear_to_srgb(k[1].clamp(0.0, 1.0));
                let sb = prism_color::linear_to_srgb(k[2].clamp(0.0, 1.0));
                let kcb = -0.1687 * sr - 0.3313 * sg + 0.5 * sb;
                let kcr = 0.5 * sr - 0.4187 * sg - 0.0813 * sb;
                let gdom = if sg >= sr && sg >= sb { 1.0 } else { 0.0 };
                self.run_quad_fx_kernel(
                    1,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 0,
                        flags: 0,
                        p0: [
                            kcb,
                            kcr,
                            pf32(params, desc, "tolerance").clamp(0.01, 1.0),
                            pf32(params, desc, "softness").clamp(0.005, 0.8),
                        ],
                        p1: [pf32(params, desc, "spill_suppress"), gdom, 0.0, 0.0],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.key.luma" => self.run_quad_fx_kernel(
                1,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 1,
                    flags: u32::from(pbool(params, desc, "invert")),
                    p0: [
                        pf32(params, desc, "threshold"),
                        pf32(params, desc, "tolerance"),
                        0.0,
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.matte.choker" => {
                let choke = pf32(params, desc, "choke").round() as i32;
                let erode = u32::from(choke > 0);
                let rad = choke.abs().clamp(0, 16) as f32;
                self.run_quad_fx_kernel(
                    1,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 2,
                        flags: erode,
                        p0: [rad, 0.0, 0.0, 0.0],
                        p1: [0.0; 4],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.distort.chromatic" => {
                let c = pvec2(params, desc, "center");
                self.run_quad_fx_kernel(
                    2,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 0,
                        flags: 0,
                        p0: [c[0], c[1], pf32(params, desc, "dispersion"), 0.0],
                        p1: [0.0; 4],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.distort.rgb_split" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 1,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "offset_x"),
                        pf32(params, desc, "offset_y"),
                        0.0,
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.distort.glitch" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 2,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "amount"),
                        pf32(params, desc, "rgb_split"),
                        pf32(params, desc, "seed"),
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.distort.bulge" => {
                let c = pvec2(params, desc, "center");
                self.run_quad_fx_kernel(
                    2,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 3,
                        flags: 0,
                        p0: [
                            c[0],
                            c[1],
                            pf32(params, desc, "radius").max(4.0),
                            pf32(params, desc, "strength"),
                        ],
                        p1: [0.0; 4],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.distort.twirl" => {
                let c = pvec2(params, desc, "center");
                self.run_quad_fx_kernel(
                    2,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 4,
                        flags: 0,
                        p0: [
                            c[0],
                            c[1],
                            pf32(params, desc, "radius").max(4.0),
                            pf32(params, desc, "angle").to_radians(),
                        ],
                        p1: [0.0; 4],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.distort.wave" => {
                let (sa, ca) = pf32(params, desc, "angle").to_radians().sin_cos();
                let k = std::f32::consts::TAU / pf32(params, desc, "width").max(4.0);
                self.run_quad_fx_kernel(
                    2,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 5,
                        flags: 0,
                        p0: [pf32(params, desc, "height"), k, sa, ca],
                        p1: [pf32(params, desc, "phase") * std::f32::consts::TAU, 0.0, 0.0, 0.0],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.distort.ripple" => {
                let c = pvec2(params, desc, "center");
                let k = std::f32::consts::TAU / pf32(params, desc, "wavelength").max(2.0);
                self.run_quad_fx_kernel(
                    2,
                    src,
                    FxUniforms {
                        width: w,
                        height: h,
                        op: 6,
                        flags: 0,
                        p0: [c[0], c[1], pf32(params, desc, "radius").max(4.0), k],
                        p1: [
                            pf32(params, desc, "amplitude"),
                            pf32(params, desc, "phase") * std::f32::consts::TAU,
                            0.0,
                            0.0,
                        ],
                        p2: [0.0; 4],
                    },
                )
            }
            "fx.distort.mirror" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 7,
                    flags: u32::from(pbool(params, desc, "mirror_h")),
                    p0: [
                        pf32(params, desc, "offset_x"),
                        pf32(params, desc, "offset_y"),
                        0.0,
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.distort.turbulent" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 8,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "amount"),
                        1.0 / pf32(params, desc, "size").max(4.0),
                        pf32(params, desc, "evolution") * 0.015,
                        pf32(params, desc, "complexity").clamp(1.0, 5.0),
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.stylize.pixelate" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 9,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "block_w"),
                        pf32(params, desc, "block_h"),
                        0.0,
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.stylize.halftone" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 10,
                    flags: 0,
                    p0: [pf32(params, desc, "dot_size"), 0.0, 0.0, 0.0],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.stylize.vhs" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 11,
                    flags: 0,
                    p0: [
                        pf32(params, desc, "scanlines"),
                        pf32(params, desc, "bleed"),
                        pf32(params, desc, "seed"),
                        0.0,
                    ],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            "fx.distort.lens" => self.run_quad_fx_kernel(
                2,
                src,
                FxUniforms {
                    width: w,
                    height: h,
                    op: 12,
                    flags: 0,
                    p0: [pf32(params, desc, "k1"), pf32(params, desc, "k2"), 0.0, 0.0],
                    p1: [0.0; 4],
                    p2: [0.0; 4],
                },
            ),
            _ => Err(crate::GpuError::NoAdapter),
        }
    }

    /// Runs GPU-accelerated dual-input transition (`TRANSITION_WGSL`) for 26 stateless/geometric
    /// transitions when both input frames share dimensions. Returns `Err(GpuError::NoAdapter)`
    /// for multi-pass blur/glow/glitch transitions so caller seamlessly falls back to CPU.
    pub fn apply_transition(
        &self,
        a: &PixelBuffer,
        b: &PixelBuffer,
        progress: f32,
        params: &prism_effects::TransitionParams,
    ) -> Result<PixelBuffer, crate::GpuError> {
        use prism_effects::TransitionKind;

        let t = progress.clamp(0.0, 1.0);
        if t <= 1e-5 {
            return Ok(a.clone());
        }
        if t >= 1.0 - 1e-5 {
            return Ok(b.clone());
        }
        if a.width != b.width || a.height != b.height || a.width == 0 || a.height == 0 {
            return Err(crate::GpuError::InvalidDimensions);
        }

        let op: u32 = match params.kind {
            TransitionKind::CrossDissolve => 0,
            TransitionKind::SmoothFade => 1,
            TransitionKind::DipToBlack => 2,
            TransitionKind::DipToWhite => 3,
            TransitionKind::DipToColor => 4,
            TransitionKind::AdditiveDissolve => 5,
            TransitionKind::Flash => 6,
            TransitionKind::LinearWipe => 7,
            TransitionKind::RadialWipe | TransitionKind::ClockWipe => 8,
            TransitionKind::IrisWipe => 9,
            TransitionKind::VenetianBlinds => 10,
            TransitionKind::BoxWipe => 11,
            TransitionKind::DiamondWipe => 12,
            TransitionKind::CheckerboardWipe => 13,
            TransitionKind::SplitHorizontal => 14,
            TransitionKind::SplitVertical => 15,
            TransitionKind::PushLeft => 16,
            TransitionKind::PushRight => 17,
            TransitionKind::SlideOver => 18,
            TransitionKind::PushUp => 19,
            TransitionKind::PushDown => 20,
            TransitionKind::ZoomIn => 21,
            TransitionKind::ZoomOut => 22,
            TransitionKind::CardFlip3D => 23,
            TransitionKind::Flip2DHorizontal => 24,
            _ => return Err(crate::GpuError::NoAdapter),
        };

        let (sin_a, cos_a) = params.angle_deg.to_radians().sin_cos();
        let uniforms = FxUniforms {
            width: a.width,
            height: a.height,
            op,
            flags: 0,
            p0: [t, params.feather, params.intensity, params.angle_deg],
            p1: [sin_a, cos_a, 0.0, 0.0],
            p2: [0.0; 4],
        };
        self.run_transition_kernel(a, b, uniforms)
    }
}

/// Unified GPU-or-CPU dual-input transition entry point (automatic CPU fallback).
pub fn apply_transition_with_fallback(
    gpu: Option<&GpuContext>,
    a: &PixelBuffer,
    b: &PixelBuffer,
    progress: f32,
    params: &prism_effects::TransitionParams,
) -> PixelBuffer {
    if let Some(ctx) = gpu {
        if let Ok(out) = ctx.apply_transition(a, b, progress, params) {
            return out;
        }
    }
    prism_effects::apply_transition(a, b, progress, params)
}

pub(crate) const TRANSITION_WGSL: &str = r#"
struct FxUniforms {
    width: u32,
    height: u32,
    op: u32,
    flags: u32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FxUniforms;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

fn sample_a_bilinear(x: f32, y: f32, clamp_edge: bool) -> vec4<f32> {
    let wf = f32(u.width);
    let hf = f32(u.height);
    if (!clamp_edge && (x < 0.0 || y < 0.0 || x > wf - 1.0 || y > hf - 1.0)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let cx = clamp(x, 0.0, wf - 1.0);
    let cy = clamp(y, 0.0, hf - 1.0);
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let fx = cx - f32(x0);
    let fy = cy - f32(y0);
    let p00 = src_a[y0 * u.width + x0];
    let p10 = src_a[y0 * u.width + x1];
    let p01 = src_a[y1 * u.width + x0];
    let p11 = src_a[y1 * u.width + x1];
    return mix(mix(p00, p10, fx), mix(p01, p11, fx), fy);
}

fn sample_b_bilinear(x: f32, y: f32, clamp_edge: bool) -> vec4<f32> {
    let wf = f32(u.width);
    let hf = f32(u.height);
    if (!clamp_edge && (x < 0.0 || y < 0.0 || x > wf - 1.0 || y > hf - 1.0)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let cx = clamp(x, 0.0, wf - 1.0);
    let cy = clamp(y, 0.0, hf - 1.0);
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let fx = cx - f32(x0);
    let fy = cy - f32(y0);
    let p00 = src_b[y0 * u.width + x0];
    let p10 = src_b[y0 * u.width + x1];
    let p01 = src_b[y1 * u.width + x0];
    let p11 = src_b[y1 * u.width + x1];
    return mix(mix(p00, p10, fx), mix(p01, p11, fx), fy);
}

@compute @workgroup_size(16, 16, 1)
fn cs_transition_fx(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let wf = max(f32(u.width), 1.0);
    let hf = max(f32(u.height), 1.0);
    let xf = f32(gid.x);
    let yf = f32(gid.y);
    let t = clamp(u.p0.x, 0.0, 1.0);
    let ease = t * t * (3.0 - 2.0 * t);
    let feather = u.p0.y;
    let intensity = u.p0.z;
    let pa = src_a[idx];
    let pb = src_b[idx];
    var out_px = mix(pa, pb, t);

    switch u.op {
        case 0u: { out_px = mix(pa, pb, t); }
        case 1u: { out_px = mix(pa, pb, ease); }
        case 2u, 3u, 4u: {
            var dip = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            if (u.op == 3u) { dip = vec4<f32>(1.0, 1.0, 1.0, 1.0); }
            else if (u.op == 4u) { dip = vec4<f32>(0.65, 0.28, 0.06, 1.0); }
            if (t < 0.5) { out_px = mix(pa, dip, t * 2.0); }
            else { out_px = mix(dip, pb, (t - 0.5) * 2.0); }
        }
        case 5u, 6u: {
            let k = select(0.8, 2.5, u.op == 6u);
            let p = 1.0 - abs(2.0 * t - 1.0);
            let peak = p * p * intensity * k;
            let base = mix(pa, pb, t);
            out_px = vec4<f32>(base.rgb + vec3<f32>(peak), base.a);
        }
        case 7u: {
            let feath = max(feather, 0.01);
            let nx = xf / wf - 0.5;
            let ny = yf / hf - 0.5;
            let proj = (nx * u.p1.y + ny * u.p1.x) + 0.5;
            let cutoff = t * (1.0 + feath * 2.0) - feath;
            let m = clamp((cutoff - proj) / feath + 0.5, 0.0, 1.0);
            out_px = mix(pa, pb, m);
        }
        case 8u: {
            let feath = max(feather, 0.01) * 0.4;
            let nx = xf / wf - 0.5;
            let ny = yf / hf - 0.5;
            let tau = 6.28318530718;
            let raw_ang = atan2(ny, nx) + 1.57079632679;
            let ang = ((raw_ang % tau) + tau) % tau / tau;
            let m = clamp((t * (1.0 + feath) - ang) / feath, 0.0, 1.0);
            out_px = mix(pa, pb, m);
        }
        case 9u: {
            let feath = max(feather, 0.01);
            let nx = xf / wf - 0.5;
            let ny = yf / hf - 0.5;
            let dist = sqrt(nx * nx + ny * ny) * 1.42;
            let m = clamp((t * (1.0 + feath) - dist) / feath, 0.0, 1.0);
            out_px = mix(pa, pb, m);
        }
        case 10u: {
            let band_u = fract((xf / wf) * 10.0);
            let m = select(0.0, 1.0, band_u <= t);
            out_px = mix(pa, pb, m);
        }
        case 11u, 12u: {
            let feath = max(feather, 0.01);
            let nx = abs(xf / wf - 0.5) * 2.0;
            let ny = abs(yf / hf - 0.5) * 2.0;
            let d = select(max(nx, ny), (nx + ny) * 0.5, u.op == 12u);
            let m = clamp((t * (1.0 + feath) - d) / feath, 0.0, 1.0);
            out_px = mix(pa, pb, m);
        }
        case 13u: {
            let cx = i32(floor(xf / wf * 8.0));
            let cy = i32(floor(yf / hf * 8.0));
            let checker = f32((cx + cy) & 1) * 0.45;
            let m = clamp((t - checker) / 0.55, 0.0, 1.0);
            out_px = mix(pa, pb, m);
        }
        case 14u, 15u: {
            let feath = max(feather, 0.01);
            let nx = abs(xf / wf - 0.5) * 2.0;
            let ny = abs(yf / hf - 0.5) * 2.0;
            let d = select(ny, nx, u.op == 14u);
            let m = clamp((t * (1.0 + feath) - d) / feath, 0.0, 1.0);
            out_px = mix(pa, pb, m);
        }
        case 16u, 17u, 18u: {
            let dir = select(1.0, -1.0, u.op == 17u);
            let shift = ease * wf * dir;
            let in_b = select(xf <= -shift, xf >= wf - shift, dir > 0.0);
            if (in_b) {
                let bx = select(xf + (wf + shift), xf - (wf - shift), dir > 0.0);
                out_px = sample_b_bilinear(bx, yf, true);
            } else if (u.op == 18u) {
                out_px = pa;
            } else {
                out_px = sample_a_bilinear(xf + shift, yf, true);
            }
        }
        case 19u, 20u: {
            let sign_y = select(1.0, -1.0, u.op == 19u);
            let shift = sign_y * ease * hf;
            let fy = yf - shift;
            if (fy >= 0.0 && fy < hf) {
                out_px = sample_a_bilinear(xf, fy, false);
            } else {
                let by = (((fy - sign_y * hf) % hf) + hf) % hf;
                out_px = sample_b_bilinear(xf, by, true);
            }
        }
        case 21u, 22u: {
            let zoom_in = (u.op == 21u);
            let cx = wf * 0.5;
            let cy = hf * 0.5;
            let s_a = select(1.0 + ease * 0.6, 1.0 / (1.0 + ease * 1.5), zoom_in);
            let s_b = select(1.0 / (1.5 - 0.5 * ease), 1.0 / (0.35 + 0.65 * ease), zoom_in);
            let dx = xf - cx;
            let dy = yf - cy;
            let sa = sample_a_bilinear(cx + dx * s_a, cy + dy * s_a, true);
            let sb = sample_b_bilinear(cx + dx * s_b, cy + dy * s_b, true);
            out_px = mix(sa, sb, ease);
        }
        case 23u: {
            let scale_x = max(abs(cos(t * 3.14159265359)), 0.02);
            let cx = wf * 0.5;
            let sx = cx + (xf - cx) / scale_x;
            if (t < 0.5) { out_px = sample_a_bilinear(sx, yf, false); }
            else { out_px = sample_b_bilinear(sx, yf, false); }
        }
        case 24u: {
            let scale_y = max(abs(1.0 - t * 2.0), 0.02);
            let cy = hf * 0.5;
            let sy = cy + (yf - cy) / scale_y;
            if (t < 0.5) { out_px = sample_a_bilinear(xf, sy, false); }
            else { out_px = sample_b_bilinear(xf, sy, false); }
        }
        default: { out_px = mix(pa, pb, t); }
    }

    dst[idx] = out_px;
}
"#;

