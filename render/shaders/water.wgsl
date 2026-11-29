struct WPC {
    vp: mat4x4f,
    fog: vec4f,
    prm: vec4f,
    tex: vec4u,
}

var<push_constant> wpc: WPC;

struct WIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) lmuv: vec2f,
    @location(4) alpha: f32,
}

struct WOut {
    @builtin(position) clip: vec4f,
    @location(0) wp: vec3f,
    @location(1) uv: vec2f,
}

@vertex
fn vs(v: WIn) -> WOut {
    var o: WOut;
    o.clip = wpc.vp * vec4f(v.pos, 1.0);
    o.wp = v.pos;
    o.uv = v.uv;
    return o;
}

fn to_gamma(v: vec2f) -> vec2f {
    return pow(max(v, vec2f(0.0)), vec2f(1.0 / 2.2));
}

fn depth_px(uv: vec2f) -> f32 {
    let size = vec2f(frame.screen.xy);
    let p = vec2i(clamp(uv * size, vec2f(0.0), size - 1.0));
    return textureLoad(gb_depth, p, 0);
}

@fragment
fn fs(i: WOut) -> @location(0) vec4f {
    let t = wpc.prm.x;
    let near = frame.shadow_params.w;
    let n1 = textureSample(mat_tex[wpc.tex.x], samp_wrap, i.uv * 1.0 + t * vec2f(0.021, 0.013)).rg;
    let n2 = textureSample(mat_tex[wpc.tex.x], samp_wrap, i.uv * 1.63 - t * vec2f(0.017, 0.026)).rg;
    let tn = ((to_gamma(n1) * 2.0 - 1.0) + (to_gamma(n2) * 2.0 - 1.0)) * 0.5;
    let n = normalize(vec3f(tn * wpc.prm.y * 0.6, 1.0));
    let v = normalize(frame.cam_pos.xyz - i.wp);

    let suv = i.clip.xy * frame.screen.zw;
    let lin_s = near / max(i.clip.z, 1e-7);
    var ruv = suv + tn * 0.04 * saturate(200.0 / lin_s + 0.2);
    var db = depth_px(ruv);
    var lin_b = select(1e9, near / db, db > 0.0);
    if (lin_b < lin_s) {
        ruv = suv;
        db = depth_px(ruv);
        lin_b = select(1e9, near / db, db > 0.0);
    }
    var refr = textureSampleLevel(hdr_copy, samp_clamp, ruv, 0.0).rgb;
    let thick = max(lin_b - lin_s, 0.0);
    let fogend = max(wpc.fog.w, 8.0);
    let absorb = 1.0 - exp(-thick / fogend * 2.0);
    refr = mix(refr, wpc.fog.rgb * frame.sky_ambient.w, absorb);

    let r = reflect(-v, n);
    let sky = sky_color(normalize(vec3f(r.xy, max(r.z, 0.12)))) * frame.sky_ambient.w;
    var refl = sky;
    var ts = 8.0;
    var prev = 0.0;
    var hit = false;
    var huv = vec2f(0.0);
    for (var k = 0; k < 48; k++) {
        let c = frame.view_proj * vec4f(i.wp + r * ts, 1.0);
        if (c.w <= 0.0) {
            break;
        }
        let quv = (c.xy / c.w) * 0.5 + 0.5;
        if (any(quv < vec2f(0.0)) || any(quv > vec2f(1.0))) {
            break;
        }
        let sd = depth_px(quv);
        let lin_sc = select(1e9, near / sd, sd > 0.0);
        if (c.w > lin_sc) {
            var a = prev;
            var b = ts;
            for (var m = 0; m < 6; m++) {
                let mid = (a + b) * 0.5;
                let cm = frame.view_proj * vec4f(i.wp + r * mid, 1.0);
                let um = (cm.xy / cm.w) * 0.5 + 0.5;
                let dm = depth_px(um);
                let lm = select(1e9, near / dm, dm > 0.0);
                if (cm.w > lm) {
                    b = mid;
                } else {
                    a = mid;
                }
            }
            let cb = frame.view_proj * vec4f(i.wp + r * b, 1.0);
            let ub = (cb.xy / cb.w) * 0.5 + 0.5;
            let db = depth_px(ub);
            let lb = select(1e9, near / db, db > 0.0);
            if (cb.w - lb < max(b * 0.08, 16.0)) {
                hit = true;
                huv = ub;
            }
            break;
        }
        prev = ts;
        ts *= 1.12;
    }
    if (hit) {
        let wob = tn * 0.035 * saturate(300.0 / lin_s + 0.15);
        let edge = min(min(huv.x, 1.0 - huv.x), min(huv.y, 1.0 - huv.y));
        let fade = saturate(edge * 8.0);
        refl = mix(sky, textureSampleLevel(hdr_copy, samp_clamp, huv + wob, 0.0).rgb, fade);
    }
    refl *= wpc.prm.z;

    let f = 0.02 + 0.98 * pow(1.0 - saturate(dot(n, v)), 5.0);
    var col = mix(refr, refl, f);

    if (frame.extra.x != 0xffffffffu) {
        let l = lights[frame.extra.x];
        let ls = -l.dir;
        let h = normalize(ls + v);
        let sh = shadow_hard(l, i.wp + vec3f(0.0, 0.0, 2.0));
        col += l.color * pow(max(dot(n, h), 0.0), 2500.0) * 3.0 * sh * max(ls.z, 0.0);
    }

    if ((frame.counts.w & 1u) != 0u) {
        let w = depth_slice(lin_s) - 0.5 / f32(textureDimensions(vol_integrated).z);
        let fv = textureSampleLevel(vol_integrated, samp_clamp, vec3f(suv, clamp(w, 0.0, 1.0)), 0.0);
        col = col * fv.a + fv.rgb;
    }
    return vec4f(col, 1.0);
}
