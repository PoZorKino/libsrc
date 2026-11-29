struct WPC {
    vp: mat4x4f,
    fog: vec4f,
    prm: vec4f,
    tex: vec4u,
    wat: vec4f,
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

fn depth_px(uv: vec2f) -> f32 {
    let size = vec2f(frame.screen.xy);
    let p = vec2i(clamp(uv * size, vec2f(0.0), size - 1.0));
    return textureLoad(gb_depth, p, 0);
}

fn bump(uv: vec2f) -> vec4f {
    let s = textureSample(mat_tex[wpc.tex.x], samp_wrap, uv);
    let g = pow(max(s.rgb, vec3f(0.0)), vec3f(1.0 / 2.2));
    return vec4f(g * 2.0 - 1.0, s.a);
}

fn fog_alpha(suv: vec2f, lin_s: f32) -> f32 {
    let d = depth_px(suv);
    let lin_b = select(1e9, frame.shadow_params.w / d, d > 0.0);
    let range = max(wpc.fog.w - wpc.wat.x, 1.0);
    return saturate(max(lin_b - lin_s, 0.0) / range);
}

@fragment
fn fs(i: WOut) -> @location(0) vec4f {
    let t = wpc.prm.x;
    let near = frame.shadow_params.w;
    let scroll1 = vec2f(wpc.prm.y, wpc.prm.z);
    let scroll2 = vec2f(bitcast<f32>(wpc.tex.y), bitcast<f32>(wpc.tex.z));

    var nrm = bump(i.uv);
    if (abs(scroll1.x) > 0.0) {
        let f45 = vec2f(i.uv.x + i.uv.y, i.uv.y - i.uv.x);
        let n1 = bump(f45 * 0.1 + t * scroll1);
        let n2 = bump(vec2f(i.uv.y, i.uv.x) * 0.45 + t * scroll2);
        nrm = 0.33 * (nrm + n1 + n2);
    }

    let suv = i.clip.xy * frame.screen.zw;
    let lin_s = near / max(i.clip.z, 1e-7);
    var fog_d = fog_alpha(suv, lin_s);

    let ofs = nrm.xy * nrm.w * fog_d;
    let refl_uv = suv + ofs * wpc.wat.z;
    var refr_uv = suv + ofs * wpc.wat.y;
    let db = depth_px(refr_uv);
    let lin_b = select(1e9, near / db, db > 0.0);
    if (lin_b < lin_s) {
        refr_uv = suv;
    } else {
        fog_d = fog_alpha(refr_uv, lin_s);
    }

    let rs = textureSampleLevel(refl_tex, samp_clamp, refl_uv, 0.0);
    let eye = normalize(frame.cam_pos.xyz - i.wp);
    let rdir = reflect(-eye, normalize(vec3f(nrm.xy, max(nrm.z, 0.2))));
    let sky = sky_color(normalize(vec3f(rdir.xy, max(rdir.z, 0.05)))) * frame.sky_ambient.w;
    let refl = mix(sky, rs.rgb, rs.a);

    var refr = textureSampleLevel(hdr_copy, samp_clamp, refr_uv, 0.0).rgb;
    refr = mix(refr, wpc.fog.rgb * frame.sky_ambient.w, saturate(fog_d - 0.05));

    let ndv = saturate(dot(eye, nrm.xyz));
    var f = pow(1.0 - ndv, 5.0);
    f *= saturate((fog_d - 0.05) * 20.0);
    var col = mix(refr, refl, f);

    if (wpc.prm.w > 0.5 && wpc.prm.w < 1.5) {
        col = refr;
    } else if (wpc.prm.w > 1.5 && wpc.prm.w < 2.5) {
        col = refl;
    } else if (wpc.prm.w > 2.5) {
        col = vec3f(f, rs.a, fog_d);
    }

    if ((frame.counts.w & 1u) != 0u) {
        let w = depth_slice(lin_s) - 0.5 / f32(textureDimensions(vol_integrated).z);
        let fv = textureSampleLevel(vol_integrated, samp_clamp, vec3f(suv, clamp(w, 0.0, 1.0)), 0.0);
        col = col * fv.a + fv.rgb;
    }
    return vec4f(col, 1.0);
}
