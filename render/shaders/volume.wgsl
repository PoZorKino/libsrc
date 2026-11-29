@compute @workgroup_size(4, 4, 4)
fn inject(@builtin(global_invocation_id) id: vec3u) {
    let dims = textureDimensions(vol_inject_out);
    if (id.x >= dims.x || id.y >= dims.y || id.z >= dims.z) {
        return;
    }
    let j = fract(ign(vec2f(id.xy) + vec2f(f32(id.z) * 5.588, f32(id.z) * 2.31)) + frame.vol.z * 0.61803398875);
    let s = (f32(id.z) + j) / f32(dims.z);
    let depth = slice_depth(s);
    let jx = fract(frame.vol.z * 0.7548776662 + ign(vec2f(id.yz) * 1.37)) - 0.5;
    let jy = fract(frame.vol.z * 0.5698402910 + ign(vec2f(id.zx) * 2.11)) - 0.5;
    let uv = (vec2f(id.xy) + 0.5 + vec2f(jx, jy) * 0.9) / vec2f(dims.xy);
    let pn = frame.inv_view_proj * vec4f(uv * 2.0 - 1.0, 1.0, 1.0);
    let ray = normalize(pn.xyz / pn.w - frame.cam_pos.xyz);
    let p = frame.cam_pos.xyz + ray * (depth / max(dot(ray, frame.cam_fwd.xyz), 0.05));
    let v = -ray;
    let density = frame.params.z * exp(-max(p.z - frame.fog_height.x, 0.0) * frame.fog_height.y);
    var scat = frame.fog_height.z * frame.sky_ambient.rgb / (4.0 * PI);
    let n = frame.counts.x;
    for (var i = 0u; i < n; i++) {
        let l = lights[i];
        if (l.kind != KIND_SUN) {
            continue;
        }
        let lf = light_falloff(l, p);
        if (lf.w <= 0.0) {
            continue;
        }
        let vis = shadow_hard(l, p);
        if (vis <= 0.0) {
            continue;
        }
        scat += l.color * lf.w * vis * hg(dot(-lf.xyz, v), frame.params.w);
    }
    var cur = vec4f(scat * density, density);
    let pc = frame.prev_view_proj * vec4f(p, 1.0);
    if (pc.w > 0.0 && frame.vol.w < 1.0) {
        let puv = (pc.xy / pc.w) * 0.5 + 0.5;
        let ps = depth_slice(pc.w);
        if (all(puv >= vec2f(0.0)) && all(puv <= vec2f(1.0)) && ps <= 1.0) {
            let hist = textureSampleLevel(vol_history, samp_clamp, vec3f(puv, ps), 0.0);
            cur = mix(hist, cur, frame.vol.w);
        }
    }
    textureStore(vol_inject_out, vec3i(id), cur);
}

@compute @workgroup_size(8, 8, 1)
fn integrate(@builtin(global_invocation_id) id: vec3u) {
    let dims = textureDimensions(vol_integrated_out);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    var accum = vec3f(0.0);
    var t = 1.0;
    var d0 = 0.0;
    for (var z = 0u; z < dims.z; z++) {
        let d1 = slice_depth(f32(z + 1u) / f32(dims.z));
        let thick = d1 - d0;
        d0 = d1;
        let s = textureLoad(vol_inject_in, vec3i(vec2i(id.xy), i32(z)), 0);
        let sigma = max(s.a, 1e-7);
        let tr = exp(-sigma * thick);
        accum += t * (s.rgb - s.rgb * tr) / sigma;
        t *= tr;
        textureStore(vol_integrated_out, vec3i(vec2i(id.xy), i32(z)), vec4f(accum, t));
    }
}
