struct GPC {
    tex: u32,
    tex2: u32,
    flags: u32,
    pad: u32,
    vp: mat4x4f,
}

var<push_constant> gpc: GPC;


struct VIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) lmuv: vec2f,
    @location(4) alpha: f32,
}

struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) uv: vec2f,
    @location(2) lmuv: vec2f,
    @location(3) alpha: f32,
}

struct GOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
    @location(2) lmuv: vec4f,
}

@vertex
fn vs(v: VIn) -> VOut {
    var o: VOut;
    o.clip = gpc.vp * vec4f(v.pos, 1.0);
    o.normal = v.normal;
    o.uv = v.uv;
    o.lmuv = v.lmuv;
    o.alpha = v.alpha;
    return o;
}

@fragment
fn fs(i: VOut) -> GOut {
    let c1 = textureSample(mat_tex[gpc.tex], samp_wrap, i.uv);
    var c2 = c1;
    if (gpc.tex2 != 0xffffffffu) {
        c2 = textureSample(mat_tex[gpc.tex2], samp_wrap, i.uv);
    }
    let c = mix(c1, c2, i.alpha);
    let ab = textureSampleBias(mat_tex[gpc.tex], samp_wrap, i.uv, -2.0).a;
    let a = (ab - 0.5) / max(fwidth(ab), 1e-4) + 0.5;
    if ((gpc.flags & 1u) != 0u && a < 0.5) {
        discard;
    }
    var o: GOut;
    o.albedo = vec4f(c.rgb, 1.0);
    o.normal = vec4f(normalize(i.normal), f32(gpc.flags));
    o.lmuv = vec4f(i.lmuv, i.alpha, 0.0);
    return o;
}
