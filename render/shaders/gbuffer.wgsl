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
    @location(5) luv: vec2f,
}

struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) uv: vec2f,
    @location(2) lmuv: vec2f,
    @location(3) alpha: f32,
    @location(4) vdepth: f32,
    @location(5) luv: vec2f,
}

struct GOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
    @location(2) lmuv: vec4f,
}

@vertex
fn vs(v: VIn) -> VOut {
    var o: VOut;
    let om = objs[gpc.pad];
    o.clip = gpc.vp * (om * vec4f(v.pos, 1.0));
    o.normal = (om * vec4f(v.normal, 0.0)).xyz;
    o.uv = v.uv;
    o.lmuv = v.lmuv;
    o.alpha = v.alpha;
    o.vdepth = o.clip.w;
    o.luv = v.luv;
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
    var fogf = 0.0;
    if ((gpc.flags & 8u) != 0u && frame.sky_fog.w > 0.5) {
        fogf = saturate((i.vdepth - frame.sky_fog.x) / max(frame.sky_fog.y - frame.sky_fog.x, 1.0)) * frame.sky_fog.z;
    }
    o.lmuv = vec4f(i.lmuv, i.alpha, fogf);
    if ((gpc.flags & 24u) == 0u) {
        o.lmuv = vec4f(i.lmuv, i.luv);
    }
    return o;
}
