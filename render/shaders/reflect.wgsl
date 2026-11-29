struct RPC {
    vp: mat4x4f,
    tex: u32,
    tex2: u32,
    flags: u32,
    h: f32,
    obj: u32,
}

var<push_constant> rpc: RPC;

struct RIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) lmuv: vec2f,
    @location(4) alpha: f32,
}

struct ROut {
    @builtin(position) clip: vec4f,
    @location(0) wp: vec3f,
    @location(1) uv: vec2f,
    @location(2) lmuv: vec2f,
    @location(3) alpha: f32,
}

@vertex
fn vs(v: RIn) -> ROut {
    var o: ROut;
    let wp = (objs[rpc.obj] * vec4f(v.pos, 1.0)).xyz;
    o.clip = rpc.vp * vec4f(wp, 1.0);
    o.wp = wp;
    o.uv = v.uv;
    o.lmuv = v.lmuv;
    o.alpha = v.alpha;
    return o;
}

@fragment
fn fs(i: ROut) -> @location(0) vec4f {
    let c1 = textureSample(mat_tex[rpc.tex], samp_wrap, i.uv);
    var c2 = c1;
    if (rpc.tex2 != 0xffffffffu) {
        c2 = textureSample(mat_tex[rpc.tex2], samp_wrap, i.uv);
    }
    var c = c1;
    if ((rpc.flags & 16u) == 0u) {
        c = mix(c1, c2, i.alpha);
    }
    if (i.wp.z < rpc.h - 0.5) {
        discard;
    }
    if ((rpc.flags & 1u) != 0u && c.a < 0.5) {
        discard;
    }
    var col = c.rgb;
    if ((rpc.flags & 2u) != 0u) {
        col = c.rgb;
    } else if ((rpc.flags & 16u) != 0u) {
        col = c.rgb * vec3f(i.lmuv, i.alpha);
    } else if (i.lmuv.x >= 0.0) {
        col = c.rgb * textureSampleLevel(lm_full, samp_clamp, i.lmuv, 0.0).rgb;
    }
    return vec4f(col, 1.0);
}
