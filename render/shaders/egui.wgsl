struct EPC {
    screen: vec2f,
    pad: vec2f,
}

var<push_constant> epc: EPC;

@group(2) @binding(0) var etex: texture_2d<f32>;
@group(2) @binding(1) var esamp: sampler;

struct EIn {
    @location(0) pos: vec2f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
}

struct EOut {
    @builtin(position) p: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
}

fn to_linear(c: vec3f) -> vec3f {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3f(2.4));
    return select(hi, lo, c <= vec3f(0.04045));
}

@vertex
fn vs(v: EIn) -> EOut {
    var o: EOut;
    o.p = vec4f(2.0 * v.pos.x / epc.screen.x - 1.0, 2.0 * v.pos.y / epc.screen.y - 1.0, 0.0, 1.0);
    o.uv = v.uv;
    o.color = vec4f(to_linear(v.color.rgb), v.color.a);
    return o;
}

@fragment
fn fs(i: EOut) -> @location(0) vec4f {
    return i.color * textureSample(etex, esamp, i.uv);
}
