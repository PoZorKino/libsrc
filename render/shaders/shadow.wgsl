struct SPC {
    vp: mat4x4f,
}

var<push_constant> spc: SPC;

@vertex
fn vs(@location(0) pos: vec3f) -> @builtin(position) vec4f {
    return spc.vp * vec4f(pos, 1.0);
}
