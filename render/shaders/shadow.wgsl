struct SPC {
    vp: mat4x4f,
    obj: u32,
}

var<push_constant> spc: SPC;

@vertex
fn vs(@location(0) pos: vec3f) -> @builtin(position) vec4f {
    return spc.vp * (objs[spc.obj] * vec4f(pos, 1.0));
}
