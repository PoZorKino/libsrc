struct TOut {
    @builtin(position) pos: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> TOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var o: TOut;
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

fn aces(x: vec3f) -> vec3f {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

@fragment
fn fs(i: TOut) -> @location(0) vec4f {
    let raw = textureLoad(hdr_in, vec2i(i.pos.xy), 0).rgb;
    if (frame.counts.y == 6u) {
        return vec4f(raw, 1.0);
    }
    if ((frame.counts.w & 8u) != 0u) {
        return vec4f(raw * frame.params.x, 1.0);
    }
    let c = raw * frame.params.x;
    if ((frame.counts.w & 16u) != 0u) {
        return vec4f(aces(c), 1.0);
    }
    return vec4f(saturate(c), 1.0);
}
