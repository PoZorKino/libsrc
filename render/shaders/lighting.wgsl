@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(frame.screen.xy);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let px = vec2i(id.xy);
    let d = textureLoad(gb_depth, px, 0);
    let uv = (vec2f(id.xy) + 0.5) * frame.screen.zw;
    let ndc = uv * 2.0 - 1.0;
    let mode = frame.counts.y;
    var color = frame.fog_color.rgb;
    var lin = 1e9;
    if (d > 0.0) {
        let wp = frame.inv_view_proj * vec4f(ndc, d, 1.0);
        let p = wp.xyz / wp.w;
        lin = frame.shadow_params.w / d;
        let albedo = textureLoad(gb_albedo, px, 0).rgb;
        let nf = textureLoad(gb_normal, px, 0);
        let flags = u32(nf.w + 0.5);
        var n = normalize(nf.xyz);
        let v = normalize(frame.cam_pos.xyz - p);
        if (dot(n, v) < 0.0) {
            n = -n;
        }
        let lmuv = textureLoad(gb_lmuv, px, 0).xy;
        if ((flags & 2u) != 0u) {
            color = albedo;
        } else {
            var baked = vec3f(0.0);
            var indirect = vec3f(0.0);
            if (lmuv.x >= 0.0) {
                baked = textureSampleLevel(lm_full, samp_clamp, lmuv, 0.0).rgb;
                if ((frame.counts.w & 4u) != 0u) {
                    indirect = textureSampleLevel(lm_indirect, samp_clamp, lmuv, 0.0).rgb;
                } else {
                    indirect = baked * frame.params.y;
                }
            }
            var direct = vec3f(0.0);
            if (mode != 0u && mode != 3u) {
                let noise = ign(vec2f(id.xy) + frame.vol.z * vec2f(7.13, 3.71) * 0.0);
                let nl = frame.counts.x;
                for (var i = 0u; i < nl; i++) {
                    let l = lights[i];
                    let lf = light_falloff(l, p);
                    if (lf.w <= 0.0) {
                        continue;
                    }
                    let ndl = dot(n, lf.xyz);
                    if (ndl <= 0.0) {
                        continue;
                    }
                    let sh = shadow_soft(l, p, n, noise);
                    direct += l.color * (lf.w * ndl * sh);
                }
            }
            if (mode == 0u) {
                color = albedo * baked;
            } else if (mode == 1u) {
                color = albedo * (direct + frame.fog_color.w);
            } else if (mode == 2u) {
                color = albedo * (direct + indirect);
            } else if (mode == 3u) {
                color = baked;
            } else if (mode == 4u) {
                color = direct;
            } else {
                color = indirect;
            }
        }
    }
    if ((frame.counts.w & 1u) != 0u) {
        let w = depth_slice(lin) - 0.5 / f32(textureDimensions(vol_integrated).z);
        let fv = textureSampleLevel(vol_integrated, samp_clamp, vec3f(uv, clamp(w, 0.0, 1.0)), 0.0);
        color = color * fv.a + fv.rgb;
        let pn = frame.inv_view_proj * vec4f(ndc, 1.0, 1.0);
        let ray = normalize(pn.xyz / pn.w - frame.cam_pos.xyz);
        var tmax = 4000.0;
        if (d > 0.0) {
            let wp = frame.inv_view_proj * vec4f(ndc, d, 1.0);
            tmax = length(wp.xyz / wp.w - frame.cam_pos.xyz);
        }
        let sn = fract(ign(vec2f(id.xy)) + frame.vol.z * 0.61803398875);
        color += scatter_local(frame.cam_pos.xyz, ray, tmax, sn);
    }
    textureStore(hdr_out, px, vec4f(color, 1.0));
}
