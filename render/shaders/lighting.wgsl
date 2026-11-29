@group(1) @binding(0) var mat_tex: binding_array<texture_2d<f32>>;

fn sky_sample(d: vec3f) -> vec3f {
    let a = abs(d);
    var idx = 0u;
    var uv = vec2f(0.5);
    if (a.x >= a.y && a.x >= a.z) {
        if (d.x > 0.0) {
            idx = frame.sky_tex0.x;
            uv = vec2f(-d.y, -d.z) / a.x;
        } else {
            idx = frame.sky_tex0.y;
            uv = vec2f(d.y, -d.z) / a.x;
        }
    } else if (a.y >= a.z) {
        if (d.y > 0.0) {
            idx = frame.sky_tex0.z;
            uv = vec2f(d.x, -d.z) / a.y;
        } else {
            idx = frame.sky_tex0.w;
            uv = vec2f(-d.x, -d.z) / a.y;
        }
    } else {
        if (d.z > 0.0) {
            idx = frame.sky_tex1.x;
            uv = vec2f(-d.y, d.x) / a.z;
        } else {
            idx = frame.sky_tex1.y;
            uv = vec2f(-d.y, -d.x) / a.z;
        }
    }
    let t = uv * 0.5 + 0.5;
    return textureSampleLevel(mat_tex[idx], samp_clamp, t, 0.0).rgb;
}

fn sky_paint(d: vec3f) -> vec3f {
    let up = saturate(d.z);
    var c = mix(frame.sp1.xyz, frame.sp0.xyz, pow(up, frame.sp0.w));
    let horizon = pow(1.0 - abs(d.z), 8.0 / max(frame.sp1.w, 0.05));
    let sun_h = normalize(vec2f(frame.sp3.x, frame.sp3.y) + vec2f(1e-4, 0.0));
    let toward = dot(normalize(d.xy + vec2f(1e-5, 0.0)), sun_h) * 0.5 + 0.5;
    c += frame.sp2.xyz * horizon * mix(0.35, 1.0, toward) * 0.25;
    if (frame.sp3.w > 0.0) {
        let s = dot(d, frame.sp3.xyz);
        c += frame.sp4.xyz * pow(saturate(s), 2000.0 / frame.sp3.w);
    }
    if (frame.sky_tex1.w != 0u && d.z > 0.0) {
        let p = d.xy / (d.z + 0.25) * frame.sp2.w * 0.5 + vec2f(frame.cam_pos.w, frame.cam_pos.w * 0.3);
        let cl = textureSampleLevel(mat_tex[frame.sky_tex1.w], samp_wrap, p, 0.0);
        c += cl.rgb * (frame.sp4.w * 6.0) * saturate(d.z * 4.0);
    }
    return c;
}

var<workgroup> tile_max: atomic<u32>;
var<workgroup> tile_count: atomic<u32>;
var<workgroup> tile_lights: array<u32, 512>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3u) {
    let size = vec2u(frame.screen.xy);
    if (li == 0u) {
        atomicStore(&tile_max, 0u);
        atomicStore(&tile_count, 0u);
    }
    workgroupBarrier();
    let inside = id.x < size.x && id.y < size.y;
    let px = vec2i(min(id.xy, size - 1u));
    let d = textureLoad(gb_depth, px, 0);
    var lin = 1e9;
    if (d > 0.0) {
        lin = frame.shadow_params.w / d;
    }
    atomicMax(&tile_max, bitcast<u32>(min(lin, 1e8)));
    workgroupBarrier();
    let zmax = bitcast<f32>(atomicLoad(&tile_max));
    let t0 = vec2f(wg.xy * 16u) * frame.screen.zw * 2.0 - 1.0;
    let t1 = vec2f(wg.xy * 16u + 16u) * frame.screen.zw * 2.0 - 1.0;
    let nl = frame.counts.x;
    for (var i = li; i < nl; i += 256u) {
        if (light_in_tile(lights[i], t0, t1, zmax)) {
            let k = atomicAdd(&tile_count, 1u);
            if (k < 512u) {
                tile_lights[k] = i;
            }
        }
    }
    workgroupBarrier();
    let tn = min(atomicLoad(&tile_count), 512u);
    if (!inside) {
        return;
    }

    let uv = (vec2f(id.xy) + 0.5) * frame.screen.zw;
    let ndc = uv * 2.0 - 1.0;
    let mode = frame.counts.y;
    let pn0 = frame.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let ray = normalize(pn0.xyz / pn0.w - frame.cam_pos.xyz);
    let sky_t = saturate(ray.z * 1.5);
    var color = mix(vec3f(0.62, 0.70, 0.82), vec3f(0.22, 0.38, 0.72), sqrt(sky_t)) * frame.sky_ambient.w;
    if (frame.sky_tex1.z == 1u) {
        color = sky_sample(ray) * frame.sky_ambient.w;
    } else if (frame.sky_tex1.z == 2u) {
        color = sky_paint(ray) * frame.sky_ambient.w;
    }
    var tmax = 4000.0;
    if (d > 0.0) {
        let wp = frame.inv_view_proj * vec4f(ndc, d, 1.0);
        let p = wp.xyz / wp.w;
        tmax = length(p - frame.cam_pos.xyz);
        let albedo = textureLoad(gb_albedo, px, 0).rgb;
        let nf = textureLoad(gb_normal, px, 0);
        let flags = u32(nf.w + 0.5);
        if ((flags & 8u) != 0u) {
            tmax = 4000.0;
            lin = 1e9;
        }
        var n = normalize(nf.xyz);
        if (dot(n, -ray) < 0.0) {
            n = -n;
        }
        let lmv = textureLoad(gb_lmuv, px, 0);
        let lmuv = lmv.xy;
        if ((flags & 2u) != 0u) {
            color = albedo;
        } else if ((flags & 8u) != 0u) {
            if ((flags & 16u) != 0u) {
                color = albedo * lmv.xyz;
            } else {
                color = albedo * textureSampleLevel(lm_full, samp_clamp, lmuv, 0.0).rgb;
            }
        } else {
            var baked = vec3f(0.0);
            var indirect = vec3f(0.0);
            var estimate = false;
            if ((flags & 16u) != 0u) {
                baked = lmv.xyz;
                estimate = true;
            } else if (lmuv.x >= 0.0) {
                baked = textureSampleLevel(lm_full, samp_clamp, lmuv, 0.0).rgb;
                if ((frame.counts.w & 4u) != 0u) {
                    indirect = textureSampleLevel(lm_indirect, samp_clamp, lmuv, 0.0).rgb;
                } else {
                    estimate = true;
                }
            }
            var direct = vec3f(0.0);
            if (mode != 0u && mode != 3u) {
                let noise = ign(vec2f(id.xy));
                for (var j = 0u; j < tn; j++) {
                    let l = lights[tile_lights[j]];
                    if (estimate && l.extra.y > 0.5) {
                        continue;
                    }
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
                direct += frame.sky_ambient.rgb * sky_visibility(p, n, noise);
                if (estimate) {
                    indirect = max(baked - direct, vec3f(0.0)) * frame.params.y;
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
            } else if (mode == 6u) {
                let ci = sun_cascade(p);
                var cc = vec3f(0.3);
                if (ci == 0) { cc = vec3f(1.0, 0.2, 0.2); }
                if (ci == 1) { cc = vec3f(0.2, 1.0, 0.2); }
                if (ci == 2) { cc = vec3f(0.2, 0.2, 1.0); }
                if (ci == 3) { cc = vec3f(1.0, 1.0, 0.2); }
                color = cc * (0.3 + 0.7 * direct.y / max(direct.y + 0.5, 0.01));
            } else {
                color = indirect;
            }
        }
    }
    if ((frame.counts.w & 1u) != 0u) {
        let w = depth_slice(lin) - 0.5 / f32(textureDimensions(vol_integrated).z);
        let fv = textureSampleLevel(vol_integrated, samp_clamp, vec3f(uv, clamp(w, 0.0, 1.0)), 0.0);
        color = color * fv.a + fv.rgb;
        if (frame.params.z > 0.0) {
            color += textureSampleLevel(scatter_in, samp_clamp, uv, 0.0).rgb;
        }
    }
    textureStore(hdr_out, px, vec4f(color, 1.0));
}

@compute @workgroup_size(16, 16, 1)
fn scatter(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3u) {
    let hs = textureDimensions(scatter_out);
    let size = vec2u(frame.screen.xy);
    if (li == 0u) {
        atomicStore(&tile_max, 0u);
        atomicStore(&tile_count, 0u);
    }
    workgroupBarrier();
    let inside = id.x < hs.x && id.y < hs.y;
    let fp = vec2i(min(id.xy * 2u + 1u, size - 1u));
    let d = textureLoad(gb_depth, fp, 0);
    var lin = 1e9;
    if (d > 0.0) {
        lin = frame.shadow_params.w / d;
    }
    atomicMax(&tile_max, bitcast<u32>(min(lin, 1e8)));
    workgroupBarrier();
    let zmax = bitcast<f32>(atomicLoad(&tile_max));
    let t0 = vec2f(wg.xy * 32u) * frame.screen.zw * 2.0 - 1.0;
    let t1 = vec2f(wg.xy * 32u + 32u) * frame.screen.zw * 2.0 - 1.0;
    let nl = frame.counts.x;
    for (var i = li; i < nl; i += 256u) {
        let l = lights[i];
        if (l.kind != KIND_SUN && l.shadow >= 0 && light_in_tile(l, t0, t1, zmax)) {
            let k = atomicAdd(&tile_count, 1u);
            if (k < 512u) {
                tile_lights[k] = i;
            }
        }
    }
    workgroupBarrier();
    let tn = min(atomicLoad(&tile_count), 512u);
    if (!inside) {
        return;
    }
    let uv = (vec2f(fp) + 0.5) * frame.screen.zw;
    let ndc = uv * 2.0 - 1.0;
    let pn0 = frame.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let ray = normalize(pn0.xyz / pn0.w - frame.cam_pos.xyz);
    var tmax = 4000.0;
    if (d > 0.0) {
        let flags = u32(textureLoad(gb_normal, fp, 0).w + 0.5);
        if ((flags & 8u) == 0u) {
            let wp = frame.inv_view_proj * vec4f(ndc, d, 1.0);
            tmax = length(wp.xyz / wp.w - frame.cam_pos.xyz);
        }
    }
    let sn = ign(vec2f(id.xy) + vec2f(17.0, 59.0));
    var sum = vec3f(0.0);
    for (var j = 0u; j < tn; j++) {
        sum += scatter_light(lights[tile_lights[j]], frame.cam_pos.xyz, ray, tmax, sn);
    }
    textureStore(scatter_out, vec2i(id.xy), vec4f(sum, 1.0));
}
