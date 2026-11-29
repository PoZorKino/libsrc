@group(0) @binding(26) var acc_l: acceleration_structure;

fn contact(l: Light, p: vec3f, ng: vec3f, ld: vec3f) -> f32 {
    if (l.kind == KIND_SUN) {
        return ray_vis(l, p, ng, ld, 96.0);
    }
    return ray_vis(l, p, ng, ld, 1e5);
}

fn ray_vis(l: Light, p: vec3f, ng: vec3f, ld: vec3f, reach: f32) -> f32 {
    var tmax = reach;
    if (l.kind != KIND_SUN) {
        tmax = min(tmax, length(l.pos - p) - 2.0);
    }
    if (tmax <= 0.5) {
        return 1.0;
    }
    var rq: ray_query;
    rayQueryInitialize(&rq, acc_l, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.05, tmax, p + ng * 0.75, ld));
    rayQueryProceed(&rq);
    return select(0.0, 1.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
}

fn wpos_at(q: vec2i, size: vec2u) -> vec4f {
    let c = clamp(q, vec2i(0), vec2i(size) - 1);
    let dd = textureLoad(gb_depth, c, 0);
    let u = (vec2f(c) + 0.5) * frame.screen.zw * 2.0 - 1.0;
    let w = frame.inv_view_proj * vec4f(u, max(dd, 1e-7), 1.0);
    return vec4f(w.xyz / w.w, dd);
}

fn sun_map_ok(l: Light, p: vec3f) -> bool {
    let ci = sun_cascade(p);
    if (ci < 0) {
        return false;
    }
    let c = shadow_mats[l.shadow + ci] * vec4f(p, 1.0);
    let uv = c.xy * 0.5 + 0.5;
    return all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0)) && c.z <= 1.0;
}

fn geo_normal(px: vec2i, p: vec3f, size: vec2u, fallback: vec3f) -> vec3f {
    let r = wpos_at(px + vec2i(1, 0), size);
    let l = wpos_at(px - vec2i(1, 0), size);
    let u = wpos_at(px + vec2i(0, 1), size);
    let d = wpos_at(px - vec2i(0, 1), size);
    var dx = r.xyz - p;
    if (length(p - l.xyz) < length(dx) || r.w <= 0.0) {
        dx = p - l.xyz;
    }
    var dy = u.xyz - p;
    if (length(p - d.xyz) < length(dy) || u.w <= 0.0) {
        dy = p - d.xyz;
    }
    var g = cross(dx, dy);
    if (length(g) < 1e-8) {
        return fallback;
    }
    g = normalize(g);
    if (dot(g, fallback) < 0.0) {
        g = -g;
    }
    if (dot(g, fallback) < 0.9) {
        return fallback;
    }
    return g;
}

var<workgroup> tile_max: atomic<u32>;
var<workgroup> tile_min: atomic<u32>;
var<workgroup> tile_count: atomic<u32>;
var<workgroup> tile_lights: array<u32, 1024>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3u) {
    let size = vec2u(frame.screen.xy);
    if (li == 0u) {
        atomicStore(&tile_max, 0u);
        atomicStore(&tile_min, 0x7f7fffffu);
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
    if (inside && d > 0.0) {
        atomicMin(&tile_min, bitcast<u32>(lin));
    }
    workgroupBarrier();
    let zmax = bitcast<f32>(atomicLoad(&tile_max));
    let zmin = min(bitcast<f32>(atomicLoad(&tile_min)), zmax);
    let t0 = vec2f(wg.xy * 16u) * frame.screen.zw * 2.0 - 1.0;
    let t1 = vec2f(wg.xy * 16u + 16u) * frame.screen.zw * 2.0 - 1.0;
    let nl = frame.counts.x;
    for (var i = li; i < nl; i += 256u) {
        if (light_in_tile_z(lights[i], t0, t1, zmin, zmax)) {
            let k = atomicAdd(&tile_count, 1u);
            if (k < 1024u) {
                tile_lights[k] = i;
            }
        }
    }
    workgroupBarrier();
    let tn = min(atomicLoad(&tile_count), 1024u);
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
            color = mix(color, frame.sky_fog_color.rgb, lmv.w);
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
            if ((mode != 0u && mode != 3u && mode < 8u) || mode == 12u) {
                let noise = ign(vec2f(id.xy));
                let ng = geo_normal(px, p, size, n);
                for (var j = 0u; j < tn; j++) {
                    let l = lights[tile_lights[j]];
                    let lf = light_falloff(l, p);
                    if (lf.w <= 0.0) {
                        continue;
                    }
                    let ndl = dot(n, lf.xyz);
                    if (ndl <= 0.0) {
                        continue;
                    }
                    let term = smoothstep(0.0, 0.08, dot(ng, lf.xyz));
                    if (term <= 0.0) {
                        continue;
                    }
                    let contrib = max(l.color.x, max(l.color.y, l.color.z)) * lf.w * ndl;
                    var sh = 0.0;
                    if (contrib < 0.0004) {
                        sh = term;
                    } else if (l.shadow < 0 || contrib < 0.03) {
                        sh = ray_vis(l, p, ng, lf.xyz, 1e5) * term;
                    } else {
                        sh = shadow_soft(l, p, ng, noise) * term;
                        if (sh > 0.0) {
                            sh *= contact(l, p, ng, lf.xyz);
                        }
                    }
                    direct += l.color * (lf.w * ndl * sh);
                }
                var sv = sky_visibility(p, n, noise);
                if ((flags & 24u) == 0u && lmuv.x >= 0.0) {
                    sv = textureSampleLevel(skyvis_in, samp_clamp, lmv.zw, 0.0).r;
                }
                direct += frame.sky_ambient.rgb * sv;
                if (mode == 12u) {
                    direct = vec3f(sv, fract(lmv.z * 512.0), fract(lmv.w * 512.0));
                }
                if (estimate) {
                    indirect = max(baked - direct, vec3f(0.0)) * frame.params.y;
                }
            }
            if (mode >= 8u && mode != 12u) {
                var rest = baked;
                var slots = vec3f(0.0);
                var dbg = vec3f(0.0);
                var bounce = vec3f(0.0);
                if ((flags & 16u) == 0u && lmuv.x >= 0.0) {
                    let nl = frame.counts.x;
                    let lsz = vec2f(textureDimensions(lrest_in));
                    let lim = vec2i(lsz) - 1;
                    let fp = lmv.zw * lsz - 0.5;
                    let b0 = floor(fp);
                    let fr = fp - b0;
                    let st0 = textureLoad(lstate_in, clamp(vec2i(round(fp)), vec2i(0), lim), 0).xy;
                    var mw = vec4f(0.0);
                    var ww = vec4f(0.0);
                    var miss = vec4f(0.0);
                    var rs = vec3f(0.0);
                    var rw = 0.0;
                    for (var k = 0; k < 4; k++) {
                        let o = vec2i(k & 1, k >> 1u);
                        let q = clamp(vec2i(b0) + o, vec2i(0), lim);
                        let rv = textureLoad(lrest_in, q, 0);
                        if (abs(rv.a) < 0.5) {
                            continue;
                        }
                        let w = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4;
                        let st = textureLoad(lstate_in, q, 0).xy;
                        let m = textureLoad(lmask_in, q, 0);
                        var r = rv.rgb;
                        for (var t = 0u; t < 4u; t++) {
                            let lt = slot_of(st, t);
                            if (lt >= nl) {
                                continue;
                            }
                            var in0 = false;
                            for (var j = 0u; j < 4u; j++) {
                                if (slot_of(st0, j) == lt) {
                                    in0 = true;
                                }
                            }
                            if (!in0) {
                                r += unshadowed(lights[lt], p, n) * m[t];
                            }
                        }
                        for (var j = 0u; j < 4u; j++) {
                            let li = slot_of(st0, j);
                            if (li == 0xffffu) {
                                continue;
                            }
                            var found = false;
                            for (var t = 0u; t < 4u; t++) {
                                if (slot_of(st, t) == li) {
                                    mw[j] += m[t] * w;
                                    ww[j] += w;
                                    found = true;
                                }
                            }
                            if (!found) {
                                miss[j] += w;
                            }
                        }
                        rs += r * w;
                        rw += w;
                    }
                    let noise = ign(vec2f(id.xy));
                    let ng = geo_normal(px, p, size, n);
                    var sub = vec3f(0.0);
                    for (var j = 0u; j < 4u; j++) {
                        let li = slot_of(st0, j);
                        if (li >= nl) {
                            continue;
                        }
                        let l = lights[li];
                        let u = unshadowed(l, p, n);
                        var mm = mw[j] / max(ww[j], 1e-6);
                        if (ww[j] <= 0.0) {
                            mm = 0.0;
                        }
                        sub += u * mm * miss[j];
                        var ms = mm;
                        var smw = 0.0;
                        if (l.shadow >= 0 && (frame.counts.w & 2u) != 0u) {
                            if (l.kind == KIND_SUN) {
                                if (sun_map_ok(l, p)) {
                                    let vz = dot(p - frame.cam_pos.xyz, frame.cam_fwd.xyz);
                                    let far = frame.cascade_splits[3];
                                    smw = 1.0 - smoothstep(far * 0.8, far, vz);
                                }
                            } else {
                                smw = 1.0;
                            }
                        }
                        if (smw > 0.0) {
                            let lf = light_falloff(l, p);
                            var sm = shadow_soft(l, p, ng, noise) * smoothstep(0.0, 0.08, dot(ng, lf.xyz));
                            if (sm > 0.0) {
                                sm *= contact(l, p, ng, lf.xyz);
                            }
                            ms = mix(mm, sm, smw);
                        }
                        if (ww[j] <= 0.0 && smw <= 0.0) {
                            continue;
                        }
                        slots += u * ms;
                        if (j < 3u) {
                            dbg[j] = ms;
                        }
                    }
                    rest = max((rs - sub) / max(rw, 1e-4), vec3f(0.0));
                    let ts = 1.0 / lsz;
                    var bs = vec3f(0.0);
                    var bw = 0.0;
                    for (var by = -1; by <= 1; by++) {
                        for (var bx = -1; bx <= 1; bx++) {
                            let q = lmv.zw + vec2f(f32(bx), f32(by)) * ts * 0.75;
                            let lv = textureSampleLevel(lrest_in, samp_clamp, q, 0.0);
                            if (abs(lv.a) <= 0.5) {
                                continue;
                            }
                            let w = select(0.6, 1.0, bx == 0 && by == 0);
                            bs += textureSampleLevel(bounce_in, samp_clamp, q, 0.0).rgb * w;
                            bw += w;
                        }
                    }
                    bounce = bs / max(bw, 1e-4) * frame.params.y;
                }
                if (mode == 8u) {
                    color = albedo * (rest + slots + bounce);
                } else if (mode == 10u) {
                    color = dbg;
                } else if (mode == 11u) {
                    color = bounce;
                } else {
                    color = rest + slots;
                }
            } else if (mode == 0u) {
                color = albedo * baked;
            } else if (mode == 1u) {
                color = albedo * (direct + frame.fog_color.w);
            } else if (mode == 2u) {
                color = albedo * (direct + indirect);
            } else if (mode == 3u) {
                color = baked;
            } else if (mode == 4u || mode == 12u) {
                color = direct;
            } else if (mode == 7u) {
                color = vec3f(0.0);
                if (frame.extra.x != 0xffffffffu) {
                    let l = lights[frame.extra.x];
                    let ng2 = geo_normal(px, p, size, n);
                    color = vec3f(shadow_soft(l, p, ng2, 0.5), shadow_hard(l, p), f32(sun_cascade(p) + 1) * 0.25);
                }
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
            let sts = 1.0 / vec2f(textureDimensions(scatter_in));
            var sc = vec3f(0.0);
            let gk = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
            for (var sy = -2; sy <= 2; sy++) {
                for (var sx = -2; sx <= 2; sx++) {
                    let sw = gk[sx + 2] * gk[sy + 2];
                    sc += textureSampleLevel(scatter_in, samp_clamp, uv + vec2f(f32(sx), f32(sy)) * sts, 0.0).rgb * sw;
                }
            }
            color += sc / 256.0;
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
            if (k < 1024u) {
                tile_lights[k] = i;
            }
        }
    }
    workgroupBarrier();
    let tn = min(atomicLoad(&tile_count), 1024u);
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
