use crate::vkctx::{Buffer, Ctx, Image, ImageDesc};
use crate::vtf::TexFormat;
use crate::world::{LightKind, World};
use anyhow::Result;
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use gpu_allocator::MemoryLocation;
use std::ffi::CStr;

pub const NEAR: f32 = 4.0;
const SHADOW_RES: u32 = 2048;
const MAX_SPOTS: usize = 40;
const MAX_CUBES: usize = 128;
const CASCADES: usize = 4;
const SKY_DIRS: u32 = 24;
const VOL_DIMS: [u32; 3] = [240, 136, 160];

const COLOR_FMT_ALBEDO: vk::Format = vk::Format::R8G8B8A8_SRGB;
const COLOR_FMT_NORMAL: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const COLOR_FMT_LMUV: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
const DEPTH_FMT: vk::Format = vk::Format::D32_SFLOAT;
const HDR_FMT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUbo {
    view_proj: Mat4,
    inv_view_proj: Mat4,
    prev_view_proj: Mat4,
    view: Mat4,
    cam_pos: Vec4,
    cam_fwd: Vec4,
    screen: Vec4,
    params: Vec4,
    vol: Vec4,
    counts: [u32; 4],
    cascade_splits: Vec4,
    fog_color: Vec4,
    shadow_params: Vec4,
    sky_ambient: Vec4,
    fog_height: Vec4,
    sky_tex0: [u32; 4],
    sky_tex1: [u32; 4],
    sp0: Vec4,
    sp1: Vec4,
    sp2: Vec4,
    sp3: Vec4,
    sp4: Vec4,
    extra: [u32; 4],
    sky_fog: Vec4,
    sky_fog_color: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLight {
    pos: [f32; 3],
    kind: u32,
    color: [f32; 3],
    range: f32,
    dir: [f32; 3],
    exponent: f32,
    atten: [f32; 3],
    shadow: i32,
    cone: [f32; 4],
    extra: [f32; 4],
}

#[derive(Clone, Copy)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
}

impl Camera {
    pub fn forward(&self) -> Vec3 {
        let (y, p) = (self.yaw.to_radians(), self.pitch.to_radians());
        Vec3::new(p.cos() * y.cos(), p.cos() * y.sin(), p.sin())
    }
    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Z).normalize_or(Vec3::X)
    }
    pub fn view(&self) -> Mat4 {
        Mat4::look_to_rh(self.pos, self.forward(), Vec3::Z)
    }
    pub fn proj(&self, aspect: f32) -> Mat4 {
        let mut p = Mat4::perspective_infinite_reverse_rh(self.fov_y.to_radians(), aspect, NEAR);
        p.y_axis.y *= -1.0;
        p
    }
}

#[derive(Clone, Copy)]
pub struct Params {
    pub mode: u32,
    pub exposure: f32,
    pub indirect_scale: f32,
    pub fog: bool,
    pub fog_density: f32,
    pub fog_g: f32,
    pub fog_ambient: f32,
    pub shadows: bool,
    pub light_size: f32,
    pub sun_angle: f32,
    pub ambient: f32,
    pub sky: f32,
    pub raw: bool,
    pub aces: bool,
    pub ris: bool,
    pub gi: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            mode: 8,
            exposure: 1.0,
            indirect_scale: 1.0,
            fog: false,
            fog_density: 0.0006,
            fog_g: 0.55,
            fog_ambient: 0.15,
            shadows: true,
            light_size: 6.0,
            sun_angle: 0.01,
            ambient: 0.02,
            sky: 1.0,
            raw: false,
            aces: false,
            ris: true,
            gi: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Want {
    None,
    Layer,
    Cube,
    Sun,
}

const EXTRA_LAYERS: u32 = 8;
const EXTRA_CUBES: u32 = 16;

fn want(l: &crate::world::Light) -> Want {
    if !l.shadows {
        return Want::None;
    }
    match l.kind {
        LightKind::Sun => Want::Sun,
        LightKind::Spot if l.stopdot2 > 0.05 => Want::Layer,
        _ => Want::Cube,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Slot {
    None,
    Layer(u32),
    Cube(u32),
    Sun(u32),
}

struct Targets {
    w: u32,
    h: u32,
    albedo: Image,
    normal: Image,
    lmuv: Image,
    depth: Image,
    hdr: Image,
    hdr_copy: Image,
    scatter: Image,
    refl: Image,
    refl_depth: Image,
}

const LIVE_TARGET: u32 = 32;
const BAKE_BOUNCES: u32 = 8;
const DELTA_GOAL: u32 = 32;
const DELTA_SLOTS: usize = 24;

fn gpu_light_plain(l: &crate::world::Light) -> GpuLight {
    GpuLight {
        pos: l.pos.into(),
        kind: match l.kind {
            LightKind::Point => 0,
            LightKind::Spot => 1,
            LightKind::Sun => 2,
            LightKind::Surface => 3,
        },
        color: l.color.into(),
        range: l.range,
        dir: l.dir.into(),
        exponent: l.exponent,
        atten: l.atten.into(),
        shadow: -1,
        cone: [l.stopdot, l.stopdot2, 2.0, l.range.max(8.0)],
        extra: [0.0; 4],
    }
}

fn live_key(l: &crate::world::Light) -> [f32; 18] {
    let kind = match l.kind {
        LightKind::Point => 0.0,
        LightKind::Spot => 1.0,
        LightKind::Sun => 2.0,
        LightKind::Surface => 3.0,
    };
    [
        l.pos.x, l.pos.y, l.pos.z, l.dir.x, l.dir.y, l.dir.z, l.color.x, l.color.y, l.color.z, l.atten.x, l.atten.y, l.atten.z, l.stopdot, l.stopdot2,
        l.exponent, l.range, kind, 0.0,
    ]
}

pub struct Renderer {
    pub ctx: Ctx,
    set_layouts: [vk::DescriptorSetLayout; 2],
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    sets0: [vk::DescriptorSet; 2],
    set1: vk::DescriptorSet,
    p_shadow: vk::Pipeline,
    p_shadow_alpha: vk::Pipeline,
    p_gbuffer: vk::Pipeline,
    p_inject: vk::Pipeline,
    p_integrate: vk::Pipeline,
    p_lighting: vk::Pipeline,
    p_scatter: vk::Pipeline,
    p_live: vk::Pipeline,
    p_bounce: vk::Pipeline,
    tri_buf: Buffer,
    live2: Image,
    lstate: Image,
    lmask: Image,
    lrest: Image,
    ldelta: Image,
    lidx: Image,
    p_filter: vk::Pipeline,
    p_fcopy: vk::Pipeline,
    relight: bool,
    luxel_xy: Vec<u32>,
    shadow_pos: Vec<Vec3>,
    obj_shadow: Vec<Mat4>,
    prop_dirty: Vec<usize>,
    shadow_rot: usize,
    bake_base: u64,
    bake_lights: Vec<crate::world::Light>,
    p_relight: vk::Pipeline,
    budget_buf: Buffer,
    live_snap: Vec<[f32; 18]>,
    skyvis: Image,
    p_skybake: vk::Pipeline,
    obj_buf: Buffer,
    obj_bounds: Vec<(Vec3, f32)>,
    obj_mats: Vec<Mat4>,
    live_params: [f32; 3],
    live_global: bool,
    live_sph: Vec<[f32; 4]>,
    tier_frames: u32,
    direct_left: u32,
    live_seeded: bool,
    live_local: bool,
    need_bake: bool,
    live_delta: bool,
    live_orig: Vec<crate::world::Light>,
    live_chg: Vec<(usize, [f32; 18])>,
    delta_restart: bool,
    p_delta: vk::Pipeline,
    bounce_left: u32,
    live_budget: u32,
    bounce_budget: u32,
    accel: crate::rt::Accel,
    luxel_buf: Buffer,
    face_bufs: [Buffer; 2],
    luxel_count: u32,
    live: Image,
    p_tonemap: vk::Pipeline,
    vbuf: Buffer,
    ibuf: Buffer,
    index_count: u32,
    draws: Vec<(u32, u32, [u32; 8])>,
    water_draws: Vec<(u32, u32, u32, [f32; 4], [f32; 4], [f32; 4])>,
    p_water: vk::Pipeline,
    p_reflect: vk::Pipeline,
    water_h: f32,
    textures: Vec<Image>,
    lm_full: Image,
    lm_ind: Image,
    has_indirect: bool,
    shadow2d: Image,
    shadow2d_views: Vec<vk::ImageView>,
    cube: Image,
    cube_views: Vec<vk::ImageView>,
    vols: [Image; 2],
    integrated: Image,
    frame_buf: Buffer,
    light_buf: Buffer,
    mat_buf: Buffer,
    samplers: [vk::Sampler; 4],
    targets: Targets,
    pub out_format: vk::Format,
    pub cmd: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub lights: Vec<crate::world::Light>,
    pub dirty: Vec<bool>,
    slots: Vec<Slot>,
    sky_ambient: Vec3,
    scene_center: Vec3,
    scene_radius: f32,
    frame_index: u64,
    res: [Buffer; 2],
    den: [Buffer; 5],
    p_atrous: vk::Pipeline,
    p_composite: vk::Pipeline,
    prev_view_proj: Mat4,
    pub last_layer_mats: Vec<Mat4>,
    sky_base: u32,
    sky_mats: Vec<Mat4>,
    sky_dirty: bool,
    sky_faces: Option<[u32; 6]>,
    skypaint: Option<crate::world::SkyPaint>,
    start: std::time::Instant,
    sky_cam: Option<(Vec3, f32)>,
    sky_fog: Option<([f32; 3], [f32; 3])>,
    pub capture_ui: bool,
    qpool: vk::QueryPool,
    pub timings: [f32; 6],
    free_layers: Vec<u32>,
    free_cubes: Vec<u32>,
    slot_want: Vec<Want>,
}

fn spv(name: &str) -> &'static [u8] {
    match name {
        "gbuffer" => include_bytes!(concat!(env!("OUT_DIR"), "/gbuffer.spv")),
        "shadow" => include_bytes!(concat!(env!("OUT_DIR"), "/shadow.spv")),
        "volume" => include_bytes!(concat!(env!("OUT_DIR"), "/volume.spv")),
        "lighting" => include_bytes!(concat!(env!("OUT_DIR"), "/lighting.spv")),
        "denoise" => include_bytes!(concat!(env!("OUT_DIR"), "/denoise.spv")),
        "tonemap" => include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.spv")),
        "water" => include_bytes!(concat!(env!("OUT_DIR"), "/water.spv")),
        "live" => include_bytes!(concat!(env!("OUT_DIR"), "/live.spv")),
        "reflect" => include_bytes!(concat!(env!("OUT_DIR"), "/reflect.spv")),
        _ => unreachable!(),
    }
}

struct Gfx<'a> {
    vs: (vk::ShaderModule, &'a CStr),
    fs: Option<(vk::ShaderModule, &'a CStr)>,
    colors: &'a [vk::Format],
    depth: Option<vk::Format>,
    compare: vk::CompareOp,
    depth_write: bool,
    vertex: bool,
    bias: bool,
    clamp: bool,
}

fn gfx_pipeline(ctx: &Ctx, layout: vk::PipelineLayout, g: &Gfx) -> Result<vk::Pipeline> {
    unsafe {
        let mut stages = vec![vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(g.vs.0)
            .name(g.vs.1)];
        if let Some(fs) = g.fs {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fs.0)
                    .name(fs.1),
            );
        }
        let binds = [vk::VertexInputBindingDescription { binding: 0, stride: 52, input_rate: vk::VertexInputRate::VERTEX }];
        let attrs = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 12 },
            vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 24 },
            vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 32 },
            vk::VertexInputAttributeDescription { location: 4, binding: 0, format: vk::Format::R32_SFLOAT, offset: 40 },
            vk::VertexInputAttributeDescription { location: 5, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 44 },
        ];
        let vi = if g.vertex {
            vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binds)
                .vertex_attribute_descriptions(&attrs)
        } else {
            vk::PipelineVertexInputStateCreateInfo::default()
        };
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0)
            .depth_clamp_enable(g.clamp)
            .depth_bias_enable(g.bias);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(g.depth.is_some())
            .depth_write_enable(g.depth_write)
            .depth_compare_op(g.compare);
        let blend: Vec<vk::PipelineColorBlendAttachmentState> = g
            .colors
            .iter()
            .map(|_| vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA))
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let mut dyns = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        if g.bias {
            dyns.push(vk::DynamicState::DEPTH_BIAS);
        }
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let mut rend = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(g.colors)
            .depth_attachment_format(g.depth.unwrap_or(vk::Format::UNDEFINED));
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rend);
        let p = ctx
            .device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
            .map_err(|e| e.1)?;
        Ok(p[0])
    }
}

fn compute_pipeline(ctx: &Ctx, layout: vk::PipelineLayout, m: vk::ShaderModule, entry: &CStr) -> Result<vk::Pipeline> {
    unsafe {
        let ci = vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(m)
                    .name(entry),
            )
            .layout(layout);
        let p = ctx
            .device
            .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
            .map_err(|e| e.1)?;
        Ok(p[0])
    }
}

fn make_res(ctx: &Ctx, w: u32, h: u32) -> Result<[Buffer; 2]> {
    let size = (w as u64 * h as u64 * 48).max(48);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let a = ctx.buffer(size, usage, MemoryLocation::GpuOnly, "lighthist0")?;
    let b = ctx.buffer(size, usage, MemoryLocation::GpuOnly, "lighthist1")?;
    ctx.one_time(|cmd| unsafe {
        ctx.device.cmd_fill_buffer(cmd, a.buf, 0, vk::WHOLE_SIZE, 0);
        ctx.device.cmd_fill_buffer(cmd, b.buf, 0, vk::WHOLE_SIZE, 0);
    })?;
    Ok([a, b])
}

fn make_den(ctx: &Ctx, w: u32, h: u32) -> Result<[Buffer; 5]> {
    let size = (w as u64 * h as u64 * 32).max(32);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let c = ctx.buffer(size, usage, MemoryLocation::GpuOnly, "comp")?;
    let a = ctx.buffer(size, usage, MemoryLocation::GpuOnly, "filt0")?;
    let b = ctx.buffer(size, usage, MemoryLocation::GpuOnly, "filt1")?;
    let t = ctx.buffer((w.div_ceil(16) as u64 * h.div_ceil(16) as u64 * 4).max(16), usage, MemoryLocation::GpuOnly, "tile_ris")?;
    let ntiles = w.div_ceil(16) as u64 * h.div_ceil(16) as u64;
    let l = ctx.buffer(16 + ntiles * 4, usage | vk::BufferUsageFlags::INDIRECT_BUFFER, MemoryLocation::GpuOnly, "tile_list")?;
    ctx.one_time(|cmd| unsafe {
        ctx.device.cmd_fill_buffer(cmd, c.buf, 0, vk::WHOLE_SIZE, 0);
        ctx.device.cmd_fill_buffer(cmd, t.buf, 0, vk::WHOLE_SIZE, 0);
        ctx.device.cmd_fill_buffer(cmd, l.buf, 0, 4, 0);
        ctx.device.cmd_fill_buffer(cmd, l.buf, 4, 8, 1);
    })?;
    Ok([c, a, b, t, l])
}

fn make_targets(ctx: &Ctx, w: u32, h: u32) -> Result<Targets> {
    use vk::ImageUsageFlags as U;
    let t = Targets {
        w,
        h,
        albedo: ctx.image(&ImageDesc::d2(COLOR_FMT_ALBEDO, w, h, U::COLOR_ATTACHMENT | U::SAMPLED), "albedo")?,
        normal: ctx.image(&ImageDesc::d2(COLOR_FMT_NORMAL, w, h, U::COLOR_ATTACHMENT | U::SAMPLED), "normal")?,
        lmuv: ctx.image(&ImageDesc::d2(COLOR_FMT_LMUV, w, h, U::COLOR_ATTACHMENT | U::SAMPLED), "lmuv")?,
        depth: ctx.image(&ImageDesc::d2(DEPTH_FMT, w, h, U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED), "depth")?,
        hdr: ctx.image(&ImageDesc::d2(HDR_FMT, w, h, U::STORAGE | U::SAMPLED | U::COLOR_ATTACHMENT | U::TRANSFER_SRC), "hdr")?,
        hdr_copy: ctx.image(&ImageDesc::d2(HDR_FMT, w, h, U::SAMPLED | U::TRANSFER_DST), "hdr copy")?,
        scatter: ctx.image(&ImageDesc::d2(HDR_FMT, (w / 2).max(1), (h / 2).max(1), U::STORAGE | U::SAMPLED), "scatter")?,
        refl: ctx.image(&ImageDesc::d2(HDR_FMT, (w / 2).max(1), (h / 2).max(1), U::COLOR_ATTACHMENT | U::SAMPLED), "refl")?,
        refl_depth: ctx.image(&ImageDesc::d2(DEPTH_FMT, (w / 2).max(1), (h / 2).max(1), U::DEPTH_STENCIL_ATTACHMENT), "refl depth")?,
    };
    ctx.one_time(|cmd| {
        ctx.img_barrier(cmd, &t.hdr, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        ctx.img_barrier(cmd, &t.scatter, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        ctx.img_barrier(cmd, &t.hdr_copy, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        ctx.img_barrier(cmd, &t.refl, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        for i in [&t.albedo, &t.normal, &t.lmuv, &t.depth] {
            ctx.img_barrier(cmd, i, vk::ImageLayout::UNDEFINED, vk::ImageLayout::READ_ONLY_OPTIMAL);
        }
    })?;
    Ok(t)
}

impl Renderer {
    pub fn new(ctx: Ctx, world: &World, w: u32, h: u32, out_format: vk::Format) -> Result<Renderer> {
        use vk::ImageUsageFlags as U;
        let t0 = std::time::Instant::now();
        let vbuf = ctx.upload_buffer(bytemuck::cast_slice(&world.vertices), vk::BufferUsageFlags::VERTEX_BUFFER, "vb")?;
        let ibuf = ctx.upload_buffer(bytemuck::cast_slice(&world.indices), vk::BufferUsageFlags::INDEX_BUFFER, "ib")?;

        let mut textures = Vec::new();
        for (ti, t) in world.textures.iter().enumerate() {
            let lin = world.linear.contains(&(ti as u32));
            let fmt = match (t.format, lin) {
                (TexFormat::Bc1 | TexFormat::Bc1a, false) => vk::Format::BC1_RGBA_SRGB_BLOCK,
                (TexFormat::Bc1 | TexFormat::Bc1a, true) => vk::Format::BC1_RGBA_UNORM_BLOCK,
                (TexFormat::Bc2, false) => vk::Format::BC2_SRGB_BLOCK,
                (TexFormat::Bc2, true) => vk::Format::BC2_UNORM_BLOCK,
                (TexFormat::Bc3, false) => vk::Format::BC3_SRGB_BLOCK,
                (TexFormat::Bc3, true) => vk::Format::BC3_UNORM_BLOCK,
                (TexFormat::Rgba8, false) => vk::Format::R8G8B8A8_SRGB,
                (TexFormat::Rgba8, true) => vk::Format::R8G8B8A8_UNORM,
            };
            let mut d = ImageDesc::d2(fmt, t.width, t.height, U::SAMPLED | U::TRANSFER_DST);
            d.mips = t.mips.len() as u32;
            textures.push(ctx.image(&d, "tex")?);
        }
        let items: Vec<(&Image, Vec<&[u8]>)> = textures
            .iter()
            .zip(world.textures.iter())
            .map(|(i, t)| (i, t.mips.iter().map(|m| m.as_slice()).collect()))
            .collect();
        ctx.upload_images(&items)?;

        let (lw, lh) = world.lm_size;
        let lm_full = ctx.image(&ImageDesc::d2(vk::Format::R32G32B32A32_SFLOAT, lw, lh, U::SAMPLED | U::TRANSFER_DST), "lm")?;
        let lm_ind = ctx.image(&ImageDesc::d2(vk::Format::R32G32B32A32_SFLOAT, lw, lh, U::SAMPLED | U::TRANSFER_DST), "lmi")?;
        let ind_data = world.lm_indirect.as_ref().unwrap_or(&world.lm_full);
        ctx.upload_images(&[
            (&lm_full, vec![bytemuck::cast_slice(&world.lm_full)]),
            (&lm_ind, vec![bytemuck::cast_slice(ind_data)]),
        ])?;

        let mut slots = vec![Slot::None; world.lights.len()];
        let mut order: Vec<usize> = (0..world.lights.len()).collect();
        order.sort_by(|&a, &b| {
            world.lights[b].color.max_element().partial_cmp(&world.lights[a].color.max_element()).unwrap()
        });
        let mut n_layers = CASCADES as u32;
        let mut n_cubes = 0u32;
        let mut have_sun = false;
        for &i in &order {
            let l = &world.lights[i];
            if l.kind == LightKind::Sun && !have_sun {
                have_sun = true;
                slots[i] = Slot::Sun(0);
            }
        }
        for &i in &order {
            let l = &world.lights[i];
            match l.kind {
                LightKind::Spot if l.stopdot2 > 0.05 => {
                    if (n_layers as usize) < MAX_SPOTS + CASCADES {
                        slots[i] = Slot::Layer(n_layers);
                        n_layers += 1;
                    }
                }
                LightKind::Spot | LightKind::Point | LightKind::Surface => {
                    if (n_cubes as usize) < MAX_CUBES {
                        slots[i] = Slot::Cube(n_cubes);
                        n_cubes += 1;
                    }
                }
                _ => {}
            }
        }
        let free_layers: Vec<u32> = (n_layers..n_layers + EXTRA_LAYERS).rev().collect();
        n_layers += EXTRA_LAYERS;
        let free_cubes: Vec<u32> = (n_cubes..n_cubes + EXTRA_CUBES).rev().collect();
        n_cubes += EXTRA_CUBES;
        let slot_want: Vec<Want> = world.lights.iter().map(want).collect();
        let sky_n = if world.sky_ambient.max_element() > 0.0 { SKY_DIRS } else { 0 };
        let sky_base = n_layers;
        n_layers += sky_n;
        let center = (world.mins + world.maxs) * 0.5;
        let radius = (world.maxs - world.mins).length() * 0.5 + 16.0;
        let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
        let sky_mats: Vec<Mat4> = (0..sky_n)
            .map(|i| {
                let z = 0.08 + 0.92 * (i as f32 + 0.5) / sky_n as f32;
                let r = (1.0 - z * z).sqrt();
                let ph = i as f32 * golden;
                let d = Vec3::new(r * ph.cos(), r * ph.sin(), z);
                let up = if d.z.abs() > 0.99 { Vec3::X } else { Vec3::Z };
                let view = Mat4::look_to_rh(center + d * radius, -d, up);
                Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.0, radius * 2.0) * view
            })
            .collect();
        eprintln!("shadows: {} 2d layers ({} sky), {} cubes", n_layers, sky_n, n_cubes);

        let mut sd = ImageDesc::d2(DEPTH_FMT, SHADOW_RES, SHADOW_RES, U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED);
        sd.layers = n_layers.max(1);
        sd.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        let shadow2d = ctx.image(&sd, "shadow2d")?;
        let shadow2d_views = (0..sd.layers)
            .map(|i| ctx.view(&shadow2d, vk::ImageViewType::TYPE_2D, i, 1))
            .collect::<Result<Vec<_>>>()?;
        let cube_res = if n_cubes <= 24 { 1024 } else { 512 };
        let mut cd = ImageDesc::d2(DEPTH_FMT, cube_res, cube_res, U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED);
        cd.layers = 6 * n_cubes.max(1);
        cd.cube = true;
        cd.view_type = vk::ImageViewType::CUBE_ARRAY;
        let cube = ctx.image(&cd, "cube")?;
        let cube_views = (0..cd.layers)
            .map(|i| ctx.view(&cube, vk::ImageViewType::TYPE_2D, i, 1))
            .collect::<Result<Vec<_>>>()?;

        let vol_desc = |name| {
            let mut d = ImageDesc::d2(HDR_FMT, VOL_DIMS[0], VOL_DIMS[1], U::STORAGE | U::SAMPLED | U::TRANSFER_DST);
            d.extent.depth = VOL_DIMS[2];
            d.view_type = vk::ImageViewType::TYPE_3D;
            ctx.image(&d, name)
        };
        let vols = [vol_desc("vol0")?, vol_desc("vol1")?];
        let integrated = vol_desc("volint")?;

        ctx.one_time(|cmd| unsafe {
            ctx.img_barrier(cmd, &shadow2d, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
            ctx.img_barrier(cmd, &cube, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
            let one = vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 };
            let dr = [vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
            }];
            ctx.img_barrier(cmd, &shadow2d, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            ctx.img_barrier(cmd, &cube, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            ctx.device.cmd_clear_depth_stencil_image(cmd, shadow2d.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &one, &dr);
            ctx.device.cmd_clear_depth_stencil_image(cmd, cube.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &one, &dr);
            ctx.img_barrier(cmd, &shadow2d, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL);
            ctx.img_barrier(cmd, &cube, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL);
            let cr = [vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            }];
            for v in [&vols[0], &vols[1], &integrated] {
                ctx.img_barrier(cmd, v, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                ctx.device.cmd_clear_color_image(
                    cmd,
                    v.image,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                    &cr,
                );
            }
        })?;

        let obj_buf = ctx.buffer(
            ((world.objects.len() + 1) * 64) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryLocation::CpuToGpu,
            "objects",
        )?;
        obj_buf.write(0, &vec![Mat4::IDENTITY; world.objects.len() + 1]);
        let obj_bounds: Vec<(Vec3, f32)> = world
            .objects
            .iter()
            .map(|o| {
                let pts: Vec<Vec3> = o.hulls.iter().flatten().map(|p| o.origin + o.rot * *p).collect();
                let c = if pts.is_empty() { o.origin } else { pts.iter().fold(Vec3::ZERO, |a, b| a + *b) / pts.len() as f32 };
                let r = pts.iter().map(|p| (*p - c).length()).fold(16.0f32, f32::max);
                (c, r)
            })
            .collect();
        let frame_buf = ctx.buffer(
            std::mem::size_of::<FrameUbo>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryLocation::CpuToGpu,
            "frame",
        )?;
        let light_buf = ctx.buffer(
            (std::mem::size_of::<GpuLight>() * (world.lights.len() + 1024)) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryLocation::CpuToGpu,
            "lights",
        )?;
        let mat_buf = ctx.buffer(
            64 * (n_layers.max(1) as u64),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryLocation::CpuToGpu,
            "mats",
        )?;

        let samplers = unsafe {
            let d = &ctx.device;
            let cmp = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .compare_enable(true)
                    .compare_op(vk::CompareOp::LESS_OR_EQUAL),
                None,
            )?;
            let wrap = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .anisotropy_enable(true)
                    .max_anisotropy(16.0)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )?;
            let point = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            let clamp = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            [cmp, wrap, point, clamp]
        };

        use vk::DescriptorType as T;
        let types0 = [
            T::UNIFORM_BUFFER,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLER,
            T::SAMPLER,
            T::SAMPLER,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLER,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::SAMPLED_IMAGE,
            T::ACCELERATION_STRUCTURE_KHR,
            T::STORAGE_BUFFER,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_BUFFER,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_BUFFER,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_BUFFER,
            T::STORAGE_IMAGE,
            T::SAMPLED_IMAGE,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::STORAGE_IMAGE,
            T::STORAGE_IMAGE,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
        ];
        let all = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
        let (set_layouts, layout, pool, sets0, set1) = unsafe {
            let b0: Vec<_> = types0
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(*t)
                        .descriptor_count(1)
                        .stage_flags(all)
                })
                .collect();
            let l0 = ctx
                .device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b0), None)?;
            let ntex = textures.len() as u32;
            let b1 = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(T::SAMPLED_IMAGE)
                .descriptor_count(ntex)
                .stage_flags(all)];
            let bf = [vk::DescriptorBindingFlags::PARTIALLY_BOUND];
            let mut fl = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bf);
            let l1 = ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b1).push_next(&mut fl),
                None,
            )?;
            let set_layouts = [l0, l1];
            let pcr = [vk::PushConstantRange { stage_flags: all, offset: 0, size: 128 }];
            let layout = ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&pcr),
                None,
            )?;
            let sizes = [
                vk::DescriptorPoolSize { ty: T::UNIFORM_BUFFER, descriptor_count: 4 },
                vk::DescriptorPoolSize { ty: T::STORAGE_BUFFER, descriptor_count: 32 },
                vk::DescriptorPoolSize { ty: T::SAMPLED_IMAGE, descriptor_count: 64 + ntex },
                vk::DescriptorPoolSize { ty: T::SAMPLER, descriptor_count: 16 },
                vk::DescriptorPoolSize { ty: T::STORAGE_IMAGE, descriptor_count: 48 },
                vk::DescriptorPoolSize { ty: T::ACCELERATION_STRUCTURE_KHR, descriptor_count: 4 },
            ];
            let pool = ctx
                .device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(4).pool_sizes(&sizes), None)?;
            let s0 = ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[l0, l0]),
            )?;
            let s1 = ctx
                .device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[l1]))?;
            let infos: Vec<_> = textures
                .iter()
                .map(|t| vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: t.view,
                    image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL,
                })
                .collect();
            ctx.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(s1[0])
                    .dst_binding(0)
                    .descriptor_type(T::SAMPLED_IMAGE)
                    .image_info(&infos)],
                &[],
            );
            (set_layouts, layout, pool, [s0[0], s0[1]], s1[0])
        };

        let m_g = ctx.shader(spv("gbuffer"))?;
        let m_s = ctx.shader(spv("shadow"))?;
        let m_v = ctx.shader(spv("volume"))?;
        let m_l = ctx.shader(spv("lighting"))?;
        let m_t = ctx.shader(spv("tonemap"))?;
        let p_shadow = gfx_pipeline(
            &ctx,
            layout,
            &Gfx {
                vs: (m_s, c"vs"),
                fs: None,
                colors: &[],
                depth: Some(DEPTH_FMT),
                compare: vk::CompareOp::LESS_OR_EQUAL,
                depth_write: true,
                vertex: true,
                bias: true,
                clamp: true,
            },
        )?;
        let p_shadow_alpha = gfx_pipeline(
            &ctx,
            layout,
            &Gfx {
                vs: (m_s, c"vs_alpha"),
                fs: Some((m_s, c"fs_alpha")),
                colors: &[],
                depth: Some(DEPTH_FMT),
                compare: vk::CompareOp::LESS_OR_EQUAL,
                depth_write: true,
                vertex: true,
                bias: true,
                clamp: true,
            },
        )?;
        let p_gbuffer = gfx_pipeline(
            &ctx,
            layout,
            &Gfx {
                vs: (m_g, c"vs"),
                fs: Some((m_g, c"fs")),
                colors: &[COLOR_FMT_ALBEDO, COLOR_FMT_NORMAL, COLOR_FMT_LMUV],
                depth: Some(DEPTH_FMT),
                compare: vk::CompareOp::GREATER,
                depth_write: true,
                vertex: true,
                bias: false,
                clamp: false,
            },
        )?;
        let p_tonemap = gfx_pipeline(
            &ctx,
            layout,
            &Gfx {
                vs: (m_t, c"vs"),
                fs: Some((m_t, c"fs")),
                colors: &[out_format],
                depth: None,
                compare: vk::CompareOp::ALWAYS,
                depth_write: false,
                vertex: false,
                bias: false,
                clamp: false,
            },
        )?;
        let p_inject = compute_pipeline(&ctx, layout, m_v, c"inject")?;
        let p_integrate = compute_pipeline(&ctx, layout, m_v, c"integrate")?;
        let p_lighting = compute_pipeline(&ctx, layout, m_l, c"main")?;
        let p_scatter = compute_pipeline(&ctx, layout, m_l, c"scatter")?;
        let m_den = ctx.shader(spv("denoise"))?;
        let p_atrous = compute_pipeline(&ctx, layout, m_den, c"atrous")?;
        let p_composite = compute_pipeline(&ctx, layout, m_den, c"composite")?;
        unsafe { ctx.device.destroy_shader_module(m_den, None) };
        let m_live = ctx.shader(spv("live"))?;
        let p_live = compute_pipeline(&ctx, layout, m_live, c"direct")?;
        let p_bounce = compute_pipeline(&ctx, layout, m_live, c"bounce")?;
        let p_skybake = compute_pipeline(&ctx, layout, m_live, c"skybake")?;
        let p_delta = compute_pipeline(&ctx, layout, m_live, c"delta")?;
        let p_relight = compute_pipeline(&ctx, layout, m_live, c"relight")?;
        let p_filter = compute_pipeline(&ctx, layout, m_live, c"atlas_filter")?;
        let p_fcopy = compute_pipeline(&ctx, layout, m_live, c"atlas_copy")?;
        unsafe { ctx.device.destroy_shader_module(m_live, None) };
        let occ: Vec<u32> = world
            .draws
            .iter()
            .filter(|d| {
                (d.obj == 0 || !matches!(world.objects[d.obj as usize - 1].kind, crate::world::ObjKind::Prop)) && d.flags & (crate::world::MAT_SKYBOX | crate::world::MAT_TRANSLUCENT | crate::world::MAT_ALPHATEST | crate::world::MAT_WATER) == 0
            })
            .flat_map(|d| world.indices[d.first as usize..(d.first + d.count) as usize].iter().copied())
            .collect();
        let mut occ = occ;
        let mut rt_pos: Vec<[f32; 3]> = world.vertices.iter().map(|v| v.pos).collect();
        let render_tris = occ.len() / 3;
        for h in world.occluders.iter().filter(|_| std::env::var("SRCRENDER_NOHULLRT").is_err()) {
            let c = h.iter().fold(Vec3::ZERO, |a, b| a + *b) / h.len() as f32;
            let pts: Vec<rapier3d::math::Vector> = h
                .iter()
                .map(|p| {
                    let q = *p + (c - *p).normalize_or_zero() * 0.25;
                    rapier3d::math::Vector::new(q.x, q.y, q.z)
                })
                .collect();
            let (hv, hi) = rapier3d::parry::transformation::convex_hull(&pts);
            let base = rt_pos.len() as u32;
            rt_pos.extend(hv.iter().map(|v| [v.x, v.y, v.z]));
            for t in hi {
                occ.extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        }
        let (lw0, lh0) = world.lm_size;
        let tri_data: Vec<[f32; 12]> = occ[..render_tris * 3]
            .chunks(3)
            .map(|t| {
                let uv = |i: u32| {
                    let v = &world.vertices[i as usize];
                    if v.luv[0] >= 0.0 && (i as usize) < world.vert_refl.len() {
                        [v.luv[0], v.luv[1]]
                    } else {
                        [-1.0, -1.0]
                    }
                };
                if t[0] as usize >= world.vert_refl.len() {
                    let mut c = [0f32; 3];
                    for &i in t {
                        let v = &world.vertices[i as usize];
                        c[0] += v.lmuv[0] / 3.0;
                        c[1] += v.lmuv[1] / 3.0;
                        c[2] += v.alpha / 3.0;
                    }
                    return [-2.0, c[0].max(0.0), c[1].max(0.0), c[2].max(0.0), -1.0, -1.0, lw0 as f32, lh0 as f32, 0.35, 0.35, 0.35, 0.0];
                }
                let r = world.vert_refl.get(t[0] as usize).copied().unwrap_or([0.3; 3]);
                let (a, b, c) = (uv(t[0]), uv(t[1]), uv(t[2]));
                [a[0], a[1], b[0], b[1], c[0], c[1], lw0 as f32, lh0 as f32, r[0], r[1], r[2], 0.0]
            })
            .chain(std::iter::repeat([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, lw0 as f32, lh0 as f32, 0.3, 0.3, 0.3, 0.0]).take(occ.len() / 3 - render_tris))
            .collect();
        let tri_buf = if tri_data.is_empty() {
            ctx.buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly, "tris")?
        } else {
            ctx.upload_buffer(bytemuck::cast_slice(&tri_data), vk::BufferUsageFlags::STORAGE_BUFFER, "tris")?
        };
        let accel = crate::rt::Accel::new(&ctx, &rt_pos, &occ)?;
        let luxel_count = world.luxels.len() as u32;
        let face_bufs = if world.luxel_face.is_empty() {
            [ctx.buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly, "luxel face")?, ctx.buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly, "face info")?]
        } else {
            [
                ctx.upload_buffer(bytemuck::cast_slice(&world.luxel_face), vk::BufferUsageFlags::STORAGE_BUFFER, "luxel face")?,
                ctx.upload_buffer(bytemuck::cast_slice(&world.face_info), vk::BufferUsageFlags::STORAGE_BUFFER, "face info")?,
            ]
        };
        let luxel_buf = if world.luxels.is_empty() {
            ctx.buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly, "luxels")?
        } else {
            ctx.upload_buffer(bytemuck::cast_slice(&world.luxels), vk::BufferUsageFlags::STORAGE_BUFFER, "luxels")?
        };
        let live = ctx.image(
            &ImageDesc::d2(vk::Format::R32G32B32A32_SFLOAT, world.live_size.0, world.live_size.1, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
            "live lm",
        )?;
        let live2 = ctx.image(
            &ImageDesc::d2(vk::Format::R32G32B32A32_SFLOAT, world.live_size.0, world.live_size.1, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
            "live bounce",
        )?;
        let lusage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let lstate = ctx.image(&ImageDesc::d2(vk::Format::R32G32_UINT, world.live_size.0, world.live_size.1, lusage), "live state")?;
        let lmask = ctx.image(&ImageDesc::d2(vk::Format::R32G32B32A32_SFLOAT, world.live_size.0, world.live_size.1, lusage), "live mask")?;
        let lrest = ctx.image(&ImageDesc::d2(vk::Format::R32G32B32A32_SFLOAT, world.live_size.0, world.live_size.1, lusage), "live rest")?;
        let ldelta = ctx.image(&ImageDesc::d2(vk::Format::R32G32B32A32_SFLOAT, world.live_size.0, world.live_size.1, lusage), "live delta")?;
        let lidx = ctx.image(&ImageDesc::d2(vk::Format::R32_UINT, world.live_size.0, world.live_size.1, lusage), "live index")?;
        {
            let (lw, lh) = (world.live_size.0 as usize, world.live_size.1 as usize);
            let mut map = vec![u32::MAX; lw * lh];
            for (i, l) in world.luxels.iter().enumerate() {
                let x = (l.xy & 0xffff) as usize;
                let y = (l.xy >> 16) as usize;
                if x < lw && y < lh {
                    map[y * lw + x] = i as u32;
                }
            }
            ctx.upload_images(&[(&lidx, vec![bytemuck::cast_slice(&map)])])?;
            ctx.one_time(|cmd| ctx.img_barrier(cmd, &lidx, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL))?;
        }
        let skyvis = ctx.image(&ImageDesc::d2(vk::Format::R32_SFLOAT, world.live_size.0, world.live_size.1, lusage), "sky vis")?;
        let budget_buf = ctx.buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuOnly, "live budget")?;
        let seeded = luxel_count > 0 && std::env::var("SRCRENDER_LIVE_COLD").is_err();
        if seeded {
            ctx.upload_images(&[(&live, vec![bytemuck::cast_slice(&world.live_seed)])])?;
        }
        let rest_init = if seeded { LIVE_TARGET as f32 } else { 0.0 };
        let bounce_init = if seeded { -1.0 } else { 0.0 };
        ctx.one_time(|cmd| unsafe {
            let whole = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }];
            ctx.img_barrier(cmd, &lstate, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            ctx.device.cmd_clear_color_image(cmd, lstate.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [u32::MAX; 4] }, &whole);
            ctx.img_barrier(cmd, &skyvis, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            ctx.device.cmd_clear_color_image(cmd, skyvis.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [1.0; 4] }, &whole);
            ctx.img_barrier(cmd, &lmask, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            ctx.device.cmd_clear_color_image(cmd, lmask.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, if seeded { DELTA_GOAL as f32 } else { 0.0 }] }, &whole);
            ctx.img_barrier(cmd, &ldelta, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            ctx.device.cmd_clear_color_image(cmd, ldelta.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, LIVE_TARGET as f32] }, &whole);
            ctx.img_barrier(cmd, &lrest, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            ctx.device.cmd_clear_color_image(cmd, lrest.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, rest_init] }, &whole);
            ctx.img_barrier(cmd, &live2, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            ctx.device.cmd_clear_color_image(cmd, live2.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, bounce_init] }, &whole);
            if seeded {
                ctx.img_barrier(cmd, &live, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
            } else {
                ctx.img_barrier(cmd, &live, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                ctx.device.cmd_clear_color_image(cmd, live.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0; 4] }, &whole);
            }
        })?;
        eprintln!("live vrad: {} luxels{}", luxel_count, if seeded { ", seeded from bake" } else { "" });
        let m_w = ctx.shader(spv("water"))?;
        let p_water = gfx_pipeline(
            &ctx,
            layout,
            &Gfx {
                vs: (m_w, c"vs"),
                fs: Some((m_w, c"fs")),
                colors: &[HDR_FMT],
                depth: Some(DEPTH_FMT),
                compare: vk::CompareOp::GREATER,
                depth_write: false,
                vertex: true,
                bias: false,
                clamp: false,
            },
        )?;
        unsafe { ctx.device.destroy_shader_module(m_w, None) };
        let m_r = ctx.shader(spv("reflect"))?;
        let p_reflect = gfx_pipeline(
            &ctx,
            layout,
            &Gfx {
                vs: (m_r, c"vs"),
                fs: Some((m_r, c"fs")),
                colors: &[HDR_FMT],
                depth: Some(DEPTH_FMT),
                compare: vk::CompareOp::GREATER,
                depth_write: true,
                vertex: true,
                bias: false,
                clamp: false,
            },
        )?;
        unsafe { ctx.device.destroy_shader_module(m_r, None) };
        let water_draws: Vec<(u32, u32, u32, [f32; 4], [f32; 4], [f32; 4])> = world
            .draws
            .iter()
            .filter(|d| d.flags & crate::world::MAT_WATER != 0)
            .map(|d| (d.first, d.count, d.tex, d.fog, d.water, d.scroll))
            .collect();
        let water_h = water_draws
            .iter()
            .map(|d| world.vertices[world.indices[d.0 as usize] as usize].pos[2])
            .next()
            .unwrap_or(0.0);
        if !water_draws.is_empty() {
            let mut zs: Vec<i32> = water_draws
                .iter()
                .flat_map(|d| world.indices[d.0 as usize..(d.0 + d.1) as usize].iter())
                .map(|&i| world.vertices[i as usize].pos[2].round() as i32)
                .collect();
            zs.sort();
            zs.dedup();
            eprintln!("water heights {:?}", zs);
            eprintln!("water: {} draws, plane z {}", water_draws.len(), water_h);
        }
        unsafe {
            for m in [m_g, m_s, m_v, m_l, m_t] {
                ctx.device.destroy_shader_module(m, None);
            }
        }

        let (cmd, fence) = unsafe {
            let cmd = ctx.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(ctx.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            let fence = ctx
                .device
                .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)?;
            (cmd, fence)
        };

        let ctx_qpool = unsafe { ctx.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(8), None)? };
        let targets = make_targets(&ctx, w, h)?;
        let draws = world
            .draws
            .iter()
            .filter(|d| d.flags & crate::world::MAT_WATER == 0)
            .map(|d| (d.first, d.count, [d.tex, d.tex2, d.flags, d.obj, d.surf[0], d.surf[1], d.surf[2], d.surf[3]]))
            .collect();
        let res = make_res(&ctx, w, h)?;
        let den = make_den(&ctx, w, h)?;
        let mut r = Renderer {
            ctx,
            set_layouts,
            layout,
            pool,
            sets0,
            set1,
            p_shadow,
            p_shadow_alpha,
            p_gbuffer,
            p_inject,
            p_integrate,
            p_lighting,
            p_scatter,
            p_live,
            p_bounce,
            tri_buf,
            live2,
            lstate,
            lmask,
            lrest,
            ldelta,
            lidx,
            p_filter,
            p_fcopy,
            budget_buf,
            live_snap: if seeded { world.lights.iter().map(live_key).collect() } else { Vec::new() },
            skyvis,
            p_skybake,
            obj_buf,
            obj_mats: vec![Mat4::IDENTITY; obj_bounds.len() + 1],
            obj_bounds,
            live_params: [-1.0; 3],
            live_global: !seeded,
            live_sph: Vec::new(),
            tier_frames: 0,
            direct_left: 0,
            live_seeded: seeded,
            live_local: false,
            need_bake: std::env::var("SRCRENDER_NO_BAKE").is_err(),
            relight: false,
            p_relight,
            luxel_xy: world.luxels.iter().map(|l| l.xy).collect(),
            shadow_pos: Vec::new(),
            obj_shadow: Vec::new(),
            prop_dirty: Vec::new(),
            shadow_rot: 0,
            bake_lights: world.lights.clone(),
            bake_base: {
                let mut h = crate::bakecache::Hasher::new();
                h.bytes(bytemuck::cast_slice(&world.luxels));
                for v in &world.vertices {
                    h.bytes(bytemuck::cast_slice(&v.pos));
                }
                h.bytes(spv("live"));
                h.bytes(&[LIVE_TARGET as u8, BAKE_BOUNCES as u8]);
                h.finish()
            },
            live_delta: seeded,
            live_orig: if seeded { world.lights.clone() } else { Vec::new() },
            live_chg: Vec::new(),
            delta_restart: false,
            p_delta,
            bounce_left: 0,
            live_budget: std::env::var("SRCRENDER_LIVE_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000u32).max(1),
            bounce_budget: std::env::var("SRCRENDER_BOUNCE_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(500_000u32).max(1),
            accel,
            luxel_buf,
            face_bufs,
            luxel_count,
            live,
            p_water,
            p_reflect,
            water_h,
            water_draws,
            p_tonemap,
            vbuf,
            ibuf,
            index_count: world.indices.len() as u32,
            draws,
            textures,
            lm_full,
            lm_ind,
            has_indirect: world.lm_indirect.is_some(),
            shadow2d,
            shadow2d_views,
            cube,
            cube_views,
            vols,
            integrated,
            frame_buf,
            light_buf,
            mat_buf,
            samplers,
            targets,
            out_format,
            cmd,
            fence,
            lights: world.lights.clone(),
            dirty: vec![true; world.lights.len()],
            slots,
            sky_ambient: world.sky_ambient,
            scene_center: (world.mins + world.maxs) * 0.5,
            scene_radius: (world.maxs - world.mins).length() * 0.5,
            frame_index: 0,
            res,
            den,
            p_atrous,
            p_composite,
            prev_view_proj: Mat4::IDENTITY,
            last_layer_mats: vec![],
            sky_base,
            sky_mats,
            sky_dirty: true,
            sky_faces: world.sky_faces,
            skypaint: world.skypaint,
            start: std::time::Instant::now(),
            sky_cam: world.sky_cam,
            sky_fog: world.sky_fog,
            capture_ui: false,
            qpool: unsafe { ctx_qpool },
            timings: [0.0; 6],
            free_layers,
            free_cubes,
            slot_want,
        };
        r.write_sets();
        r.bake_sky()?;
        eprintln!("renderer ready in {:.2}s", t0.elapsed().as_secs_f32());
        Ok(r)
    }

    fn bake_live(&self, parity: usize) -> Result<()> {
        let t = std::time::Instant::now();
        let groups = self.luxel_count.div_ceil(64);
        let gx = groups.min(65535);
        let gy = groups.div_ceil(gx);
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
        let sets = [self.sets0[parity], self.set1];
        let passes = LIVE_TARGET + BAKE_BOUNCES;
        let run = |pipe: vk::Pipeline, pc: &[u32; 32]| {
            self.ctx.one_time(|cmd| unsafe {
                let d = &self.ctx.device;
                self.ctx.memory_barrier(cmd);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &sets, &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(pc));
                d.cmd_dispatch(cmd, gx, gy, 1);
            })
        };
        let filter = |which: u32| -> Result<()> {
            for step in [1u32, 2] {
                let mut pc = [0u32; 32];
                pc[0] = self.luxel_count;
                pc[1] = gx * 64;
                pc[3] = which;
                pc[5] = step;
                pc[6] = LIVE_TARGET;
                run(self.p_filter, &pc)?;
                run(self.p_fcopy, &pc)?;
            }
            Ok(())
        };
        for k in 0..passes {
            if k == LIVE_TARGET {
                filter(0)?;
            }
            let bounce = k >= LIVE_TARGET;
            let mut pc = [0u32; 32];
            pc[0] = self.luxel_count;
            pc[1] = gx * 64;
            pc[2] = 7919 + k;
            pc[3] = if k == 0 || k == LIVE_TARGET { 0x100 } else { 0 };
            pc[4] = u32::MAX;
            pc[5] = LIVE_TARGET;
            pc[6] = LIVE_TARGET;
            pc[7] = 1;
            let pipe = if bounce { self.p_bounce } else { self.p_live };
            let budget = self.budget_buf.buf;
            self.ctx.one_time(|cmd| unsafe {
                let d = &self.ctx.device;
                d.cmd_fill_buffer(cmd, budget, 0, 16, 0);
                self.ctx.memory_barrier(cmd);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &sets, &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(&pc));
                d.cmd_dispatch(cmd, gx, gy, 1);
            })?;
        }
        filter(1)?;
        eprintln!("light baked in {:.2}s ({} direct + {} bounce passes)", t.elapsed().as_secs_f32(), LIVE_TARGET, BAKE_BOUNCES);
        Ok(())
    }

    fn read_image(&self, img: &Image, texel: u64) -> Result<Vec<u8>> {
        let (w, h) = (img.extent.width, img.extent.height);
        let size = w as u64 * h as u64 * texel;
        let buf = self.ctx.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "bake readback")?;
        self.ctx.one_time(|cmd| unsafe {
            self.ctx.memory_barrier(cmd);
            self.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                img.image,
                vk::ImageLayout::GENERAL,
                buf.buf,
                &[vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                }],
            );
        })?;
        let out = unsafe { std::slice::from_raw_parts(buf.ptr(), size as usize) }.to_vec();
        self.ctx.destroy_buffer(buf);
        Ok(out)
    }

    fn write_image(&self, img: &Image, data: &[u8]) -> Result<()> {
        self.ctx.upload_images(&[(img, vec![data])])?;
        self.ctx.one_time(|cmd| {
            self.ctx.img_barrier(cmd, img, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
        })
    }

    fn save_bake(&self, key: u64) -> Result<()> {
        let t = std::time::Instant::now();
        let w = self.live.extent.width as usize;
        let f4 = |img: &Image| -> Result<Vec<f32>> { Ok(bytemuck::pod_collect_to_vec::<u8, f32>(&self.read_image(img, 16)?)) };
        let live = f4(&self.live)?;
        let bounce = f4(&self.live2)?;
        let rest = f4(&self.lrest)?;
        let mask = f4(&self.lmask)?;
        let state: Vec<u32> = bytemuck::pod_collect_to_vec::<u8, u32>(&self.read_image(&self.lstate, 8)?);
        let lux: Vec<crate::bakecache::Luxel> = self
            .luxel_xy
            .iter()
            .map(|&xy| {
                let i = (xy >> 16) as usize * w + (xy & 0xffff) as usize;
                crate::bakecache::Luxel {
                    live: [live[i * 4], live[i * 4 + 1], live[i * 4 + 2]],
                    bounce: [bounce[i * 4], bounce[i * 4 + 1], bounce[i * 4 + 2]],
                    rest: [rest[i * 4], rest[i * 4 + 1], rest[i * 4 + 2]],
                    mask: [mask[i * 4], mask[i * 4 + 1], mask[i * 4 + 2], mask[i * 4 + 3]],
                    state: [state[i * 2], state[i * 2 + 1]],
                }
            })
            .collect();
        let (p, bytes) = crate::bakecache::save("bake", key, &lux)?;
        eprintln!("bake cached to {} ({} MB, {:.2}s)", p.display(), bytes >> 20, t.elapsed().as_secs_f32());
        Ok(())
    }

    fn load_bake(&self, key: u64) -> Result<()> {
        let t = std::time::Instant::now();
        let lux = crate::bakecache::load("bake", key, self.luxel_xy.len())?;
        let (w, h) = (self.live.extent.width as usize, self.live.extent.height as usize);
        let mut live = vec![0f32; w * h * 4];
        let mut bounce = vec![0f32; w * h * 4];
        let mut rest = vec![0f32; w * h * 4];
        let mut mask = vec![0f32; w * h * 4];
        let mut state = vec![u32::MAX; w * h * 2];
        for (l, &xy) in lux.iter().zip(&self.luxel_xy) {
            let i = (xy >> 16) as usize * w + (xy & 0xffff) as usize;
            live[i * 4..i * 4 + 4].copy_from_slice(&[l.live[0], l.live[1], l.live[2], 1.0]);
            bounce[i * 4..i * 4 + 4].copy_from_slice(&[l.bounce[0], l.bounce[1], l.bounce[2], BAKE_BOUNCES as f32]);
            rest[i * 4..i * 4 + 4].copy_from_slice(&[l.rest[0], l.rest[1], l.rest[2], LIVE_TARGET as f32]);
            mask[i * 4..i * 4 + 4].copy_from_slice(&l.mask);
            state[i * 2..i * 2 + 2].copy_from_slice(&l.state);
        }
        self.write_image(&self.live, bytemuck::cast_slice(&live))?;
        self.write_image(&self.live2, bytemuck::cast_slice(&bounce))?;
        self.write_image(&self.lrest, bytemuck::cast_slice(&rest))?;
        self.write_image(&self.lmask, bytemuck::cast_slice(&mask))?;
        self.write_image(&self.lstate, bytemuck::cast_slice(&state))?;
        eprintln!("light loaded from bake cache in {:.2}s", t.elapsed().as_secs_f32());
        Ok(())
    }

    fn bake_sky(&self) -> Result<()> {
        if self.luxel_count == 0 {
            return Ok(());
        }
        let t = std::time::Instant::now();
        let chunk = 1_000_000u32;
        let mut off = 0u32;
        while off < self.luxel_count {
            let n = (self.luxel_count - off).min(chunk);
            let groups = n.div_ceil(64);
            let gx = groups.min(65535);
            let gy = groups.div_ceil(gx);
            let mut pc = [0u32; 32];
            pc[0] = self.luxel_count;
            pc[1] = gx * 64;
            pc[2] = off;
            self.ctx.one_time(|cmd| unsafe {
                let d = &self.ctx.device;
                let sets = [self.sets0[0], self.set1];
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &sets, &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_skybake);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                d.cmd_dispatch(cmd, gx, gy, 1);
            })?;
            off += n;
        }
        eprintln!("sky visibility baked in {:.2}s", t.elapsed().as_secs_f32());
        Ok(())
    }

    fn write_sets(&self) {
        let t = &self.targets;
        for parity in 0..2 {
            let set = self.sets0[parity];
            let cur = &self.vols[parity];
            let hist = &self.vols[1 - parity];
            let ro = vk::ImageLayout::READ_ONLY_OPTIMAL;
            let g = vk::ImageLayout::GENERAL;
            let img = |v: vk::ImageView, l| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: l };
            let smp = |s| vk::DescriptorImageInfo { sampler: s, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED };
            let image_infos: Vec<(u32, vk::DescriptorType, vk::DescriptorImageInfo)> = vec![
                (3, vk::DescriptorType::SAMPLED_IMAGE, img(self.shadow2d.view, ro)),
                (4, vk::DescriptorType::SAMPLED_IMAGE, img(self.cube.view, ro)),
                (5, vk::DescriptorType::SAMPLER, smp(self.samplers[0])),
                (6, vk::DescriptorType::SAMPLER, smp(self.samplers[1])),
                (7, vk::DescriptorType::SAMPLER, smp(self.samplers[2])),
                (8, vk::DescriptorType::SAMPLED_IMAGE, img(t.albedo.view, ro)),
                (9, vk::DescriptorType::SAMPLED_IMAGE, img(t.normal.view, ro)),
                (10, vk::DescriptorType::SAMPLED_IMAGE, img(t.lmuv.view, ro)),
                (11, vk::DescriptorType::SAMPLED_IMAGE, img(t.depth.view, ro)),
                (12, vk::DescriptorType::SAMPLED_IMAGE, img(self.lm_full.view, ro)),
                (13, vk::DescriptorType::SAMPLED_IMAGE, img(self.lm_ind.view, ro)),
                (14, vk::DescriptorType::STORAGE_IMAGE, img(cur.view, g)),
                (15, vk::DescriptorType::SAMPLED_IMAGE, img(hist.view, g)),
                (16, vk::DescriptorType::SAMPLED_IMAGE, img(cur.view, g)),
                (17, vk::DescriptorType::STORAGE_IMAGE, img(self.integrated.view, g)),
                (18, vk::DescriptorType::SAMPLED_IMAGE, img(self.integrated.view, g)),
                (19, vk::DescriptorType::STORAGE_IMAGE, img(t.hdr.view, g)),
                (20, vk::DescriptorType::SAMPLED_IMAGE, img(t.hdr.view, g)),
                (21, vk::DescriptorType::SAMPLER, smp(self.samplers[3])),
                (22, vk::DescriptorType::STORAGE_IMAGE, img(t.scatter.view, g)),
                (23, vk::DescriptorType::SAMPLED_IMAGE, img(t.scatter.view, g)),
                (24, vk::DescriptorType::SAMPLED_IMAGE, img(t.hdr_copy.view, g)),
                (25, vk::DescriptorType::SAMPLED_IMAGE, img(t.refl.view, g)),
                (28, vk::DescriptorType::STORAGE_IMAGE, img(self.live.view, g)),
                (29, vk::DescriptorType::SAMPLED_IMAGE, img(self.live.view, g)),
                (31, vk::DescriptorType::STORAGE_IMAGE, img(self.live2.view, g)),
                (32, vk::DescriptorType::SAMPLED_IMAGE, img(self.live2.view, g)),
                (34, vk::DescriptorType::STORAGE_IMAGE, img(self.lstate.view, g)),
                (35, vk::DescriptorType::SAMPLED_IMAGE, img(self.lstate.view, g)),
                (36, vk::DescriptorType::STORAGE_IMAGE, img(self.lmask.view, g)),
                (37, vk::DescriptorType::SAMPLED_IMAGE, img(self.lmask.view, g)),
                (38, vk::DescriptorType::STORAGE_IMAGE, img(self.lrest.view, g)),
                (39, vk::DescriptorType::SAMPLED_IMAGE, img(self.lrest.view, g)),
                (41, vk::DescriptorType::STORAGE_IMAGE, img(self.skyvis.view, g)),
                (42, vk::DescriptorType::SAMPLED_IMAGE, img(self.skyvis.view, g)),
                (50, vk::DescriptorType::STORAGE_IMAGE, img(self.ldelta.view, g)),
                (51, vk::DescriptorType::STORAGE_IMAGE, img(self.lidx.view, g)),
            ];
            let buf_infos = [
                (0, vk::DescriptorType::UNIFORM_BUFFER, self.frame_buf.buf),
                (1, vk::DescriptorType::STORAGE_BUFFER, self.light_buf.buf),
                (2, vk::DescriptorType::STORAGE_BUFFER, self.mat_buf.buf),
                (27, vk::DescriptorType::STORAGE_BUFFER, self.luxel_buf.buf),
                (30, vk::DescriptorType::STORAGE_BUFFER, self.tri_buf.buf),
                (33, vk::DescriptorType::STORAGE_BUFFER, self.budget_buf.buf),
                (40, vk::DescriptorType::STORAGE_BUFFER, self.obj_buf.buf),
                (52, vk::DescriptorType::STORAGE_BUFFER, self.face_bufs[0].buf),
                (53, vk::DescriptorType::STORAGE_BUFFER, self.face_bufs[1].buf),
                (43, vk::DescriptorType::STORAGE_BUFFER, self.res[parity].buf),
                (44, vk::DescriptorType::STORAGE_BUFFER, self.res[1 - parity].buf),
                (45, vk::DescriptorType::STORAGE_BUFFER, self.den[0].buf),
                (46, vk::DescriptorType::STORAGE_BUFFER, self.den[1].buf),
                (47, vk::DescriptorType::STORAGE_BUFFER, self.den[2].buf),
                (48, vk::DescriptorType::STORAGE_BUFFER, self.den[3].buf),
                (49, vk::DescriptorType::STORAGE_BUFFER, self.den[4].buf),
            ];
            let bi: Vec<[vk::DescriptorBufferInfo; 1]> = buf_infos
                .iter()
                .map(|(_, _, b)| [vk::DescriptorBufferInfo { buffer: *b, offset: 0, range: vk::WHOLE_SIZE }])
                .collect();
            let ii: Vec<[vk::DescriptorImageInfo; 1]> = image_infos.iter().map(|x| [x.2]).collect();
            let mut writes = Vec::new();
            for (k, (b, ty, _)) in buf_infos.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(*b)
                        .descriptor_type(*ty)
                        .buffer_info(&bi[k]),
                );
            }
            for (k, (b, ty, _)) in image_infos.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(*b)
                        .descriptor_type(*ty)
                        .image_info(&ii[k]),
                );
            }
            let tl = [self.accel.tlas];
            let mut asw = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tl);
            let mut aw = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(26)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut asw);
            aw.descriptor_count = 1;
            writes.push(aw);
            unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        }
    }

    pub fn resize(&mut self, w: u32, h: u32) -> Result<()> {
        if w == 0 || h == 0 || (w == self.targets.w && h == self.targets.h) {
            return Ok(());
        }
        unsafe { self.ctx.device.device_wait_idle()? };
        let nt = make_targets(&self.ctx, w, h)?;
        let nr = make_res(&self.ctx, w, h)?;
        for b in std::mem::replace(&mut self.res, nr) {
            self.ctx.destroy_buffer(b);
        }
        let nd = make_den(&self.ctx, w, h)?;
        for b in std::mem::replace(&mut self.den, nd) {
            self.ctx.destroy_buffer(b);
        }
        let old = std::mem::replace(&mut self.targets, nt);
        for i in [old.albedo, old.normal, old.lmuv, old.depth, old.hdr, old.hdr_copy, old.scatter, old.refl, old.refl_depth] {
            self.ctx.destroy_image(i);
        }
        self.write_sets();
        Ok(())
    }

    pub fn size(&self) -> (u32, u32) {
        (self.targets.w, self.targets.h)
    }

    fn cube_faces(pos: Vec3, n: f32, f: f32) -> [Mat4; 6] {
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, n, f);
        let dirs = [
            (Vec3::X, Vec3::NEG_Y),
            (Vec3::NEG_X, Vec3::NEG_Y),
            (Vec3::Y, Vec3::Z),
            (Vec3::NEG_Y, Vec3::NEG_Z),
            (Vec3::Z, Vec3::NEG_Y),
            (Vec3::NEG_Z, Vec3::NEG_Y),
        ];
        dirs.map(|(d, u)| proj * Mat4::look_to_rh(pos, d, u))
    }

    fn spot_matrix(l: &crate::world::Light) -> Mat4 {
        let fov = (2.0 * l.stopdot2.clamp(-1.0, 1.0).acos() + 0.15).min(170f32.to_radians());
        let up = if l.dir.z.abs() > 0.99 { Vec3::X } else { Vec3::Z };
        Mat4::perspective_rh(fov, 1.0, 2.0, l.range.max(8.0)) * Mat4::look_to_rh(l.pos, l.dir, up)
    }

    fn sun_cascades(&self, cam: &Camera, aspect: f32, dir: Vec3) -> ([Mat4; CASCADES], [f32; CASCADES]) {
        let far = (self.scene_radius * 2.0).min(20000.0);
        let lambda = 0.9;
        let mut splits = [0f32; CASCADES];
        for (i, s) in splits.iter_mut().enumerate() {
            let t = (i + 1) as f32 / CASCADES as f32;
            let lg = NEAR * (far / NEAR).powf(t);
            let un = NEAR + (far - NEAR) * t;
            *s = lambda * lg + (1.0 - lambda) * un;
        }
        let fwd = cam.forward();
        let right = cam.right();
        let up = right.cross(fwd);
        let th = (cam.fov_y.to_radians() * 0.5).tan();
        let mut mats = [Mat4::IDENTITY; CASCADES];
        let mut z0 = NEAR;
        for i in 0..CASCADES {
            let z1 = splits[i];
            let mut corners = Vec::new();
            for z in [z0, z1] {
                let c = cam.pos + fwd * z;
                let hy = z * th;
                let hx = hy * aspect;
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        corners.push(c + right * hx * sx + up * hy * sy);
                    }
                }
            }
            let center = corners.iter().fold(Vec3::ZERO, |a, b| a + *b) / 8.0;
            let r = corners.iter().map(|c| (*c - center).length()).fold(0.0f32, f32::max);
            let r = (r / 16.0).ceil() * 16.0;
            let depth = self.scene_radius * 2.0 + r * 2.0;
            let lup = if dir.z.abs() > 0.99 { Vec3::X } else { Vec3::Z };
            let eye = center - dir * (self.scene_radius + r);
            let view = Mat4::look_to_rh(eye, dir, lup);
            let mut proj = Mat4::orthographic_rh(-r, r, -r, r, 0.0, depth);
            let m = proj * view;
            let o = m * Vec4::new(0.0, 0.0, 0.0, 1.0);
            let half = SHADOW_RES as f32 * 0.5;
            let ox = o.x * half;
            let oy = o.y * half;
            proj.w_axis.x += (ox.round() - ox) / half;
            proj.w_axis.y += (oy.round() - oy) / half;
            mats[i] = proj * view;
            z0 = z1;
        }
        (mats, splits)
    }

    pub fn render(
        &mut self,
        cam: &Camera,
        p: &Params,
        out: vk::Image,
        out_view: vk::ImageView,
        final_layout: vk::ImageLayout,
        capture: Option<vk::Buffer>,
        ui: Option<&mut dyn FnMut(vk::CommandBuffer, u32, u32)>,
    ) -> Result<()> {
        self.fix_slots();
        let ctx = &self.ctx;
        let d = &ctx.device;
        let (w, h) = (self.targets.w, self.targets.h);
        let aspect = w as f32 / h as f32;
        let view = cam.view();
        let proj = cam.proj(aspect);
        let vp = proj * view;
        if self.frame_index == 0 {
            self.prev_view_proj = vp;
        }

        let mut gpu_lights = Vec::with_capacity(self.lights.len());
        let mut layer_mats: Vec<Mat4> = vec![Mat4::IDENTITY; self.shadow2d_views.len()];
        let mut passes: Vec<(vk::ImageView, vk::Image, u32, Mat4, u32, bool)> = Vec::new();
        let mut splits = [1e9f32; 4];
        let mut sun_dir = Vec3::NEG_Z;
        let mut shadow_budget = 12u32;
        let mut deferred: Vec<usize> = Vec::new();
        if self.shadow_pos.len() != self.lights.len() {
            self.shadow_pos = self.lights.iter().map(|l| l.pos).collect();
        }
        let urgent: Vec<bool> = self.lights.iter().zip(&self.shadow_pos).map(|(l, q)| l.pos != *q).collect();
        let nl = self.lights.len().max(1);
        let rot = self.shadow_rot % nl;
        self.shadow_rot = self.shadow_rot.wrapping_add(7);
        let mut order: Vec<usize> = Vec::with_capacity(self.lights.len());
        let mut seen = vec![false; self.lights.len()];
        for &i in &self.prop_dirty {
            if i < seen.len() && !seen[i] {
                seen[i] = true;
                order.push(i);
            }
        }
        self.prop_dirty.clear();
        for k in 0..self.lights.len() {
            let i = (k + rot) % nl;
            if !seen[i] {
                order.push(i);
            }
        }
        let mut gpu_slots: Vec<Option<GpuLight>> = vec![None; self.lights.len()];
        for &i in &order {
            let l = &self.lights[i];
            let near = 2.0f32;
            let far = l.range.max(8.0);
            let (shadow, kind) = match (self.slots[i], l.kind) {
                (Slot::None, _) => (-1, l.kind),
                (Slot::Layer(k), _) => {
                    let m = Self::spot_matrix(l);
                    layer_mats[k as usize] = m;
                    if self.dirty[i] {
                        if shadow_budget > 0 || urgent[i] {
                            shadow_budget = shadow_budget.saturating_sub(1);
                            passes.push((self.shadow2d_views[k as usize], self.shadow2d.image, k, m, SHADOW_RES, false));
                        } else {
                            deferred.push(i);
                        }
                    }
                    (k as i32, l.kind)
                }
                (Slot::Cube(k), _) => {
                    if self.dirty[i] && shadow_budget == 0 && !urgent[i] {
                        deferred.push(i);
                    } else if self.dirty[i] {
                        shadow_budget = shadow_budget.saturating_sub(1);
                        for (f, m) in Self::cube_faces(l.pos, near, far).iter().enumerate() {
                            let layer = k * 6 + f as u32;
                            passes.push((self.cube_views[layer as usize], self.cube.image, layer, *m, self.cube.extent.width, true));
                        }
                    }
                    (k as i32, l.kind)
                }
                (Slot::Sun(base), _) => {
                    sun_dir = l.dir;
                    let (mats, s) = self.sun_cascades(cam, aspect, l.dir);
                    splits = s;
                    for (c, m) in mats.iter().enumerate() {
                        let layer = base + c as u32;
                        layer_mats[layer as usize] = *m;
                        passes.push((self.shadow2d_views[layer as usize], self.shadow2d.image, layer, *m, SHADOW_RES, false));
                    }
                    (base as i32, l.kind)
                }
            };
            gpu_slots[i] = Some(GpuLight {
                pos: l.pos.into(),
                kind: match kind {
                    LightKind::Point => 0,
                    LightKind::Spot => 1,
                    LightKind::Sun => 2,
                    LightKind::Surface => 3,
                },
                color: l.color.into(),
                range: l.range,
                dir: l.dir.into(),
                exponent: l.exponent,
                atten: l.atten.into(),
                shadow,
                cone: [l.stopdot, l.stopdot2, near, far],
                extra: [if l.volumetric { 1.0 } else { 0.0 }, if l.shadows && shadow < 0 { 1.0 } else { 0.0 }, 0.0, 0.0],
            });
        }
        let _ = sun_dir;
        for (i, m) in self.sky_mats.iter().enumerate() {
            let layer = self.sky_base + i as u32;
            layer_mats[layer as usize] = *m;
            if self.sky_dirty {
                passes.push((self.shadow2d_views[layer as usize], self.shadow2d.image, layer, *m, SHADOW_RES, false));
            }
        }
        self.sky_dirty = false;
        for dflag in self.dirty.iter_mut() {
            *dflag = false;
        }
        gpu_lights.extend(gpu_slots.into_iter().flatten());
        for (i, l) in self.lights.iter().enumerate() {
            if !deferred.contains(&i) {
                self.shadow_pos[i] = l.pos;
            }
        }
        for i in deferred {
            self.dirty[i] = true;
        }
        if !gpu_lights.is_empty() {
            self.light_buf.write(0, &gpu_lights);
        }
        self.mat_buf.write(0, &layer_mats);
        self.last_layer_mats = layer_mats.clone();

        let parity = (self.frame_index & 1) as usize;
        let mut flags = 0u32;
        if p.fog {
            flags |= 1;
        }
        if p.shadows {
            flags |= 2;
        }
        if self.has_indirect {
            flags |= 4;
        }
        if p.raw {
            flags |= 8;
        }
        if p.aces {
            flags |= 16;
        }
        let ubo = FrameUbo {
            view_proj: vp,
            inv_view_proj: vp.inverse(),
            prev_view_proj: self.prev_view_proj,
            view,
            cam_pos: cam.pos.extend(self.start.elapsed().as_secs_f32() * self.skypaint.map(|s| s.starspeed).unwrap_or(0.0)),
            cam_fwd: cam.forward().extend(1.0 / (cam.fov_y.to_radians() * 0.5).tan()),
            screen: Vec4::new(w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32),
            params: Vec4::new(p.exposure, p.indirect_scale, if p.fog { p.fog_density } else { 0.0 }, p.fog_g),
            vol: Vec4::new(
                NEAR,
                3000.0,
                (self.frame_index % 1024) as f32,
                if self.frame_index == 0 { 1.0 } else { 0.15 },
            ),
            counts: [self.lights.len() as u32, p.mode, self.sky_base, flags],
            cascade_splits: Vec4::from(splits),
            fog_color: Vec4::new(0.02, 0.025, 0.03, p.ambient),
            shadow_params: Vec4::new(p.light_size, p.sun_angle, if self.relight && p.mode >= 8 { (self.light_buf.size as usize / std::mem::size_of::<GpuLight>() - DELTA_SLOTS) as f32 } else { -1.0 }, NEAR),
            sky_ambient: self.sky_ambient.extend(p.sky),
            fog_height: Vec4::new(self.scene_center.z - self.scene_radius, 0.0, p.fog_ambient, self.sky_mats.len() as f32),
            sky_tex0: match self.sky_faces {
                Some(f) => [f[0], f[1], f[2], f[3]],
                None => [0; 4],
            },
            sky_tex1: match (self.skypaint, self.sky_faces) {
                (Some(sp), _) => [0, 0, 2, sp.stars.unwrap_or(0)],
                (None, Some(f)) => [f[4], f[5], 1, 0],
                _ => [0; 4],
            },
            sp0: self.skypaint.map(|s| s.top.extend(s.fadebias)).unwrap_or(Vec4::ZERO),
            sp1: self.skypaint.map(|s| s.bottom.extend(s.duskscale)).unwrap_or(Vec4::ZERO),
            sp2: self.skypaint.map(|s| s.dusk.extend(s.starscale)).unwrap_or(Vec4::ZERO),
            sp3: self.skypaint.map(|s| s.sunnormal.extend(s.sunsize)).unwrap_or(Vec4::ZERO),
            sp4: self.skypaint.map(|s| s.suncolor.extend(s.starfade)).unwrap_or(Vec4::ZERO),
            sky_fog: self.sky_fog.map(|f| Vec4::new(f.1[0], f.1[1], f.1[2], 1.0)).unwrap_or(Vec4::ZERO),
            sky_fog_color: self.sky_fog.map(|f| Vec3::from(f.0).extend(0.0)).unwrap_or(Vec4::ZERO),
            extra: [self.lights.iter().position(|l| l.kind == LightKind::Sun).map(|i| i as u32).unwrap_or(u32::MAX), self.frame_index as u32, p.ris as u32, (p.gi && p.mode == 2) as u32],
        };
        self.frame_buf.write(0, &[ubo]);
        self.prev_view_proj = vp;
        if self.need_bake && self.luxel_count > 0 && (p.mode >= 8 || (p.gi && p.mode == 2)) {
            self.need_bake = false;
            if self.bake_lights.len() != self.lights.len() {
                self.bake_lights = self.lights.clone();
            }
            let plain: Vec<GpuLight> = self.bake_lights.iter().map(gpu_light_plain).collect();
            self.light_buf.write(0, &plain);
            let key = {
                let mut h = crate::bakecache::Hasher::new();
                h.bytes(&self.bake_base.to_le_bytes());
                for l in &self.bake_lights {
                    h.bytes(bytemuck::cast_slice(&live_key(l)));
                }
                h.bytes(bytemuck::cast_slice(&[p.light_size, p.sun_angle, p.sky]));
                h.finish()
            };
            let cached = std::env::var("SRCRENDER_REBAKE").is_err() && crate::bakecache::path("bake", key).exists() && self.load_bake(key).map_err(|e| eprintln!("bake cache unusable: {}", e)).is_ok();
            if !cached {
                eprintln!("no bake cache for this map state, baking");
                self.bake_live(parity)?;
                if let Err(e) = self.save_bake(key) {
                    eprintln!("bake cache save failed: {}", e);
                }
            }
            if !gpu_lights.is_empty() {
                self.light_buf.write(0, &gpu_lights);
            }
            self.live_snap = self.lights.iter().map(live_key).collect();
            self.live_params = [p.light_size, p.sun_angle, p.sky];
            self.live_global = false;
            self.live_sph.clear();
            self.live_delta = false;
            self.live_seeded = false;
            self.direct_left = 0;
            self.bounce_left = 0;
            self.tier_frames = u32::MAX / 2;
            self.relight = true;
            self.live_orig = self.bake_lights.clone();
            self.live_chg.clear();
            self.delta_restart = false;
        }

        let cmd = self.cmd;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_reset_query_pool(cmd, self.qpool, 0, 8);
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, 0);
            let sets = [self.sets0[parity], self.set1];
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &sets, &[]);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &sets, &[]);
            d.cmd_bind_vertex_buffers(cmd, 0, &[self.vbuf.buf], &[0]);
            d.cmd_bind_index_buffer(cmd, self.ibuf.buf, 0, vk::IndexType::UINT32);

            let opaque_count: u32 = self
                .draws
                .iter()
                .filter(|d| d.2[2] & crate::world::MAT_TRANSLUCENT == 0)
                .map(|d| d.1)
                .sum();
            for (pview, pimg, layer, m, res, _cube) in &passes {
                ctx.barrier(cmd, *pimg, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, *layer, 1);
                let da = vk::RenderingAttachmentInfo::default()
                    .image_view(*pview)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: *res, height: *res } };
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).depth_attachment(&da));
                d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: *res as f32, height: *res as f32, min_depth: 0.0, max_depth: 1.0 }]);
                d.cmd_set_scissor(cmd, 0, &[area]);
                d.cmd_set_depth_bias(cmd, 1.0, 0.00002, 1.0);
                for alpha in [false, true] {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, if alpha { self.p_shadow_alpha } else { self.p_shadow });
                    for dr in &self.draws {
                        if dr.2[2] & (crate::world::MAT_TRANSLUCENT | crate::world::MAT_SKYBOX) != 0 || (dr.2[2] & crate::world::MAT_ALPHATEST != 0) != alpha {
                            continue;
                        }
                        let mut spc = [0u8; 80];
                        spc[..64].copy_from_slice(bytemuck::bytes_of(m));
                        spc[64..68].copy_from_slice(&dr.2[3].to_le_bytes());
                        spc[68..72].copy_from_slice(&dr.2[0].to_le_bytes());
                        d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE, 0, &spc);
                        d.cmd_draw_indexed(cmd, dr.1, 1, dr.0, 0, 0);
                    }
                }
                d.cmd_end_rendering(cmd);
                ctx.barrier(cmd, *pimg, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL, *layer, 1);
            }
            let _ = opaque_count;

            let t = &self.targets;
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, 1);
            for i in [&t.albedo, &t.normal, &t.lmuv] {
                ctx.img_barrier(cmd, i, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            }
            ctx.img_barrier(cmd, &t.depth, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
            let ca: Vec<_> = [&t.albedo, &t.normal, &t.lmuv]
                .iter()
                .map(|i| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(i.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] } })
                })
                .collect();
            let da = vk::RenderingAttachmentInfo::default()
                .image_view(t.depth.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: w, height: h } };
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca).depth_attachment(&da),
            );
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cmd, 0, &[area]);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.p_gbuffer);
            let sky_vp = self.sky_cam.map(|(o, sc)| {
                let sky_cam = Camera { pos: o + cam.pos / sc, ..*cam };
                let mut p = Mat4::perspective_infinite_reverse_rh(cam.fov_y.to_radians(), aspect, NEAR / sc);
                p.y_axis.y *= -1.0;
                p * sky_cam.view()
            });
            for pass in 0..2 {
                let (pvp, max_d) = if pass == 0 {
                    match sky_vp {
                        Some(m) if std::env::var("SRCRENDER_NOSKY3D").is_err() => (m, 1e-6f32),
                        _ => continue,
                    }
                } else {
                    (vp, 1.0f32)
                };
                d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: max_d }]);
                for dr in &self.draws {
                    let is_sky = dr.2[2] & crate::world::MAT_SKYBOX != 0;
                    if is_sky != (pass == 0) {
                        continue;
                    }
                    if pass == 1 && std::env::var("SRCRENDER_SKYONLY").is_ok() {
                        continue;
                    }
                    let mut pc = [0u8; 96];
                    pc[..16].copy_from_slice(bytemuck::cast_slice(&dr.2[..4]));
                    pc[16..80].copy_from_slice(bytemuck::bytes_of(&pvp));
                    pc[80..96].copy_from_slice(bytemuck::cast_slice(&dr.2[4..]));
                    d.cmd_push_constants(
                        cmd,
                        self.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                        0,
                        &pc,
                    );
                    d.cmd_draw_indexed(cmd, dr.1, 1, dr.0, 0, 0);
                }
            }
            d.cmd_end_rendering(cmd);
            for i in [&t.albedo, &t.normal, &t.lmuv] {
                ctx.img_barrier(cmd, i, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL);
            }
            ctx.img_barrier(cmd, &t.depth, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL);

            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, 2);
            if p.fog {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_inject);
                d.cmd_dispatch(cmd, VOL_DIMS[0].div_ceil(4), VOL_DIMS[1].div_ceil(4), VOL_DIMS[2].div_ceil(4));
                ctx.memory_barrier(cmd);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_integrate);
                d.cmd_dispatch(cmd, VOL_DIMS[0].div_ceil(8), VOL_DIMS[1].div_ceil(8), 1);
                ctx.memory_barrier(cmd);
            }

            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, 3);
            let lp = [p.light_size, p.sun_angle, p.sky];
            if self.live_seeded {
                self.live_params = lp;
                self.live_seeded = false;
            }
            if self.live_delta && p.mode >= 8 {
                self.live_delta = false;
                self.live_global = true;
            }
            if self.luxel_count > 0 && self.relight {
                let keys: Vec<[f32; 18]> = self.lights.iter().map(live_key).collect();
                let mut fallback = keys.len() < self.live_orig.len() || self.live_global;
                let mut chg: Vec<(usize, [f32; 18])> = Vec::new();
                for (i, k) in keys.iter().enumerate() {
                    let o = self.live_orig.get(i).map(live_key);
                    if o != Some(*k) {
                        if k[16] == 2.0 || o.is_some_and(|o| o[16] == 2.0) {
                            fallback = true;
                        }
                        chg.push((i, *k));
                    }
                }
                if chg.len() > DELTA_SLOTS {
                    fallback = true;
                }
                if fallback {
                    self.relight = false;
                    self.need_bake = true;
                    self.bake_lights = self.lights.clone();
                    self.live_global = false;
                } else if chg != self.live_chg {
                    self.live_chg = chg;
                    self.delta_restart = true;
                }
                self.live_snap = keys;
            } else if self.luxel_count > 0 && self.live_delta {
                let keys: Vec<[f32; 18]> = self.lights.iter().map(live_key).collect();
                let mut fallback = keys.len() < self.live_orig.len();
                let mut chg: Vec<(usize, [f32; 18])> = Vec::new();
                for (i, k) in keys.iter().enumerate() {
                    let o = self.live_orig.get(i).map(live_key);
                    if o != Some(*k) {
                        if k[16] == 2.0 || o.is_some_and(|o| o[16] == 2.0) {
                            fallback = true;
                        }
                        chg.push((i, *k));
                    }
                }
                if chg.len() > DELTA_SLOTS {
                    fallback = true;
                }
                if fallback {
                    self.live_delta = false;
                    self.live_global = true;
                } else if chg != self.live_chg {
                    if std::env::var("SRCRENDER_LIVE_DEBUG").is_ok() {
                        eprintln!("live delta restart frame {} changed {:?}", self.frame_index, chg.iter().map(|c| c.0).collect::<Vec<_>>());
                    }
                    self.live_chg = chg;
                    self.delta_restart = true;
                }
                self.live_snap = keys;
            } else if self.luxel_count > 0 {
                let keys: Vec<[f32; 18]> = self.lights.iter().map(live_key).collect();
                if keys.len() != self.live_snap.len() {
                    let n0 = self.live_snap.len();
                    if keys.len() > n0 && keys[..n0] == self.live_snap[..] {
                        for k in &keys[n0..] {
                            if k[16] == 2.0 {
                                self.live_global = true;
                            } else {
                                self.live_sph.push([k[0], k[1], k[2], k[15]]);
                            }
                        }
                    } else {
                        self.live_global = true;
                    }
                } else {
                    for (a, b) in self.live_snap.iter().zip(keys.iter()) {
                        if a != b {
                            if a[16] == 2.0 || b[16] == 2.0 {
                                self.live_global = true;
                            }
                            self.live_sph.push([a[0], a[1], a[2], a[15]]);
                            self.live_sph.push([b[0], b[1], b[2], b[15]]);
                        }
                    }
                }
                if std::env::var("SRCRENDER_LIVE_DEBUG").is_ok() && (self.live_global || !self.live_sph.is_empty()) {
                    eprintln!("live reset frame {} global {} sph {:?}", self.frame_index, self.live_global, self.live_sph);
                }
                self.live_snap = keys;
            }
            if lp != self.live_params {
                self.live_params = lp;
                self.live_global = true;
            }
            if self.live_global {
                self.live_delta = false;
            }
            if self.luxel_count > 0 && self.relight && (p.mode >= 8 || (p.gi && p.mode == 2)) {
                let lc = self.luxel_count as u64;
                if self.delta_restart {
                    self.direct_left = LIVE_TARGET + 2;
                }
                let _ = lc;
                {
                    let cap = self.light_buf.size as usize / std::mem::size_of::<GpuLight>();
                    let base = cap - DELTA_SLOTS;
                    let mut tail = vec![gpu_light_plain(&self.lights[0]); DELTA_SLOTS];
                    for t in tail.iter_mut() {
                        t.color = [0.0; 3];
                        t.extra = [0.0; 4];
                    }
                    for (k, &(i, _)) in self.live_chg.iter().enumerate() {
                        let mut g = match self.live_orig.get(i) {
                            Some(o) => gpu_light_plain(o),
                            None => {
                                let mut z = gpu_light_plain(&self.lights[i]);
                                z.color = [0.0; 3];
                                z
                            }
                        };
                        g.extra = [i as f32, 1.0, 0.0, 0.0];
                        tail[k] = g;
                    }
                    self.light_buf.write(base * std::mem::size_of::<GpuLight>(), &tail);
                }
                if self.direct_left > 0 {
                    let cap = self.light_buf.size as usize / std::mem::size_of::<GpuLight>();
                    let base = cap - DELTA_SLOTS;
                    let groups = self.luxel_count.div_ceil(64);
                    let gx = groups.min(65535);
                    let gy = groups.div_ceil(gx);
                    let mut pc = [0u32; 32];
                    pc[0] = self.luxel_count;
                    pc[1] = gx * 64;
                    pc[2] = self.frame_index as u32;
                    pc[3] = self.live_chg.len() as u32 | if self.delta_restart { 0x400 } else { 0 };
                    pc[4] = u32::MAX;
                    pc[5] = base as u32;
                    pc[6] = LIVE_TARGET;
                    for (k, c) in self.live_chg.iter().enumerate() {
                        pc[8 + k] = c.0 as u32;
                    }
                    let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
                    d.cmd_fill_buffer(cmd, self.budget_buf.buf, 0, 16, 0);
                    ctx.memory_barrier(cmd);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_relight);
                    d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(&pc));
                    d.cmd_dispatch(cmd, gx, gy, 1);
                    ctx.memory_barrier(cmd);
                    self.direct_left -= 1;
                }
                self.delta_restart = false;
            } else if self.luxel_count > 0 && self.live_delta && p.gi && p.mode == 2 {
                let lc = self.luxel_count as u64;
                if self.delta_restart {
                    self.direct_left = (DELTA_GOAL as u64 * lc.div_ceil(self.live_budget as u64)) as u32 + 2;
                }
                if self.direct_left > 0 {
                    let cap = self.light_buf.size as usize / std::mem::size_of::<GpuLight>();
                    let base = cap - DELTA_SLOTS;
                    let zero = crate::world::Light { color: Vec3::ZERO, ..self.lights[self.live_chg.first().map_or(0, |c| c.0)].clone() };
                    let olds: Vec<GpuLight> = self.live_chg.iter().map(|&(i, _)| gpu_light_plain(self.live_orig.get(i).unwrap_or(&zero))).collect();
                    if !olds.is_empty() {
                        self.light_buf.write(base * std::mem::size_of::<GpuLight>(), &olds);
                    }
                    let groups = self.luxel_count.div_ceil(64);
                    let gx = groups.min(65535);
                    let gy = groups.div_ceil(gx);
                    let mut pc = [0u32; 32];
                    pc[0] = self.luxel_count;
                    pc[1] = gx * 64;
                    pc[2] = self.frame_index as u32;
                    pc[3] = self.live_chg.len() as u32 | if self.delta_restart { 0x400 } else { 0 };
                    pc[4] = self.live_budget;
                    pc[5] = base as u32;
                    pc[6] = DELTA_GOAL;
                    for (k, c) in self.live_chg.iter().enumerate() {
                        pc[8 + k] = c.0 as u32;
                    }
                    let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
                    d.cmd_fill_buffer(cmd, self.budget_buf.buf, 0, 16, 0);
                    ctx.memory_barrier(cmd);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_delta);
                    d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(&pc));
                    d.cmd_dispatch(cmd, gx, gy, 1);
                    ctx.memory_barrier(cmd);
                    self.direct_left -= 1;
                }
                self.delta_restart = false;
            } else if self.luxel_count > 0 && (p.mode >= 8 || (p.gi && p.mode == 2)) {
                let lc = self.luxel_count as u64;
                let target = LIVE_TARGET;
                if self.live_global || self.live_sph.len() > 6 {
                    self.live_global = true;
                    self.live_local = false;
                    self.tier_frames = 0;
                    self.direct_left = (target as u64 * lc.div_ceil(self.live_budget as u64)) as u32 + target + 2;
                } else if !self.live_sph.is_empty() {
                    if self.direct_left == 0 {
                        self.live_local = true;
                    }
                    if self.live_local {
                        self.direct_left = self.direct_left.max(target * 3 + 2);
                    } else {
                        self.tier_frames = 0;
                        self.direct_left = self.direct_left.max((target as u64 * lc.div_ceil(self.live_budget as u64)) as u32 + target + 2);
                    }
                }
                let period = self.luxel_count.div_ceil(self.bounce_budget).max(1);
                if self.live_global || !self.live_sph.is_empty() || self.direct_left > 0 {
                    self.bounce_left = self.bounce_left.max(if self.live_local { 72 } else { 64 * period });
                }
                let groups = self.luxel_count.div_ceil(64);
                let gx = groups.min(65535);
                let gy = groups.div_ceil(gx);
                let mut pc = [0u32; 32];
                pc[0] = self.luxel_count;
                pc[1] = gx * 64;
                pc[2] = self.frame_index as u32;
                pc[3] = self.live_sph.len().min(6) as u32 | if self.live_global { 0x100 } else { 0 } | if self.live_local { 0x200 } else { 0 };
                pc[4] = self.live_budget;
                pc[5] = if self.live_local { target } else { ((self.tier_frames as u64 * self.live_budget as u64) / lc).min(target as u64) as u32 };
                pc[6] = target;
                pc[7] = period;
                for (k, sp) in self.live_sph.iter().take(6).enumerate() {
                    for c in 0..4 {
                        pc[8 + k * 4 + c] = sp[c].to_bits();
                    }
                }
                let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
                if self.direct_left > 0 {
                    d.cmd_fill_buffer(cmd, self.budget_buf.buf, 0, 16, 0);
                    ctx.memory_barrier(cmd);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_live);
                    d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(&pc));
                    d.cmd_dispatch(cmd, gx, gy, 1);
                    ctx.memory_barrier(cmd);
                    self.direct_left -= 1;
                    self.tier_frames = self.tier_frames.saturating_add(1);
                }
                self.live_global = false;
                self.live_sph.clear();
                if (p.mode == 8 || (p.gi && p.mode == 2)) && self.bounce_left > 0 {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_bounce);
                    d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(&pc));
                    d.cmd_dispatch(cmd, gx, gy, 1);
                    ctx.memory_barrier(cmd);
                    self.bounce_left -= 1;
                }
            }
            if p.fog && p.fog_density > 0.0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_scatter);
                d.cmd_dispatch(cmd, (w / 2).max(1).div_ceil(16), (h / 2).max(1).div_ceil(16), 1);
                ctx.memory_barrier(cmd);
            }
            d.cmd_fill_buffer(cmd, self.den[4].buf, 0, 4, 0);
            ctx.memory_barrier(cmd);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_lighting);
            d.cmd_dispatch(cmd, w.div_ceil(16), h.div_ceil(16), 1);
            ctx.memory_barrier(cmd);
            if (p.ris || p.gi) && p.mode == 2 {
                let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_atrous);
                let mut src = 0u32;
                for it in 0..4u32 {
                    let dst = 1 - src;
                    d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(&[1u32 << it, src, dst, 0]));
                    d.cmd_dispatch_indirect(cmd, self.den[4].buf, 0);
                    ctx.memory_barrier(cmd);
                    src = dst;
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_composite);
                d.cmd_push_constants(cmd, self.layout, stages, 0, bytemuck::cast_slice(&[0u32, src, 0, 0]));
                d.cmd_dispatch_indirect(cmd, self.den[4].buf, 0);
                ctx.memory_barrier(cmd);
            }

            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, 4);
            if !self.water_draws.is_empty() {
                let t = &self.targets;
                let (rw, rh) = (t.refl.extent.width, t.refl.extent.height);
                let rarea = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: rw, height: rh } };
                ctx.img_barrier(cmd, &t.refl_depth, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
                let rca = [vk::RenderingAttachmentInfo::default()
                    .image_view(t.refl.view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                let rda = vk::RenderingAttachmentInfo::default()
                    .image_view(t.refl_depth.view)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(rarea).layer_count(1).color_attachments(&rca).depth_attachment(&rda));
                d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: rw as f32, height: rh as f32, min_depth: 0.0, max_depth: 1.0 }]);
                d.cmd_set_scissor(cmd, 0, &[rarea]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.p_reflect);
                let hz = self.water_h;
                let mirror = Mat4::from_translation(Vec3::new(0.0, 0.0, hz))
                    * Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0))
                    * Mat4::from_translation(Vec3::new(0.0, 0.0, -hz));
                let rvp = vp * mirror;
                for dr in &self.draws {
                    let fl = dr.2[2];
                    if fl & (crate::world::MAT_SKYBOX | crate::world::MAT_TRANSLUCENT) != 0 {
                        continue;
                    }
                    let mut pc = [0u8; 96];
                    pc[..64].copy_from_slice(bytemuck::bytes_of(&rvp));
                    pc[64..76].copy_from_slice(bytemuck::cast_slice(&[dr.2[0], dr.2[1], fl]));
                    pc[76..80].copy_from_slice(bytemuck::bytes_of(&hz));
                    pc[80..84].copy_from_slice(&dr.2[3].to_le_bytes());
                    d.cmd_push_constants(
                        cmd,
                        self.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                        0,
                        &pc,
                    );
                    d.cmd_draw_indexed(cmd, dr.1, 1, dr.0, 0, 0);
                }
                d.cmd_end_rendering(cmd);
                ctx.memory_barrier(cmd);
                let full = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
                d.cmd_copy_image(
                    cmd,
                    t.hdr.image,
                    vk::ImageLayout::GENERAL,
                    t.hdr_copy.image,
                    vk::ImageLayout::GENERAL,
                    &[vk::ImageCopy {
                        src_subresource: full,
                        src_offset: vk::Offset3D::default(),
                        dst_subresource: full,
                        dst_offset: vk::Offset3D::default(),
                        extent: vk::Extent3D { width: w, height: h, depth: 1 },
                    }],
                );
                ctx.memory_barrier(cmd);
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(t.hdr.view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let da = vk::RenderingAttachmentInfo::default()
                    .image_view(t.depth.view)
                    .image_layout(vk::ImageLayout::READ_ONLY_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::NONE);
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca).depth_attachment(&da));
                d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]);
                d.cmd_set_scissor(cmd, 0, &[area]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.p_water);
                let time = self.start.elapsed().as_secs_f32();
                for (first, count, tex, fog, wat, scr) in &self.water_draws {
                    let mut pc = [0u8; 128];
                    pc[..64].copy_from_slice(bytemuck::bytes_of(&vp));
                    pc[64..80].copy_from_slice(bytemuck::cast_slice(fog));
                    pc[80..96].copy_from_slice(bytemuck::cast_slice(&[time, scr[0], scr[1], std::env::var("SRCRENDER_WATERDBG").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0)]));
                    pc[96..112].copy_from_slice(bytemuck::cast_slice(&[*tex, scr[2].to_bits(), scr[3].to_bits(), 0]));
                    pc[112..128].copy_from_slice(bytemuck::cast_slice(wat));
                    d.cmd_push_constants(
                        cmd,
                        self.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                        0,
                        &pc,
                    );
                    d.cmd_draw_indexed(cmd, *count, 1, *first, 0, 0);
                }
                d.cmd_end_rendering(cmd);
                ctx.memory_barrier(cmd);
            }

            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, 5);
            ctx.barrier(cmd, out, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, 0, 1);
            let oa = [vk::RenderingAttachmentInfo::default()
                .image_view(out_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)];
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&oa));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.p_tonemap);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
            if !self.capture_ui {
            if let Some(buf) = capture {
                    ctx.barrier(cmd, out, vk::ImageAspectFlags::COLOR, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, 0, 1);
                    d.cmd_copy_image_to_buffer(
                        cmd,
                        out,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buf,
                        &[vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            image_offset: vk::Offset3D::default(),
                            image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                        }],
                    );
                    ctx.barrier(cmd, out, vk::ImageAspectFlags::COLOR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, 0, 1);
                }
            }
            if let Some(f) = ui {
                let ua = [vk::RenderingAttachmentInfo::default()
                    .image_view(out_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ua));
                f(cmd, w, h);
                d.cmd_end_rendering(cmd);
            }
            if self.capture_ui {
            if let Some(buf) = capture {
                    ctx.barrier(cmd, out, vk::ImageAspectFlags::COLOR, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, 0, 1);
                    d.cmd_copy_image_to_buffer(
                        cmd,
                        out,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buf,
                        &[vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            image_offset: vk::Offset3D::default(),
                            image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                        }],
                    );
                    ctx.barrier(cmd, out, vk::ImageAspectFlags::COLOR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, 0, 1);
                }
            }
            ctx.barrier(cmd, out, vk::ImageAspectFlags::COLOR, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, final_layout, 0, 1);
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, 6);
            d.end_command_buffer(cmd)?;
        }
        self.frame_index += 1;
        Ok(())
    }

    pub fn dump_shadow_layer(&self, layer: u32, path: &std::path::Path) -> Result<()> {
        let res = self.shadow2d.extent.width;
        let size = (res * res * 4) as u64;
        let buf = self.ctx.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "dump")?;
        self.ctx.one_time(|cmd| unsafe {
            self.ctx.barrier(cmd, self.shadow2d.image, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, layer, 1);
            self.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                self.shadow2d.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buf.buf,
                &[vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        mip_level: 0,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: res, height: res, depth: 1 },
                }],
            );
            self.ctx.barrier(cmd, self.shadow2d.image, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL, layer, 1);
        })?;
        let px: &[f32] = unsafe { std::slice::from_raw_parts(buf.ptr() as *const f32, (res * res) as usize) };
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for &v in px {
            if v < 1.0 {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        eprintln!("shadow layer {} depth range {} .. {}", layer, lo, hi);
        if let Ok(pr) = std::env::var("SRCRENDER_PROBE") {
            let v: Vec<f32> = pr.split(',').filter_map(|t| t.parse().ok()).collect();
            let m = self.last_layer_mats[layer as usize];
            let c = m * Vec4::new(v[0], v[1], v[2], 1.0);
            let u = c.x * 0.5 + 0.5;
            let vv = c.y * 0.5 + 0.5;
            let tx = ((u * res as f32) as i64).clamp(0, res as i64 - 1) as usize;
            let ty = ((vv * res as f32) as i64).clamp(0, res as i64 - 1) as usize;
            let ty2 = res as usize - 1 - ty;
            eprintln!("probe uv {} {} depth {} stored {} flipped {}", u, vv, c.z, px[ty * res as usize + tx], px[ty2 * res as usize + tx]);
        }
        let img: Vec<u8> = px.iter().map(|&v| if v >= 1.0 { 255 } else { ((v - lo) / (hi - lo).max(1e-6) * 230.0) as u8 }).collect();
        let f = std::fs::File::create(path)?;
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), res, res);
        enc.set_color(png::ColorType::Grayscale);
        enc.write_header()?.write_image_data(&img)?;
        self.ctx.destroy_buffer(buf);
        Ok(())
    }

    fn free_slot(&mut self, i: usize) {
        match self.slots[i] {
            Slot::Layer(k) => self.free_layers.push(k),
            Slot::Cube(k) => self.free_cubes.push(k),
            _ => {}
        }
        self.slots[i] = Slot::None;
    }

    fn fix_slots(&mut self) {
        for i in 0..self.lights.len() {
            let w = want(&self.lights[i]);
            if w == self.slot_want[i] {
                continue;
            }
            self.slot_want[i] = w;
            self.free_slot(i);
            self.slots[i] = match w {
                Want::None => Slot::None,
                Want::Layer => self.free_layers.pop().map(Slot::Layer).unwrap_or(Slot::None),
                Want::Cube => self.free_cubes.pop().map(Slot::Cube).unwrap_or(Slot::None),
                Want::Sun => {
                    if self.slots.iter().any(|s| matches!(s, Slot::Sun(_))) {
                        Slot::None
                    } else {
                        Slot::Sun(0)
                    }
                }
            };
            self.dirty[i] = true;
        }
    }

    pub fn live_progress(&self) -> Option<f32> {
        if self.luxel_count == 0 {
            return None;
        }
        let lc = self.luxel_count as u64;
        let total = (LIVE_TARGET as u64 * lc.div_ceil(self.live_budget as u64)) as u32 + LIVE_TARGET + 2;
        Some(1.0 - self.direct_left as f32 / total as f32)
    }

    pub fn set_objects(&mut self, mats: &[Mat4]) {
        self.set_objects_vis(mats, &|_, _| true);
    }

    pub fn set_objects_vis(&mut self, mats: &[Mat4], vis: &dyn Fn(Vec3, Vec3) -> bool) {
        let n = mats.len().min(self.obj_bounds.len());
        if self.obj_shadow.len() != self.obj_mats.len() {
            self.obj_shadow = self.obj_mats.clone();
        }
        let mut moved: Vec<(Vec3, f32)> = Vec::new();
        let mut changed = false;
        for i in 0..n {
            if mats[i] != self.obj_mats[i + 1] {
                self.obj_mats[i + 1] = mats[i];
                changed = true;
                let (c, r) = self.obj_bounds[i];
                let old = self.obj_shadow[i + 1];
                let drift = [c, c + Vec3::new(r, 0.0, 0.0), c + Vec3::new(0.0, r, 0.0), c + Vec3::new(0.0, 0.0, r)]
                    .iter()
                    .map(|q| (old.transform_point3(*q) - mats[i].transform_point3(*q)).length())
                    .fold(0.0f32, f32::max);
                if drift > 1.0 {
                    moved.push((old.transform_point3(c), r));
                    moved.push((mats[i].transform_point3(c), r));
                    self.obj_shadow[i + 1] = mats[i];
                }
            }
        }
        if changed {
            self.obj_buf.write(0, &self.obj_mats);
        }
        if moved.is_empty() {
            return;
        }
        for (li, l) in self.lights.iter().enumerate() {
            if l.kind == LightKind::Sun {
                continue;
            }
            let lum = l.color.max_element();
            let hit = moved.iter().any(|(c, r)| {
                let d = (*c - l.pos).length();
                if d >= l.range + *r {
                    return false;
                }
                let dd = (d - *r).max(1.0);
                let e = lum / (l.atten.x + l.atten.y * dd + l.atten.z * dd * dd).max(1e-4);
                e > 0.01 && (d < *r * 2.0 || vis(l.pos, *c))
            });
            if hit {
                self.dirty[li] = true;
                self.prop_dirty.push(li);
            }
        }
        if std::env::var("SRCRENDER_DIRTY").is_ok() {
            eprintln!("props moved {} lights dirty {}", moved.len() / 2, self.dirty.iter().filter(|d| **d).count());
        }
    }

    pub fn add_light(&mut self, l: crate::world::Light) -> Option<usize> {
        if (self.lights.len() + 1 + DELTA_SLOTS) * std::mem::size_of::<GpuLight>() > self.light_buf.size as usize {
            return None;
        }
        self.lights.push(l);
        self.slots.push(Slot::None);
        self.slot_want.push(Want::None);
        self.dirty.push(true);
        let i = self.lights.len() - 1;
        self.slot_want[i] = if want(&self.lights[i]) == Want::None { Want::Cube } else { Want::None };
        Some(i)
    }

    pub fn remove_light(&mut self, i: usize) {
        if i >= self.lights.len() {
            return;
        }
        self.free_slot(i);
        self.lights.remove(i);
        self.slots.remove(i);
        self.slot_want.remove(i);
        self.dirty.remove(i);
    }

    pub fn has_shadow_slot(&self, i: usize) -> bool {
        !matches!(self.slots.get(i), Some(Slot::None) | None)
    }

    pub fn view_proj(&self, cam: &Camera) -> Mat4 {
        let (w, h) = (self.targets.w, self.targets.h);
        cam.proj(w as f32 / h as f32) * cam.view()
    }

    pub fn read_timings(&mut self) {
        let mut q = [0u64; 7];
        let ok = unsafe {
            self.ctx.device.get_query_pool_results(self.qpool, 0, &mut q, vk::QueryResultFlags::TYPE_64)
        };
        if ok.is_ok() {
            let tp = self.ctx.props.limits.timestamp_period as f64 / 1e6;
            for k in 0..6 {
                let ms = (q[k + 1].saturating_sub(q[k])) as f64 * tp;
                self.timings[k] = self.timings[k] * 0.9 + ms as f32 * 0.1;
            }
        }
    }

    pub fn light_count(&self) -> usize {
        self.lights.len()
    }

    pub fn mark_all_dirty(&mut self) {
        for d in self.dirty.iter_mut() {
            *d = true;
        }
    }

    pub fn set_layouts(&self) -> [vk::DescriptorSetLayout; 2] {
        self.set_layouts
    }

    pub fn into_ctx(self) -> Ctx {
        let ctx = self.ctx;
        unsafe {
            let d = &ctx.device;
            let _ = d.device_wait_idle();
            for p in [self.p_atrous, self.p_composite, self.p_shadow, self.p_shadow_alpha, self.p_gbuffer, self.p_inject, self.p_integrate, self.p_lighting, self.p_scatter, self.p_water, self.p_reflect, self.p_live, self.p_tonemap, self.p_skybake, self.p_delta, self.p_relight, self.p_filter, self.p_fcopy] {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            for l in self.set_layouts {
                d.destroy_descriptor_set_layout(l, None);
            }
            for s in self.samplers {
                d.destroy_sampler(s, None);
            }
            for v in self.shadow2d_views.iter().chain(self.cube_views.iter()) {
                d.destroy_image_view(*v, None);
            }
            d.destroy_fence(self.fence, None);
            d.free_command_buffers(ctx.pool, &[self.cmd]);
        }
        let t = self.targets;
        let [v0, v1] = self.vols;
        for img in self
            .textures
            .into_iter()
            .chain([self.lm_full, self.lm_ind, self.shadow2d, self.cube, v0, v1, self.integrated, t.albedo, t.normal, t.lmuv, t.depth, t.hdr, t.hdr_copy, t.scatter, t.refl, t.refl_depth])
        {
            ctx.destroy_image(img);
        }
        self.accel.destroy(&ctx);
        ctx.destroy_image(self.live);
        ctx.destroy_image(self.live2);
        ctx.destroy_image(self.lstate);
        ctx.destroy_image(self.lmask);
        ctx.destroy_image(self.lrest);
        ctx.destroy_image(self.ldelta);
        ctx.destroy_image(self.lidx);
        ctx.destroy_image(self.skyvis);
        let [r0, r1] = self.res;
        let [d0, d1, d2, d3, d4] = self.den;
        let [f0, f1] = self.face_bufs;
        for b in [f0, f1, d0, d1, d2, d3, d4, self.vbuf, self.ibuf, self.frame_buf, self.light_buf, self.mat_buf, self.luxel_buf, self.tri_buf, self.budget_buf, self.obj_buf, r0, r1] {
            ctx.destroy_buffer(b);
        }
        ctx
    }
}
