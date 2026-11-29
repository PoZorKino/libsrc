use crate::vkctx::{Buffer, Ctx, Image, ImageDesc};
use anyhow::Result;
use ash::vk;
use egui::epaint::{ImageData, Primitive};
use egui::{ClippedPrimitive, TextureId, TexturesDelta};
use gpu_allocator::MemoryLocation;
use std::collections::HashMap;

struct Tex {
    image: Image,
    set: vk::DescriptorSet,
}

pub struct Painter {
    device: ash::Device,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    textures: HashMap<TextureId, Tex>,
    vbuf: Option<Buffer>,
    ibuf: Option<Buffer>,
    garbage: Vec<Tex>,
}

fn pixels(img: &ImageData) -> (usize, usize, Vec<u8>) {
    match img {
        ImageData::Color(c) => (c.size[0], c.size[1], c.pixels.iter().flat_map(|p| p.to_array()).collect()),
        ImageData::Font(f) => (f.size[0], f.size[1], f.srgba_pixels(None).flat_map(|p| p.to_array()).collect()),
    }
}

impl Painter {
    pub fn new(ctx: &Ctx, format: vk::Format) -> Result<Painter> {
        unsafe {
            let d = &ctx.device;
            let empty = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)?;
            let b = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let set_layout = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b), None)?;
            let sets = [empty, empty, set_layout];
            let all = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
            let pcr = [vk::PushConstantRange { stage_flags: all, offset: 0, size: 128 }];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pcr), None)?;
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 256 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 256 },
            ];
            let pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(256)
                    .pool_sizes(&sizes),
                None,
            )?;
            let sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            let m = ctx.shader(include_bytes!(concat!(env!("OUT_DIR"), "/egui.spv")))?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(m).name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(m).name(c"fs"),
            ];
            let binds = [vk::VertexInputBindingDescription { binding: 0, stride: 20, input_rate: vk::VertexInputRate::VERTEX }];
            let attrs = [
                vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 8 },
                vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R8G8B8A8_UNORM, offset: 16 },
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&binds).vertex_attribute_descriptions(&attrs);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default();
            let blend = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let fmts = [format];
            let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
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
            let pipeline = d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1)?[0];
            d.destroy_shader_module(m, None);
            Ok(Painter {
                device: d.clone(),
                set_layout,
                layout,
                pipeline,
                pool,
                sampler,
                textures: HashMap::new(),
                vbuf: None,
                ibuf: None,
                garbage: Vec::new(),
            })
        }
    }

    pub fn update(&mut self, ctx: &Ctx, delta: &TexturesDelta, prims: &[ClippedPrimitive]) -> Result<()> {
        for t in self.garbage.drain(..) {
            unsafe {
                let _ = self.device.free_descriptor_sets(self.pool, &[t.set]);
            }
            ctx.destroy_image(t.image);
        }
        for (id, d) in &delta.set {
            let (w, h, px) = pixels(&d.image);
            if let (Some(pos), Some(t)) = (d.pos, self.textures.get(id)) {
                let staging = ctx.buffer(px.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, MemoryLocation::CpuToGpu, "ui up")?;
                staging.write(0, &px);
                ctx.one_time(|cmd| unsafe {
                    ctx.img_barrier(cmd, &t.image, vk::ImageLayout::READ_ONLY_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                    self.device.cmd_copy_buffer_to_image(
                        cmd,
                        staging.buf,
                        t.image.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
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
                            image_offset: vk::Offset3D { x: pos[0] as i32, y: pos[1] as i32, z: 0 },
                            image_extent: vk::Extent3D { width: w as u32, height: h as u32, depth: 1 },
                        }],
                    );
                    ctx.img_barrier(cmd, &t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL);
                })?;
                ctx.destroy_buffer(staging);
                continue;
            }
            let image = ctx.image(
                &ImageDesc::d2(vk::Format::R8G8B8A8_SRGB, w as u32, h as u32, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
                "ui tex",
            )?;
            ctx.upload_images(&[(&image, vec![px.as_slice()])])?;
            let set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&[self.set_layout]),
                )?[0]
            };
            let ii = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: image.view, image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL }];
            let si = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
            unsafe {
                self.device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ii),
                        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&si),
                    ],
                    &[],
                );
            }
            if let Some(old) = self.textures.insert(*id, Tex { image, set }) {
                self.garbage.push(old);
            }
        }
        for id in &delta.free {
            if let Some(t) = self.textures.remove(id) {
                self.garbage.push(t);
            }
        }
        let mut vsize = 0usize;
        let mut isize = 0usize;
        for p in prims {
            if let Primitive::Mesh(m) = &p.primitive {
                vsize += m.vertices.len() * 20;
                isize += m.indices.len() * 4;
            }
        }
        let grow = |b: &mut Option<Buffer>, need: usize, usage: vk::BufferUsageFlags| -> Result<()> {
            if b.as_ref().map(|b| (b.size as usize) < need).unwrap_or(true) {
                if let Some(old) = b.take() {
                    ctx.destroy_buffer(old);
                }
                *b = Some(ctx.buffer((need.max(65536) * 2) as u64, usage, MemoryLocation::CpuToGpu, "ui buf")?);
            }
            Ok(())
        };
        grow(&mut self.vbuf, vsize, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        grow(&mut self.ibuf, isize, vk::BufferUsageFlags::INDEX_BUFFER)?;
        let (vb, ib) = (self.vbuf.as_ref().unwrap(), self.ibuf.as_ref().unwrap());
        let (mut vo, mut io) = (0usize, 0usize);
        for p in prims {
            if let Primitive::Mesh(m) = &p.primitive {
                vb.write(vo, bytemuck::cast_slice::<_, u8>(&m.vertices));
                ib.write(io, &m.indices);
                vo += m.vertices.len() * 20;
                io += m.indices.len() * 4;
            }
        }
        Ok(())
    }

    pub fn record(&self, cmd: vk::CommandBuffer, prims: &[ClippedPrimitive], ppp: f32, w: u32, h: u32) {
        let (Some(vb), Some(ib)) = (&self.vbuf, &self.ibuf) else { return };
        let d = &self.device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]);
            let pc = [w as f32 / ppp, h as f32 / ppp, 0.0, 0.0];
            d.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&pc),
            );
            d.cmd_bind_vertex_buffers(cmd, 0, &[vb.buf], &[0]);
            d.cmd_bind_index_buffer(cmd, ib.buf, 0, vk::IndexType::UINT32);
            let (mut vo, mut io) = (0u32, 0u32);
            for p in prims {
                let Primitive::Mesh(m) = &p.primitive else { continue };
                let n_v = m.vertices.len() as u32;
                let n_i = m.indices.len() as u32;
                if let Some(t) = self.textures.get(&m.texture_id) {
                    let r = p.clip_rect;
                    let x0 = (r.min.x * ppp).round().clamp(0.0, w as f32) as i32;
                    let y0 = (r.min.y * ppp).round().clamp(0.0, h as f32) as i32;
                    let x1 = (r.max.x * ppp).round().clamp(0.0, w as f32) as i32;
                    let y1 = (r.max.y * ppp).round().clamp(0.0, h as f32) as i32;
                    if x1 > x0 && y1 > y0 {
                        d.cmd_set_scissor(
                            cmd,
                            0,
                            &[vk::Rect2D { offset: vk::Offset2D { x: x0, y: y0 }, extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 } }],
                        );
                        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 2, &[t.set], &[]);
                        d.cmd_draw_indexed(cmd, n_i, 1, io, vo as i32, 0);
                    }
                }
                vo += n_v;
                io += n_i;
            }
        }
    }
}
