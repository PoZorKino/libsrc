use anyhow::{anyhow, Context, Result};
use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc};
use gpu_allocator::MemoryLocation;
use raw_window_handle::RawDisplayHandle;
use std::cell::RefCell;
use std::ffi::{c_char, CStr};
use std::mem::ManuallyDrop;

pub struct Ctx {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub qfam: u32,
    pub allocator: ManuallyDrop<RefCell<Allocator>>,
    pub pool: vk::CommandPool,
    pub surface_i: Option<ash::khr::surface::Instance>,
    pub swap_d: Option<ash::khr::swapchain::Device>,
    pub accel: Option<ash::khr::acceleration_structure::Device>,
    pub props: vk::PhysicalDeviceProperties,
}

pub struct Buffer {
    pub buf: vk::Buffer,
    pub alloc: Option<Allocation>,
    pub size: u64,
}

impl Buffer {
    pub fn ptr(&self) -> *mut u8 {
        self.alloc.as_ref().unwrap().mapped_ptr().unwrap().as_ptr() as *mut u8
    }
    pub fn write<T: bytemuck::Pod>(&self, offset: usize, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        assert!(offset + bytes.len() <= self.size as usize);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr().add(offset), bytes.len()) }
    }
}

pub struct Image {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub alloc: Option<Allocation>,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub aspect: vk::ImageAspectFlags,
}

#[derive(Clone, Copy)]
pub struct ImageDesc {
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub usage: vk::ImageUsageFlags,
    pub view_type: vk::ImageViewType,
    pub cube: bool,
}

impl ImageDesc {
    pub fn d2(format: vk::Format, w: u32, h: u32, usage: vk::ImageUsageFlags) -> Self {
        ImageDesc {
            format,
            extent: vk::Extent3D { width: w, height: h, depth: 1 },
            mips: 1,
            layers: 1,
            usage,
            view_type: vk::ImageViewType::TYPE_2D,
            cube: false,
        }
    }
}

pub fn is_depth(f: vk::Format) -> bool {
    matches!(f, vk::Format::D32_SFLOAT | vk::Format::D16_UNORM | vk::Format::D24_UNORM_S8_UINT)
}

impl Ctx {
    pub fn new(display: Option<RawDisplayHandle>) -> Result<Ctx> {
        unsafe {
            let entry = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"srcrender")
                .engine_name(c"srcrender")
                .api_version(vk::API_VERSION_1_3);
            let mut exts: Vec<*const c_char> = Vec::new();
            if let Some(d) = display {
                exts.extend_from_slice(ash_window::enumerate_required_extensions(d)?);
            }
            let mut layers: Vec<*const c_char> = Vec::new();
            let want_validation = std::env::var("SRCRENDER_VALIDATION").is_ok();
            if want_validation {
                let avail = entry.enumerate_instance_layer_properties()?;
                let name = c"VK_LAYER_KHRONOS_validation";
                if avail.iter().any(|l| CStr::from_ptr(l.layer_name.as_ptr()) == name) {
                    layers.push(name.as_ptr());
                    eprintln!("validation on");
                } else {
                    eprintln!("validation layer not installed");
                }
            }
            let ici = vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_extension_names(&exts)
                .enabled_layer_names(&layers);
            let instance = entry.create_instance(&ici, None)?;

            let pdevs = instance.enumerate_physical_devices()?;
            let pdev = *pdevs
                .iter()
                .max_by_key(|&&p| {
                    let pr = instance.get_physical_device_properties(p);
                    match pr.device_type {
                        vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                        vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                        _ => 1,
                    }
                })
                .ok_or_else(|| anyhow!("no vulkan device"))?;
            let props = instance.get_physical_device_properties(pdev);
            eprintln!("gpu: {:?}", CStr::from_ptr(props.device_name.as_ptr()));

            let qprops = instance.get_physical_device_queue_family_properties(pdev);
            let qfam = qprops
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
                .ok_or_else(|| anyhow!("no graphics queue"))? as u32;

            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
            let mut dev_exts: Vec<*const c_char> = Vec::new();
            if display.is_some() {
                dev_exts.push(ash::khr::swapchain::NAME.as_ptr());
            }
            let avail_exts = instance.enumerate_device_extension_properties(pdev)?;
            let has = |n: &CStr| avail_exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
            let rt = has(ash::khr::acceleration_structure::NAME) && has(ash::khr::ray_query::NAME) && has(ash::khr::deferred_host_operations::NAME);
            if rt {
                dev_exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
                dev_exts.push(ash::khr::ray_query::NAME.as_ptr());
                dev_exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
            }
            eprintln!("ray tracing: {}", if rt { "on" } else { "not supported" });
            let feats = vk::PhysicalDeviceFeatures::default()
                .image_cube_array(true)
                .sampler_anisotropy(true)
                .depth_clamp(true)
                .depth_bias_clamp(true)
                .shader_sampled_image_array_dynamic_indexing(true)
                .shader_storage_image_write_without_format(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .runtime_descriptor_array(true)
                .descriptor_binding_partially_bound(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .descriptor_binding_variable_descriptor_count(true)
                .buffer_device_address(rt);
            let mut fas = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
            let mut frq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&dev_exts)
                .enabled_features(&feats)
                .push_next(&mut f12)
                .push_next(&mut f13);
            let dci = if rt { dci.push_next(&mut fas).push_next(&mut frq) } else { dci };
            let device = instance.create_device(pdev, &dci, None)?;
            let queue = device.get_device_queue(qfam, 0);

            let allocator = Allocator::new(&AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device: pdev,
                debug_settings: Default::default(),
                buffer_device_address: rt,
                allocation_sizes: Default::default(),
            })?;
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let surface_i = display.map(|_| ash::khr::surface::Instance::new(&entry, &instance));
            let swap_d = display.map(|_| ash::khr::swapchain::Device::new(&instance, &device));
            let accel = if rt { Some(ash::khr::acceleration_structure::Device::new(&instance, &device)) } else { None };
            Ok(Ctx {
                entry,
                instance,
                pdev,
                device,
                queue,
                qfam,
                allocator: ManuallyDrop::new(RefCell::new(allocator)),
                pool,
                surface_i,
                swap_d,
                accel,
                props,
            })
        }
    }

    pub fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, loc: MemoryLocation, name: &str) -> Result<Buffer> {
        unsafe {
            let size = size.max(16);
            let buf = self.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let alloc = self.allocator.borrow_mut().allocate(&AllocationCreateDesc {
                name,
                requirements: req,
                location: loc,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .with_context(|| format!("buffer {} ({} MB)", name, req.size >> 20))?;
            self.device.bind_buffer_memory(buf, alloc.memory(), alloc.offset())?;
            Ok(Buffer { buf, alloc: Some(alloc), size })
        }
    }

    pub fn upload_buffer(&self, data: &[u8], usage: vk::BufferUsageFlags, name: &str) -> Result<Buffer> {
        let staging = self.buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, MemoryLocation::CpuToGpu, "staging")?;
        staging.write(0, data);
        let dst = self.buffer(data.len() as u64, usage | vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuOnly, name)?;
        self.one_time(|cmd| unsafe {
            self.device.cmd_copy_buffer(
                cmd,
                staging.buf,
                dst.buf,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: data.len() as u64 }],
            );
        })?;
        self.destroy_buffer(staging);
        Ok(dst)
    }

    pub fn address(&self, b: &Buffer) -> u64 {
        unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buf)) }
    }

    pub fn destroy_buffer(&self, mut b: Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buf, None);
        }
        if let Some(a) = b.alloc.take() {
            let _ = self.allocator.borrow_mut().free(a);
        }
    }

    pub fn image(&self, d: &ImageDesc, name: &str) -> Result<Image> {
        unsafe {
            let ty = if d.extent.depth > 1 { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D };
            let mut flags = vk::ImageCreateFlags::empty();
            if d.cube {
                flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
            }
            let ici = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(ty)
                .format(d.format)
                .extent(d.extent)
                .mip_levels(d.mips)
                .array_layers(d.layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(d.usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = self.device.create_image(&ici, None)?;
            let req = self.device.get_image_memory_requirements(image);
            let alloc = self.allocator.borrow_mut().allocate(&AllocationCreateDesc {
                name,
                requirements: req,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .with_context(|| format!("image {} ({} MB)", name, req.size >> 20))?;
            self.device.bind_image_memory(image, alloc.memory(), alloc.offset())?;
            let aspect = if is_depth(d.format) { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            let mut img = Image {
                image,
                view: vk::ImageView::null(),
                alloc: Some(alloc),
                format: d.format,
                extent: d.extent,
                mips: d.mips,
                layers: d.layers,
                aspect,
            };
            img.view = self.view(&img, d.view_type, 0, d.layers)?;
            Ok(img)
        }
    }

    pub fn view(&self, img: &Image, ty: vk::ImageViewType, base_layer: u32, layers: u32) -> Result<vk::ImageView> {
        unsafe {
            Ok(self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img.image)
                    .view_type(ty)
                    .format(img.format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: img.aspect,
                        base_mip_level: 0,
                        level_count: img.mips,
                        base_array_layer: base_layer,
                        layer_count: layers,
                    }),
                None,
            )?)
        }
    }

    pub fn destroy_image(&self, mut img: Image) {
        unsafe {
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.image, None);
        }
        if let Some(a) = img.alloc.take() {
            let _ = self.allocator.borrow_mut().free(a);
        }
    }

    pub fn one_time(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        unsafe {
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            f(cmd);
            self.device.end_command_buffer(cmd)?;
            let cmds = [cmd];
            self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            self.device.free_command_buffers(self.pool, &cmds);
            Ok(())
        }
    }

    pub fn barrier(
        &self,
        cmd: vk::CommandBuffer,
        img: vk::Image,
        aspect: vk::ImageAspectFlags,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
        base_layer: u32,
        layers: u32,
    ) {
        let b = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: base_layer,
                layer_count: layers,
            })];
        unsafe {
            self.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
        }
    }

    pub fn img_barrier(&self, cmd: vk::CommandBuffer, img: &Image, old: vk::ImageLayout, new: vk::ImageLayout) {
        self.barrier(cmd, img.image, img.aspect, old, new, 0, vk::REMAINING_ARRAY_LAYERS);
    }

    pub fn memory_barrier(&self, cmd: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
        }
    }

    pub fn upload_images(&self, items: &[(&Image, Vec<&[u8]>)]) -> Result<()> {
        let mut total = 0usize;
        for (_, mips) in items {
            for m in mips {
                total = (total + 15) & !15;
                total += m.len();
            }
        }
        let staging = self.buffer(total as u64, vk::BufferUsageFlags::TRANSFER_SRC, MemoryLocation::CpuToGpu, "tex staging")?;
        let mut regions: Vec<Vec<vk::BufferImageCopy>> = Vec::new();
        let mut off = 0usize;
        for (img, mips) in items {
            let mut r = Vec::new();
            for (mi, m) in mips.iter().enumerate() {
                off = (off + 15) & !15;
                staging.write(off, m);
                r.push(vk::BufferImageCopy {
                    buffer_offset: off as u64,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mi as u32,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D {
                        width: (img.extent.width >> mi).max(1),
                        height: (img.extent.height >> mi).max(1),
                        depth: (img.extent.depth >> mi).max(1),
                    },
                });
                off += m.len();
            }
            regions.push(r);
        }
        self.one_time(|cmd| unsafe {
            for ((img, _), r) in items.iter().zip(regions.iter()) {
                self.img_barrier(cmd, img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                self.device.cmd_copy_buffer_to_image(cmd, staging.buf, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, r);
                self.img_barrier(cmd, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL);
            }
        })?;
        self.destroy_buffer(staging);
        Ok(())
    }

    pub fn shader(&self, bytes: &[u8]) -> Result<vk::ShaderModule> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
        unsafe { Ok(self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?) }
    }
}
