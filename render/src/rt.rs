use crate::vkctx::{Buffer, Ctx};
use anyhow::{anyhow, Result};
use ash::vk;
use gpu_allocator::MemoryLocation;

pub struct Accel {
    pub blas: vk::AccelerationStructureKHR,
    pub tlas: vk::AccelerationStructureKHR,
    bufs: Vec<Buffer>,
}

fn build(
    ctx: &Ctx,
    ty: vk::AccelerationStructureTypeKHR,
    geom: vk::AccelerationStructureGeometryKHR,
    prims: u32,
    keep: &mut Vec<Buffer>,
) -> Result<vk::AccelerationStructureKHR> {
    let al = ctx.accel.as_ref().ok_or_else(|| anyhow!("no ray tracing"))?;
    let geoms = [geom];
    let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(ty)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geoms);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe { al.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[prims], &mut sizes) };
    let store = ctx.buffer(
        sizes.acceleration_structure_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        MemoryLocation::GpuOnly,
        "as",
    )?;
    let accel = unsafe {
        al.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default().buffer(store.buf).size(sizes.acceleration_structure_size).ty(ty),
            None,
        )?
    };
    let scratch = ctx.buffer(
        sizes.build_scratch_size + 256,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        MemoryLocation::GpuOnly,
        "as scratch",
    )?;
    let saddr = (ctx.address(&scratch) + 255) & !255;
    info = info.dst_acceleration_structure(accel).scratch_data(vk::DeviceOrHostAddressKHR { device_address: saddr });
    let range = [vk::AccelerationStructureBuildRangeInfoKHR { primitive_count: prims, primitive_offset: 0, first_vertex: 0, transform_offset: 0 }];
    ctx.one_time(|cmd| unsafe {
        al.cmd_build_acceleration_structures(cmd, &[info], &[&range]);
    })?;
    ctx.destroy_buffer(scratch);
    keep.push(store);
    Ok(accel)
}

impl Accel {
    pub fn new(ctx: &Ctx, positions: &[[f32; 3]], indices: &[u32]) -> Result<Accel> {
        let al = ctx.accel.as_ref().ok_or_else(|| anyhow!("no ray tracing"))?;
        let t = std::time::Instant::now();
        let mut bufs = Vec::new();
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let pos: Vec<[f32; 3]> = if positions.is_empty() { vec![[0.0; 3]; 3] } else { positions.to_vec() };
        let idx: Vec<u32> = if indices.is_empty() { vec![0, 1, 2] } else { indices.to_vec() };
        let vb = ctx.upload_buffer(bytemuck::cast_slice(&pos), input, "rt pos")?;
        let ib = ctx.upload_buffer(bytemuck::cast_slice(&idx), input, "rt idx")?;
        let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: ctx.address(&vb) })
            .vertex_stride(12)
            .max_vertex(pos.len() as u32 - 1)
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: ctx.address(&ib) });
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri });
        let blas = build(ctx, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, geom, idx.len() as u32 / 3, &mut bufs)?;
        bufs.push(vb);
        bufs.push(ib);
        let blas_addr = unsafe {
            al.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(blas))
        };
        let inst = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas_addr },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(&inst as *const _ as *const u8, std::mem::size_of::<vk::AccelerationStructureInstanceKHR>())
        };
        let instb = ctx.upload_buffer(bytes, input, "rt inst")?;
        let ig = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: ctx.address(&instb) }),
            });
        let tlas = build(ctx, vk::AccelerationStructureTypeKHR::TOP_LEVEL, ig, 1, &mut bufs)?;
        bufs.push(instb);
        eprintln!("rt: {} tris in blas, built in {:.2}s", idx.len() / 3, t.elapsed().as_secs_f32());
        Ok(Accel { blas, tlas, bufs })
    }

    pub fn destroy(self, ctx: &Ctx) {
        if let Some(al) = ctx.accel.as_ref() {
            unsafe {
                al.destroy_acceleration_structure(self.tlas, None);
                al.destroy_acceleration_structure(self.blas, None);
            }
        }
        for b in self.bufs {
            ctx.destroy_buffer(b);
        }
    }
}
