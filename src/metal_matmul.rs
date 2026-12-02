use crate::weights::Weights;
use metal::*;
use std::ffi::c_void;
use std::mem;

const THREADS_PER_ROW: u64 = 256;
const SIMD_WIDTH: u64 = 32;
const SIMD_GROUPS_PER_THREADGROUP: u64 = THREADS_PER_ROW / SIMD_WIDTH;
const INPUT_TILE_ELEMENTS: u64 = 4096;

fn shader_source() -> String {
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;

constant uint THREADS_PER_ROW = {threads_per_row};
constant uint SIMD_WIDTH = {simd_width};
constant uint INPUT_TILE_ELEMENTS = {input_tile_elements};
constant uint SIMD_GROUPS_PER_ROW = THREADS_PER_ROW / SIMD_WIDTH;

static inline float4 load_float4(device const float* values, uint offset) {{
    packed_float4 packed = *(reinterpret_cast<device const packed_float4*>(values + offset));
    return float4(packed);
}}

static inline char4 load_char4(device const char* values, uint offset) {{
    packed_char4 packed = *(reinterpret_cast<device const packed_char4*>(values + offset));
    return char4(packed);
}}

static inline float bf16_to_f32(ushort value) {{
    return as_type<float>(uint(value) << 16);
}}

kernel void matmul_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_features [[buffer(3)]],
    constant uint& out_features [[buffer(4)]],
    threadgroup float* shared_input [[threadgroup(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{{
    uint row = gid.y;
    if (row >= out_features) return;
    uint input_row = gid.z;

    uint local_id = tid.x;
    uint input_start = input_row * in_features;
    uint row_start = row * in_features;
    threadgroup float partial_sums[SIMD_GROUPS_PER_ROW];

    float sum = 0.0;

    for (uint tile_base = 0; tile_base < in_features; tile_base += INPUT_TILE_ELEMENTS) {{
        uint tile_len = min(INPUT_TILE_ELEMENTS, in_features - tile_base);
        uint vec4_count = tile_len / 4;

        for (uint vec4_index = local_id; vec4_index < vec4_count; vec4_index += THREADS_PER_ROW) {{
            uint offset = vec4_index * 4;
            float4 input_vec = load_float4(input + input_start + tile_base, offset);
            shared_input[offset] = input_vec.x;
            shared_input[offset + 1] = input_vec.y;
            shared_input[offset + 2] = input_vec.z;
            shared_input[offset + 3] = input_vec.w;
        }}

        for (uint offset = vec4_count * 4 + local_id; offset < tile_len; offset += THREADS_PER_ROW) {{
            shared_input[offset] = input[input_start + tile_base + offset];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint row_tile_start = row_start + tile_base;
        for (uint vec4_index = local_id; vec4_index < vec4_count; vec4_index += THREADS_PER_ROW) {{
            uint offset = vec4_index * 4;
            float4 input_vec = float4(
                shared_input[offset],
                shared_input[offset + 1],
                shared_input[offset + 2],
                shared_input[offset + 3]
            );
            float4 weight_vec = load_float4(weight + row_tile_start, offset);
            sum += dot(input_vec, weight_vec);
        }}

        for (uint offset = vec4_count * 4 + local_id; offset < tile_len; offset += THREADS_PER_ROW) {{
            sum += shared_input[offset] * weight[row_tile_start + offset];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    sum = simd_sum(sum);

    if (simd_lane == 0) {{
        partial_sums[simd_group] = sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (local_id == 0) {{
        float total = 0.0;
        for (uint i = 0; i < SIMD_GROUPS_PER_ROW; i++) {{
            total += partial_sums[i];
        }}
        output[input_row * out_features + row] = total;
    }}
}}

kernel void matmul_bf16(
    device const float* input [[buffer(0)]],
    device const ushort* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_features [[buffer(3)]],
    constant uint& out_features [[buffer(4)]],
    threadgroup float* shared_input [[threadgroup(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{{
    uint row = gid.y;
    if (row >= out_features) return;
    uint input_row = gid.z;

    uint local_id = tid.x;
    uint input_start = input_row * in_features;
    uint row_start = row * in_features;
    threadgroup float partial_sums[SIMD_GROUPS_PER_ROW];

    float sum = 0.0;

    for (uint tile_base = 0; tile_base < in_features; tile_base += INPUT_TILE_ELEMENTS) {{
        uint tile_len = min(INPUT_TILE_ELEMENTS, in_features - tile_base);
        uint vec4_count = tile_len / 4;

        for (uint vec4_index = local_id; vec4_index < vec4_count; vec4_index += THREADS_PER_ROW) {{
            uint offset = vec4_index * 4;
            float4 input_vec = load_float4(input + input_start + tile_base, offset);
            shared_input[offset] = input_vec.x;
            shared_input[offset + 1] = input_vec.y;
            shared_input[offset + 2] = input_vec.z;
            shared_input[offset + 3] = input_vec.w;
        }}

        for (uint offset = vec4_count * 4 + local_id; offset < tile_len; offset += THREADS_PER_ROW) {{
            shared_input[offset] = input[input_start + tile_base + offset];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint row_tile_start = row_start + tile_base;
        for (uint vec4_index = local_id; vec4_index < vec4_count; vec4_index += THREADS_PER_ROW) {{
            uint offset = vec4_index * 4;
            float4 input_vec = float4(
                shared_input[offset],
                shared_input[offset + 1],
                shared_input[offset + 2],
                shared_input[offset + 3]
            );
            uint w_offset = row_tile_start + offset;
            float4 weight_vec = float4(
                bf16_to_f32(weight[w_offset]),
                bf16_to_f32(weight[w_offset + 1]),
                bf16_to_f32(weight[w_offset + 2]),
                bf16_to_f32(weight[w_offset + 3])
            );
            sum += dot(input_vec, weight_vec);
        }}

        for (uint offset = vec4_count * 4 + local_id; offset < tile_len; offset += THREADS_PER_ROW) {{
            sum += shared_input[offset] * bf16_to_f32(weight[row_tile_start + offset]);
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    sum = simd_sum(sum);

    if (simd_lane == 0) {{
        partial_sums[simd_group] = sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (local_id == 0) {{
        float total = 0.0;
        for (uint i = 0; i < SIMD_GROUPS_PER_ROW; i++) {{
            total += partial_sums[i];
        }}
        output[input_row * out_features + row] = total;
    }}
}}

kernel void matmul_q8(
    device const float* input [[buffer(0)]],
    device const char* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_features [[buffer(3)]],
    constant uint& out_features [[buffer(4)]],
    device const float* scales [[buffer(5)]],
    constant uint& block_size [[buffer(6)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{{
    uint row = gid.y * SIMD_GROUPS_PER_ROW + simd_group;
    if (row >= out_features) return;
    uint input_row = gid.z;

    uint blocks_per_row = in_features / block_size;
    uint input_start = input_row * in_features;
    uint row_start = row * in_features;
    uint row_block_start = row * blocks_per_row;

    float sum = 0.0;

    if (blocks_per_row == 1) {{
        uint vec4_count = in_features / 4;
        for (uint v = simd_lane; v < vec4_count; v += SIMD_WIDTH) {{
            uint o = v * 4;
            float4 in_vec = load_float4(input + input_start, o);
            char4 w = load_char4(weight, row_start + o);
            sum += dot(in_vec, float4(w));
        }}
        for (uint o = vec4_count * 4 + simd_lane; o < in_features; o += SIMD_WIDTH) {{
            sum += input[input_start + o] * (float)(weight[row_start + o]);
        }}
        sum *= scales[row_block_start];
    }} else {{
        uint lane_block = simd_lane / 4;
        uint lane_off = (simd_lane % 4) * 8;
        uint blocks_per_iter = SIMD_WIDTH / 4;
        for (uint ib = lane_block; ib < blocks_per_row; ib += blocks_per_iter) {{
            float scale = scales[row_block_start + ib];
            uint base = ib * block_size + lane_off;
            float4 in0 = load_float4(input + input_start + base, 0);
            char4 w0 = load_char4(weight, row_start + base);
            float4 in1 = load_float4(input + input_start + base, 4);
            char4 w1 = load_char4(weight, row_start + base + 4);
            sum += (dot(in0, float4(w0)) + dot(in1, float4(w1))) * scale;
        }}
    }}

    sum = simd_sum(sum);

    if (simd_lane == 0) {{
        output[input_row * out_features + row] = sum;
    }}
}}
"#,
        threads_per_row = THREADS_PER_ROW,
        simd_width = SIMD_WIDTH,
        input_tile_elements = INPUT_TILE_ELEMENTS,
    ) + Q8_ROWS_SOURCE
}

/// Q8_0 product for several input rows (prefill), appended to the mat-vec source.
const Q8_ROWS_SOURCE: &str = r#"
// Same lane split and summation order as matmul_q8 (block_size 32, more than one block per
// row), so every output is computed exactly as matmul_q8 computes it. Each SIMD group owns
// WEIGHT_ROWS_PER_SIMD weight rows and up to INPUT_ROWS_PER_GROUP input rows: a weight value
// is loaded once per INPUT_ROWS_PER_GROUP input rows, and an input value once per
// WEIGHT_ROWS_PER_SIMD weight rows, instead of once per output.
constant uint WEIGHT_ROWS_PER_SIMD = 2;
constant uint INPUT_ROWS_PER_GROUP = 8;

kernel void matmul_q8_rows(
    device const float* input [[buffer(0)]],
    device const char* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_features [[buffer(3)]],
    constant uint& out_features [[buffer(4)]],
    device const float* scales [[buffer(5)]],
    constant uint& num_rows [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (gid.y * SIMD_GROUPS_PER_ROW + simd_group) * WEIGHT_ROWS_PER_SIMD;
    if (row0 >= out_features) return;
    uint weight_rows = min(WEIGHT_ROWS_PER_SIMD, out_features - row0);
    uint first = gid.z * INPUT_ROWS_PER_GROUP;
    uint input_rows = min(INPUT_ROWS_PER_GROUP, num_rows - first);
    uint blocks_per_row = in_features / 32;

    float sums[WEIGHT_ROWS_PER_SIMD][INPUT_ROWS_PER_GROUP];
    for (uint w = 0; w < WEIGHT_ROWS_PER_SIMD; ++w) {
        for (uint r = 0; r < INPUT_ROWS_PER_GROUP; ++r) {
            sums[w][r] = 0.0;
        }
    }
    uint lane_block = simd_lane / 4;
    uint lane_off = (simd_lane % 4) * 8;
    uint blocks_per_iter = SIMD_WIDTH / 4;
    for (uint ib = lane_block; ib < blocks_per_row; ib += blocks_per_iter) {
        uint base = ib * 32 + lane_off;
        float4 w0[WEIGHT_ROWS_PER_SIMD];
        float4 w1[WEIGHT_ROWS_PER_SIMD];
        float scale[WEIGHT_ROWS_PER_SIMD];
        for (uint w = 0; w < WEIGHT_ROWS_PER_SIMD; ++w) {
            uint row = row0 + min(w, weight_rows - 1);
            scale[w] = scales[row * blocks_per_row + ib];
            w0[w] = float4(load_char4(weight, row * in_features + base));
            w1[w] = float4(load_char4(weight, row * in_features + base + 4));
        }
        for (uint r = 0; r < INPUT_ROWS_PER_GROUP; ++r) {
            if (r < input_rows) {
                uint input_start = (first + r) * in_features;
                float4 in0 = load_float4(input + input_start + base, 0);
                float4 in1 = load_float4(input + input_start + base, 4);
                for (uint w = 0; w < WEIGHT_ROWS_PER_SIMD; ++w) {
                    sums[w][r] += (dot(in0, w0[w]) + dot(in1, w1[w])) * scale[w];
                }
            }
        }
    }

    for (uint w = 0; w < weight_rows; ++w) {
        for (uint r = 0; r < input_rows; ++r) {
            float sum = simd_sum(sums[w][r]);
            if (simd_lane == 0) {
                output[(first + r) * out_features + row0 + w] = sum;
            }
        }
    }
}
"#;
/// matmul_q8_rows tile; must match WEIGHT_ROWS_PER_SIMD and INPUT_ROWS_PER_GROUP in the shader.
const Q8_WEIGHT_ROWS_PER_SIMD: u64 = 2;
const Q8_INPUT_ROWS_PER_GROUP: u64 = 8;

#[derive(Clone, Copy)]
struct MatmulShape {
    out_features: usize,
    in_features: usize,
}

#[derive(Clone, Copy)]
enum KernelKind<'a> {
    Dense,
    Q8 {
        scales: &'a BufferRef,
        block_size: u32,
    },
}

pub struct MetalMatmul {
    device: Device,
    command_queue: CommandQueue,
    pipeline_f32: ComputePipelineState,
    pipeline_bf16: ComputePipelineState,
    pipeline_q8: ComputePipelineState,
    pipeline_q8_rows: ComputePipelineState,
}

impl MetalMatmul {
    pub fn new() -> Option<Self> {
        let device = Device::system_default()?;
        let command_queue = device.new_command_queue();
        let shader_source = shader_source();
        let library = device
            .new_library_with_source(&shader_source, &CompileOptions::new())
            .ok()?;
        let function_f32 = library.get_function("matmul_f32", None).ok()?;
        let pipeline_f32 = device
            .new_compute_pipeline_state_with_function(&function_f32)
            .ok()?;
        let function_bf16 = library.get_function("matmul_bf16", None).ok()?;
        let pipeline_bf16 = device
            .new_compute_pipeline_state_with_function(&function_bf16)
            .ok()?;
        let function_q8 = library.get_function("matmul_q8", None).ok()?;
        let pipeline_q8 = device
            .new_compute_pipeline_state_with_function(&function_q8)
            .ok()?;
        if pipeline_q8.thread_execution_width() != SIMD_WIDTH {
            return None;
        }
        let function_q8_rows = library.get_function("matmul_q8_rows", None).ok()?;
        let pipeline_q8_rows = device
            .new_compute_pipeline_state_with_function(&function_q8_rows)
            .ok()?;

        Some(Self {
            device,
            command_queue,
            pipeline_f32,
            pipeline_bf16,
            pipeline_q8,
            pipeline_q8_rows,
        })
    }

    pub fn device(&self) -> &DeviceRef {
        &self.device
    }

    pub fn command_queue(&self) -> &CommandQueueRef {
        &self.command_queue
    }

    /// Allocate shared activation storage. The caller synchronizes CPU access with GPU work.
    pub fn create_scratch_buffer(&self, num_elements: usize) -> Buffer {
        self.device.new_buffer(
            num_elements.checked_mul(mem::size_of::<f32>()).unwrap() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    pub fn matmul(
        &self,
        input: &[f32],
        weight: &[f32],
        out_features: usize,
        in_features: usize,
    ) -> Vec<f32> {
        assert_eq!(weight.len(), out_features * in_features);

        if out_features == 0 {
            return Vec::new();
        }

        let weight_buf = self.create_buffer(weight);
        self.matmul_with_buffer(input, &weight_buf, out_features, in_features)
    }

    pub fn create_buffer(&self, data: &[f32]) -> Buffer {
        self.create_buffer_raw(data.as_ptr() as *const c_void, mem::size_of_val(data))
    }

    pub fn create_buffer_raw(&self, ptr: *const c_void, byte_len: usize) -> Buffer {
        self.device.new_buffer_with_data(
            ptr,
            byte_len as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    pub fn matmul_with_buffer(
        &self,
        input: &[f32],
        weight_buffer: &Buffer,
        out_features: usize,
        in_features: usize,
    ) -> Vec<f32> {
        self.matmul_with_pipeline(
            &self.pipeline_f32,
            input,
            weight_buffer,
            MatmulShape {
                out_features,
                in_features,
            },
            mem::size_of::<f32>(),
            KernelKind::Dense,
        )
    }

    pub fn matmul_bf16_with_buffer(
        &self,
        input: &[f32],
        weight_buffer: &Buffer,
        out_features: usize,
        in_features: usize,
    ) -> Vec<f32> {
        self.matmul_with_pipeline(
            &self.pipeline_bf16,
            input,
            weight_buffer,
            MatmulShape {
                out_features,
                in_features,
            },
            mem::size_of::<u16>(),
            KernelKind::Dense,
        )
    }

    pub fn matmul_q8_with_buffer(
        &self,
        input: &[f32],
        weight_buffer: &Buffer,
        scales_buffer: &Buffer,
        block_size: usize,
        out_features: usize,
        in_features: usize,
    ) -> Vec<f32> {
        let kind = Self::q8_kind(scales_buffer, block_size, out_features, in_features);

        self.matmul_with_pipeline(
            &self.pipeline_q8,
            input,
            weight_buffer,
            MatmulShape {
                out_features,
                in_features,
            },
            mem::size_of::<i8>(),
            kind,
        )
    }

    /// Encode into a serial encoder without ending it or submitting any GPU work.
    /// All buffers must belong to this device; input/output may be larger scratch buffers.
    /// Output must not alias input or weights.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_matmul(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &Weights,
        output: &BufferRef,
        num_rows: usize,
        out_features: usize,
        in_features: usize,
    ) {
        assert_eq!(weight.len(), out_features * in_features);
        let (pipeline, buffer, element_size, kind) = match weight {
            Weights::MetalF32 { buffer, .. } => (
                &self.pipeline_f32,
                buffer,
                mem::size_of::<f32>(),
                KernelKind::Dense,
            ),
            Weights::MetalBf16 { buffer, .. } => (
                &self.pipeline_bf16,
                buffer,
                mem::size_of::<u16>(),
                KernelKind::Dense,
            ),
            Weights::MetalInt8 {
                data,
                scales,
                block_size,
                ..
            } => (
                &self.pipeline_q8,
                data,
                mem::size_of::<i8>(),
                Self::q8_kind(scales, *block_size, out_features, in_features),
            ),
            _ => panic!("encode_matmul requires Metal weights"),
        };
        self.encode_with_pipeline(
            pipeline,
            encoder,
            input,
            buffer,
            output,
            num_rows,
            MatmulShape {
                out_features,
                in_features,
            },
            element_size,
            kind,
        );
    }

    fn q8_kind(
        scales_buffer: &BufferRef,
        block_size: usize,
        out_features: usize,
        in_features: usize,
    ) -> KernelKind<'_> {
        assert!(block_size > 0);
        assert!(
            block_size == 32 || block_size == in_features,
            "Q8 Metal kernel supports block_size 32 (GGUF Q8_0) or per-row scales"
        );
        assert!(
            in_features.is_multiple_of(block_size),
            "in_features must be a multiple of block_size for the Q8 Metal kernel"
        );
        assert_eq!(
            scales_buffer.length(),
            ((out_features * in_features).div_ceil(block_size) * mem::size_of::<f32>()) as u64
        );
        let block_size_u32 =
            u32::try_from(block_size).expect("block_size exceeds Metal shader uint range");

        KernelKind::Q8 {
            scales: scales_buffer,
            block_size: block_size_u32,
        }
    }

    fn matmul_with_pipeline(
        &self,
        pipeline: &ComputePipelineState,
        input: &[f32],
        weight_buffer: &Buffer,
        shape: MatmulShape,
        weight_element_size: usize,
        kind: KernelKind<'_>,
    ) -> Vec<f32> {
        let MatmulShape {
            out_features,
            in_features,
        } = shape;
        assert!(in_features > 0);
        assert_eq!(input.len() % in_features, 0);
        let num_rows = input.len() / in_features;
        assert_eq!(
            weight_buffer.length(),
            (out_features * in_features * weight_element_size) as u64
        );

        if out_features == 0 || num_rows == 0 {
            return Vec::new();
        }

        let input_buf = self.create_buffer(input);
        let output_buf = self.create_scratch_buffer(num_rows * out_features);
        let command_buffer = self.command_queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        self.encode_with_pipeline(
            pipeline,
            encoder,
            &input_buf,
            weight_buffer,
            &output_buf,
            num_rows,
            shape,
            weight_element_size,
            kind,
        );
        encoder.end_encoding();

        command_buffer.commit();
        command_buffer.wait_until_completed();

        let ptr = output_buf.contents() as *const f32;
        unsafe { std::slice::from_raw_parts(ptr, num_rows * out_features) }.to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_with_pipeline(
        &self,
        pipeline: &ComputePipelineState,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &BufferRef,
        output: &BufferRef,
        num_rows: usize,
        shape: MatmulShape,
        weight_element_size: usize,
        kind: KernelKind<'_>,
    ) {
        let MatmulShape {
            out_features,
            in_features,
        } = shape;
        assert!(in_features > 0);
        assert!(input.length() >= (num_rows * in_features * mem::size_of::<f32>()) as u64);
        assert!(output.length() >= (num_rows * out_features * mem::size_of::<f32>()) as u64);
        assert_eq!(
            weight.length(),
            (out_features * in_features * weight_element_size) as u64
        );
        if out_features == 0 || num_rows == 0 {
            return;
        }

        let in_features_u32 =
            u32::try_from(in_features).expect("in_features exceeds Metal shader uint range");
        let out_features_u32 =
            u32::try_from(out_features).expect("out_features exceeds Metal shader uint range");

        // Several rows of Q8_0 (GGUF block size 32): read each weight row once per
        // Q8_INPUT_ROWS_PER_GROUP input rows, with the same arithmetic as the mat-vec kernel.
        if let KernelKind::Q8 {
            scales,
            block_size: 32,
        } = kind
            && num_rows > 1
            && in_features > 32
        {
            let num_rows_u32 =
                u32::try_from(num_rows).expect("num_rows exceeds Metal shader uint range");
            encoder.set_compute_pipeline_state(&self.pipeline_q8_rows);
            encoder.set_buffer(0, Some(input), 0);
            encoder.set_buffer(1, Some(weight), 0);
            encoder.set_buffer(2, Some(output), 0);
            for (index, value) in [
                (3, &in_features_u32),
                (4, &out_features_u32),
                (6, &num_rows_u32),
            ] {
                encoder.set_bytes(
                    index,
                    mem::size_of::<u32>() as u64,
                    value as *const u32 as *const c_void,
                );
            }
            encoder.set_buffer(5, Some(scales), 0);
            assert!(
                self.pipeline_q8_rows.max_total_threads_per_threadgroup() >= THREADS_PER_ROW,
                "Metal device does not support {THREADS_PER_ROW} threads per threadgroup"
            );
            encoder.dispatch_threads(
                MTLSize::new(
                    THREADS_PER_ROW,
                    (out_features as u64)
                        .div_ceil(SIMD_GROUPS_PER_THREADGROUP * Q8_WEIGHT_ROWS_PER_SIMD),
                    (num_rows as u64).div_ceil(Q8_INPUT_ROWS_PER_GROUP),
                ),
                MTLSize::new(THREADS_PER_ROW, 1, 1),
            );
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(weight), 0);
        encoder.set_buffer(2, Some(output), 0);
        encoder.set_bytes(
            3,
            mem::size_of::<u32>() as u64,
            &in_features_u32 as *const u32 as *const c_void,
        );
        encoder.set_bytes(
            4,
            mem::size_of::<u32>() as u64,
            &out_features_u32 as *const u32 as *const c_void,
        );
        let (rows_per_threadgroup, uses_threadgroup_memory) = match kind {
            KernelKind::Dense => (1, true),
            KernelKind::Q8 { scales, block_size } => {
                encoder.set_buffer(5, Some(scales), 0);
                encoder.set_bytes(
                    6,
                    mem::size_of::<u32>() as u64,
                    &block_size as *const u32 as *const c_void,
                );
                (SIMD_GROUPS_PER_THREADGROUP, false)
            }
        };
        if uses_threadgroup_memory {
            encoder.set_threadgroup_memory_length(
                0,
                INPUT_TILE_ELEMENTS * mem::size_of::<f32>() as u64,
            );
        }

        assert!(
            pipeline.max_total_threads_per_threadgroup() >= THREADS_PER_ROW,
            "Metal device does not support {THREADS_PER_ROW} threads per threadgroup"
        );
        let grid_y = (out_features as u64).div_ceil(rows_per_threadgroup);
        let grid_size = MTLSize::new(THREADS_PER_ROW, grid_y, num_rows as u64);
        let threadgroup_size = MTLSize::new(THREADS_PER_ROW, 1, 1);
        encoder.dispatch_threads(grid_size, threadgroup_size);
    }
}
