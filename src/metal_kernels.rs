//! Decode building blocks. Encoding never submits or waits; callers use a serial
//! compute encoder with tracked resources and retain the command buffer's references.
//! CPU access to shared buffers must wait for completion.
//! Outputs must not alias inputs except for the explicitly in-place operations.

use crate::attention::rope_cos_sin;
use metal::*;
use std::ffi::c_void;
use std::mem;

const SHADER_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Match Rust's separate multiply/add operations, including in the reductions and RoPE.
#pragma clang fp contract(off)

// Sum of the threadgroup's per-thread partial sums: simd_sum within each SIMD group, then
// simd_sum over the SIMD groups' totals. Every thread returns the same total.
static inline float threadgroup_sum(
    float value,
    threadgroup float* partials,
    uint simd_lane,
    uint simd_group,
    uint simd_groups)
{
    value = simd_sum(value);
    if (simd_lane == 0) {
        partials[simd_group] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(simd_lane < simd_groups ? partials[simd_lane] : 0.0);
    // Keep partials stable until every thread has read them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void layernorm(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    uint row = group.x;
    device const float* x = input + row * width;
    float sum = 0.0;
    for (uint i = lane; i < width; i += group_size.x) {
        sum += x[i];
    }
    float mean = threadgroup_sum(sum, partials, simd_lane, simd_group, simd_groups)
                 / float(width);
    float variance = 0.0;
    for (uint i = lane; i < width; i += group_size.x) {
        float centered = x[i] - mean;
        variance += centered * centered;
    }
    variance = threadgroup_sum(variance, partials, simd_lane, simd_group, simd_groups)
               / float(width);
    float factor = 1.0 / precise::sqrt(variance + eps);
    for (uint i = lane; i < width; i += group_size.x) {
        output[row * width + i] = (x[i] - mean) * factor * weight[i] + bias[i];
    }
}

kernel void bias_add(
    device float* values [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    values[i] += bias[i % width];
}

kernel void gelu(
    device float* values [[buffer(0)]],
    uint i [[thread_position_in_grid]])
{
    float x = values[i];
    float argument = precise::sqrt(2.0f / 3.14159265358979323846f)
                     * (x + 0.044715f * x * x * x);
    // tanh rounds to +/-1 here in f32. Saturate before precise::tanh to avoid
    // overflow in Metal's exponential-based implementation for large magnitudes.
    float activation;
    if (argument >= 10.0f) {
        activation = 1.0f;
    } else if (argument <= -10.0f) {
        activation = -1.0f;
    } else {
        activation = precise::tanh(argument);
    }
    values[i] = 0.5f * x * (1.0f + activation);
}

kernel void rmsnorm(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    device float* output [[buffer(4)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    uint row = group.x;
    device const float* x = input + row * width;
    float sum = 0.0;
    for (uint i = lane; i < width; i += group_size.x) {
        float value = x[i];
        sum += value * value;
    }
    // All reads of x finish before the barriers inside, so in-place output is safe.
    sum = threadgroup_sum(sum, partials, simd_lane, simd_group, simd_groups);
    float factor = 1.0 / precise::sqrt(sum / float(width) + eps);

    for (uint i = lane; i < width; i += group_size.x) {
        output[row * width + i] = x[i] * (factor * weight[i]);
    }
}

kernel void residual_rmsnorm(
    device float* values [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    device float* output [[buffer(4)]],
    device const float* residual [[buffer(5)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    uint row = group.x;
    device float* x = values + row * width;
    device const float* r = residual + row * width;
    float sum = 0.0;
    for (uint i = lane; i < width; i += group_size.x) {
        float value = r[i] + x[i];
        x[i] = value;
        sum += value * value;
    }
    sum = threadgroup_sum(sum, partials, simd_lane, simd_group, simd_groups);
    float factor = 1.0 / precise::sqrt(sum / float(width) + eps);

    for (uint i = lane; i < width; i += group_size.x) {
        output[row * width + i] = x[i] * (factor * weight[i]);
    }
}

static inline void norm_rope_head(
    device float* head,
    device const float* weight,
    device const float2* rope,
    uint head_dim,
    uint pos,
    float eps,
    uint has_norm,
    threadgroup float* scratch,
    uint lane,
    uint simd_lane,
    uint simd_group,
    uint simd_groups)
{
    float value = head[lane];
    if (has_norm != 0) {
        float sum = threadgroup_sum(value * value, scratch, simd_lane, simd_group, simd_groups);
        float factor = 1.0 / precise::sqrt(sum / float(head_dim) + eps);
        value = value * (factor * weight[lane]);
    }

    // Stage every value before any RoPE writes.
    scratch[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_dim = head_dim / 2;
    if (lane < half_dim) {
        float2 cs = rope[pos * half_dim + lane];
        float x0 = scratch[lane];
        float x1 = scratch[lane + half_dim];
        head[lane] = x0 * cs.x - x1 * cs.y;
        head[lane + half_dim] = x1 * cs.x + x0 * cs.y;
    }
}

kernel void qk_rmsnorm_rope(
    device float* values [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float2* rope [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& start_pos [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& has_norm [[buffer(7)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    uint head_index = group.x;
    norm_rope_head(values + head_index * head_dim, weight, rope, head_dim,
                   start_pos + head_index / num_heads, eps, has_norm, scratch,
                   lane, simd_lane, simd_group, simd_groups);
}

kernel void qk_rmsnorm_rope_kv_append(
    device float* queries [[buffer(0)]],
    device float* new_keys [[buffer(1)]],
    device const float* new_values [[buffer(2)]],
    device const float* q_weight [[buffer(3)]],
    device const float* k_weight [[buffer(4)]],
    device const float2* rope [[buffer(5)]],
    device float* keys [[buffer(6)]],
    device float* values [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant uint& num_q_heads [[buffer(9)]],
    constant uint& num_kv_heads [[buffer(10)]],
    constant uint& q_head_count [[buffer(11)]],
    constant uint& start_pos [[buffer(12)]],
    constant float& q_eps [[buffer(13)]],
    constant float& k_eps [[buffer(14)]],
    constant uint& has_q_norm [[buffer(15)]],
    constant uint& has_k_norm [[buffer(16)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    if (group.x < q_head_count) {
        uint head_index = group.x;
        norm_rope_head(queries + head_index * head_dim, q_weight, rope, head_dim,
                       start_pos + head_index / num_q_heads, q_eps, has_q_norm, scratch,
                       lane, simd_lane, simd_group, simd_groups);
    } else {
        uint head_index = group.x - q_head_count;
        device float* head = new_keys + head_index * head_dim;
        norm_rope_head(head, k_weight, rope, head_dim,
                       start_pos + head_index / num_kv_heads, k_eps, has_k_norm, scratch,
                       lane, simd_lane, simd_group, simd_groups);
        // RoPE writes both halves from the first half's lanes; wait before copying K.
        threadgroup_barrier(mem_flags::mem_device);
        uint source = head_index * head_dim + lane;
        uint target = (start_pos * num_kv_heads + head_index) * head_dim + lane;
        keys[target] = head[lane];
        values[target] = new_values[source];
    }
}

kernel void kv_append(
    device const float* new_keys [[buffer(0)]],
    device const float* new_values [[buffer(1)]],
    device float* keys [[buffer(2)]],
    device float* values [[buffer(3)]],
    constant uint& offset [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    keys[offset + i] = new_keys[i];
    values[offset + i] = new_values[i];
}

// Specialize register arrays to the model's head dimension, including small test models.
constant uint ATTENTION_HEAD_DIM = __ATTENTION_HEAD_DIM__;
constant uint ATTENTION_SIMD_WIDTH = 32;
constant uint ATTENTION_SIMD_GROUPS = 4;
constant uint ATTENTION_DIMS_PER_LANE =
    (ATTENTION_HEAD_DIM + ATTENTION_SIMD_WIDTH - 1) / ATTENTION_SIMD_WIDTH;

kernel void attention(
    device const float* queries [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& num_q_heads [[buffer(4)]],
    constant uint& num_kv_heads [[buffer(5)]],
    constant uint& start_pos [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    uint pos = group.x / num_q_heads;
    uint q_head = group.x % num_q_heads;
    uint kv_head = q_head * num_kv_heads / num_q_heads;
    uint q_start = group.x * ATTENTION_HEAD_DIM;
    uint kv_dim = num_kv_heads * ATTENTION_HEAD_DIM;
    uint attended_len = start_pos + pos + 1;
    float query[ATTENTION_DIMS_PER_LANE];
    float acc[ATTENTION_DIMS_PER_LANE];
    #pragma unroll
    for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
        // Adjacent lanes load adjacent dimensions for coalesced K/V access.
        uint dim = simd_lane + i * ATTENTION_SIMD_WIDTH;
        query[i] = dim < ATTENTION_HEAD_DIM ? queries[q_start + dim] : 0.0;
        acc[i] = 0.0;
    }

    float maximum = -INFINITY;
    float sum = 0.0;
    // Each SIMD group visits its causal keys once; future positions are never read.
    for (uint key_pos = simd_group; key_pos < attended_len; key_pos += ATTENTION_SIMD_GROUPS) {
        uint kv_start = key_pos * kv_dim + kv_head * ATTENTION_HEAD_DIM;
        float dot = -0.0;
        #pragma unroll
        for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
            uint dim = simd_lane + i * ATTENTION_SIMD_WIDTH;
            if (dim < ATTENTION_HEAD_DIM) {
                dot += query[i] * keys[kv_start + dim];
            }
        }
        float score = simd_sum(dot) / scale;
        float rescale = 1.0;
        float weight = 1.0;
        if (key_pos == simd_group) {
            maximum = score;
            rescale = 0.0;
        } else if (score > maximum) {
            rescale = precise::exp(maximum - score);
            maximum = score;
        } else {
            weight = precise::exp(score - maximum);
        }
        sum = sum * rescale + weight;
        #pragma unroll
        for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
            uint dim = simd_lane + i * ATTENTION_SIMD_WIDTH;
            if (dim < ATTENTION_HEAD_DIM) {
                acc[i] = acc[i] * rescale + weight * values[kv_start + dim];
            }
        }
    }

    threadgroup float* group_max = scratch;
    threadgroup float* group_sum = group_max + ATTENTION_SIMD_GROUPS;
    threadgroup float* group_acc = group_sum + ATTENTION_SIMD_GROUPS;
    if (simd_lane == 0) {
        group_max[simd_group] = maximum;
        group_sum[simd_group] = sum;
    }
    #pragma unroll
    for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
        uint dim = simd_lane + i * ATTENTION_SIMD_WIDTH;
        if (dim < ATTENTION_HEAD_DIM) {
            group_acc[simd_group * ATTENTION_HEAD_DIM + dim] = acc[i];
        }
        acc[i] = 0.0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group != 0) {
        return;
    }

    maximum = -INFINITY;
    #pragma unroll
    for (uint g = 0; g < ATTENTION_SIMD_GROUPS; ++g) {
        maximum = max(maximum, group_max[g]);
    }
    sum = 0.0;
    #pragma unroll
    for (uint g = 0; g < ATTENTION_SIMD_GROUPS; ++g) {
        // Empty groups (L < 4) have no maximum to subtract or accumulator to merge.
        if (group_sum[g] > 0.0) {
            float weight = group_max[g] == maximum ? 1.0 : precise::exp(group_max[g] - maximum);
            sum += group_sum[g] * weight;
            #pragma unroll
            for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
                uint dim = simd_lane + i * ATTENTION_SIMD_WIDTH;
                if (dim < ATTENTION_HEAD_DIM) {
                    acc[i] += group_acc[g * ATTENTION_HEAD_DIM + dim] * weight;
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
        uint dim = simd_lane + i * ATTENTION_SIMD_WIDTH;
        if (dim < ATTENTION_HEAD_DIM) {
            output[q_start + dim] = acc[i] / sum;
        }
    }
}

kernel void silu_mul(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    float x = gate[i];
    gate[i] = (x / (1.0 + precise::exp(-x))) * up[i];
}

kernel void residual_add(
    device float* values [[buffer(0)]],
    device const float* residual [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    values[i] = residual[i] + values[i];
}
"#;

/// Per-layer, position-major K/V storage: [capacity, kv_dim]. No resizing or CPU length state.
/// Callers supply the initialized prefix length when encoding attention.
pub struct MetalLayerCache {
    keys: Buffer,
    values: Buffer,
    capacity: usize,
    kv_dim: usize,
}

impl MetalLayerCache {
    pub fn new(device: &DeviceRef, capacity: usize, kv_dim: usize) -> Self {
        assert!(capacity > 0 && kv_dim > 0);
        let byte_len = f32_bytes(capacity.checked_mul(kv_dim).unwrap());
        Self {
            keys: device.new_buffer(byte_len, MTLResourceOptions::StorageModeShared),
            values: device.new_buffer(byte_len, MTLResourceOptions::StorageModeShared),
            capacity,
            kv_dim,
        }
    }

    pub fn keys(&self) -> &BufferRef {
        &self.keys
    }

    pub fn values(&self) -> &BufferRef {
        &self.values
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }
}

/// CPU-computed [capacity, head_dim / 2, (cos, sin)] table, shared by all layers.
pub struct MetalRopeTable {
    buffer: Buffer,
    capacity: usize,
    head_dim: usize,
}

impl MetalRopeTable {
    pub fn new(device: &DeviceRef, capacity: usize, head_dim: usize, theta: f32) -> Self {
        assert!(capacity > 0 && head_dim > 0 && head_dim.is_multiple_of(2));
        let num_elements = capacity.checked_mul(head_dim).unwrap();
        let byte_len = f32_bytes(num_elements);
        let mut table = Vec::with_capacity(num_elements);
        for pos in 0..capacity {
            for i in 0..head_dim / 2 {
                let (cos, sin) = rope_cos_sin(pos, i, head_dim, theta);
                table.push(cos);
                table.push(sin);
            }
        }
        let buffer = device.new_buffer_with_data(
            table.as_ptr().cast(),
            byte_len,
            MTLResourceOptions::StorageModeShared,
        );
        Self {
            buffer,
            capacity,
            head_dim,
        }
    }

    pub fn buffer(&self) -> &BufferRef {
        &self.buffer
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}

pub struct MetalKernels {
    layernorm: ComputePipelineState,
    bias_add: ComputePipelineState,
    gelu: ComputePipelineState,
    rmsnorm: ComputePipelineState,
    residual_rmsnorm: ComputePipelineState,
    qk_rmsnorm_rope: ComputePipelineState,
    qk_rmsnorm_rope_kv_append: ComputePipelineState,
    kv_append: ComputePipelineState,
    attention: ComputePipelineState,
    attention_head_dim: usize,
    silu_mul: ComputePipelineState,
    residual_add: ComputePipelineState,
}

impl MetalKernels {
    /// Compile pipelines with attention's register arrays sized for this model's head dimension.
    pub fn new(device: &DeviceRef, head_dim: usize) -> Result<Self, String> {
        assert!(head_dim > 0 && u32::try_from(head_dim).is_ok());
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let source = SHADER_SOURCE.replace("__ATTENTION_HEAD_DIM__", &head_dim.to_string());
        let library = device.new_library_with_source(&source, &options)?;
        let pipeline = |name: &str| -> Result<ComputePipelineState, String> {
            let function = library.get_function(name, None)?;
            device.new_compute_pipeline_state_with_function(&function)
        };
        Ok(Self {
            layernorm: pipeline("layernorm")?,
            bias_add: pipeline("bias_add")?,
            gelu: pipeline("gelu")?,
            rmsnorm: pipeline("rmsnorm")?,
            residual_rmsnorm: pipeline("residual_rmsnorm")?,
            qk_rmsnorm_rope: pipeline("qk_rmsnorm_rope")?,
            qk_rmsnorm_rope_kv_append: pipeline("qk_rmsnorm_rope_kv_append")?,
            kv_append: pipeline("kv_append")?,
            attention: pipeline("attention")?,
            attention_head_dim: head_dim,
            silu_mul: pipeline("silu_mul")?,
            residual_add: pipeline("residual_add")?,
        })
    }

    /// LayerNorm of [num_rows, width], preserving the input in separate output storage.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layernorm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &BufferRef,
        bias: &BufferRef,
        output: &BufferRef,
        num_rows: usize,
        width: usize,
        eps: f32,
    ) {
        assert!(width > 0);
        let count = num_rows.checked_mul(width).unwrap();
        check_buffer(input, count);
        check_buffer(output, count);
        check_buffer(weight, width);
        check_buffer(bias, width);
        if num_rows == 0 {
            return;
        }
        encoder.set_compute_pipeline_state(&self.layernorm);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(weight), 0);
        encoder.set_buffer(2, Some(bias), 0);
        encoder.set_buffer(3, Some(output), 0);
        set_u32(encoder, 4, width);
        set_f32(encoder, 5, eps);
        encoder.set_threadgroup_memory_length(0, f32_bytes(32));
        let max_threads = 256.min(self.layernorm.max_total_threads_per_threadgroup());
        let simd_width = self.layernorm.thread_execution_width();
        let threads = max_threads / simd_width * simd_width;
        assert!(threads > 0);
        encoder.dispatch_thread_groups(
            MTLSize::new(num_rows as u64, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Add the same bias to every row of [num_rows, width], in place.
    pub fn encode_bias_add(
        &self,
        encoder: &ComputeCommandEncoderRef,
        values: &BufferRef,
        bias: &BufferRef,
        num_rows: usize,
        width: usize,
    ) {
        assert!(width > 0);
        let count = num_rows.checked_mul(width).unwrap();
        check_buffer(values, count);
        check_buffer(bias, width);
        encoder.set_compute_pipeline_state(&self.bias_add);
        encoder.set_buffer(0, Some(values), 0);
        encoder.set_buffer(1, Some(bias), 0);
        set_u32(encoder, 2, width);
        dispatch(encoder, &self.bias_add, count);
    }

    /// GPT-2's tanh GELU approximation, in place.
    pub fn encode_gelu(
        &self,
        encoder: &ComputeCommandEncoderRef,
        values: &BufferRef,
        count: usize,
    ) {
        check_buffer(values, count);
        encoder.set_compute_pipeline_state(&self.gelu);
        encoder.set_buffer(0, Some(values), 0);
        dispatch(encoder, &self.gelu, count);
    }

    /// In-place RMSNorm of [num_rows, width]; each row is reduced with simd_sum by one threadgroup.
    pub fn encode_rmsnorm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        values: &BufferRef,
        weight: &BufferRef,
        num_rows: usize,
        width: usize,
        eps: f32,
    ) {
        self.encode_rmsnorm_into(encoder, values, weight, values, num_rows, width, eps);
    }

    /// Normalize into scratch storage while preserving the residual input. May also run in place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rmsnorm_into(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &BufferRef,
        output: &BufferRef,
        num_rows: usize,
        width: usize,
        eps: f32,
    ) {
        assert!(width > 0);
        check_buffer(input, num_rows.checked_mul(width).unwrap());
        check_buffer(output, num_rows.checked_mul(width).unwrap());
        check_buffer(weight, width);
        if num_rows == 0 {
            return;
        }
        encoder.set_compute_pipeline_state(&self.rmsnorm);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(weight), 0);
        set_u32(encoder, 2, width);
        set_f32(encoder, 3, eps);
        encoder.set_buffer(4, Some(output), 0);
        self.dispatch_rmsnorm(encoder, &self.rmsnorm, num_rows);
    }

    /// Add the residual in place and normalize into separate output storage.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_residual_rmsnorm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        values: &BufferRef,
        residual: &BufferRef,
        weight: &BufferRef,
        output: &BufferRef,
        num_rows: usize,
        width: usize,
        eps: f32,
    ) {
        assert!(width > 0);
        let count = num_rows.checked_mul(width).unwrap();
        check_buffer(values, count);
        check_buffer(residual, count);
        check_buffer(output, count);
        check_buffer(weight, width);
        if num_rows == 0 {
            return;
        }
        encoder.set_compute_pipeline_state(&self.residual_rmsnorm);
        encoder.set_buffer(0, Some(values), 0);
        encoder.set_buffer(1, Some(weight), 0);
        set_u32(encoder, 2, width);
        set_f32(encoder, 3, eps);
        encoder.set_buffer(4, Some(output), 0);
        encoder.set_buffer(5, Some(residual), 0);
        self.dispatch_rmsnorm(encoder, &self.residual_rmsnorm, num_rows);
    }

    fn dispatch_rmsnorm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineStateRef,
        num_rows: usize,
    ) {
        // One partial sum per SIMD group; a threadgroup has at most 32 of them.
        encoder.set_threadgroup_memory_length(0, f32_bytes(32));
        // Use the original RMSNorm geometry for both kernels to preserve reduction order.
        let max_threads = 256.min(self.rmsnorm.max_total_threads_per_threadgroup());
        let simd_width = self.rmsnorm.thread_execution_width();
        let threads = if max_threads < simd_width {
            max_threads
        } else {
            max_threads / simd_width * simd_width
        };
        assert_eq!(pipeline.thread_execution_width(), simd_width);
        assert!(pipeline.max_total_threads_per_threadgroup() >= threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(num_rows as u64, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// In-place per-head normalization followed by half-split RoPE for either Q or K.
    /// With no norm weight this only applies RoPE, matching models without Q/K normalization.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qk_rmsnorm_rope(
        &self,
        encoder: &ComputeCommandEncoderRef,
        values: &BufferRef,
        norm_weight: Option<&BufferRef>,
        rope: &MetalRopeTable,
        num_rows: usize,
        num_heads: usize,
        start_pos: usize,
        eps: f32,
    ) {
        assert!(num_heads > 0);
        let head_dim = rope.head_dim;
        assert!(head_dim.is_multiple_of(2));
        assert!(head_dim as u64 <= self.qk_rmsnorm_rope.max_total_threads_per_threadgroup());
        assert!(start_pos.checked_add(num_rows).unwrap() <= rope.capacity);
        let head_count = num_rows.checked_mul(num_heads).unwrap();
        check_buffer(values, head_count.checked_mul(head_dim).unwrap());
        if let Some(weight) = norm_weight {
            check_buffer(weight, head_dim);
        }
        if head_count == 0 {
            return;
        }
        let scratch_bytes = f32_bytes(head_dim).div_ceil(16) * 16;
        encoder.set_compute_pipeline_state(&self.qk_rmsnorm_rope);
        encoder.set_buffer(0, Some(values), 0);
        // Bind a valid buffer even when normalization is disabled; the shader never reads it.
        encoder.set_buffer(1, Some(norm_weight.unwrap_or(values)), 0);
        encoder.set_buffer(2, Some(&rope.buffer), 0);
        set_u32(encoder, 3, head_dim);
        set_u32(encoder, 4, num_heads);
        set_u32(encoder, 5, start_pos);
        set_f32(encoder, 6, eps);
        set_u32(encoder, 7, usize::from(norm_weight.is_some()));
        encoder.set_threadgroup_memory_length(0, scratch_bytes);
        encoder.dispatch_thread_groups(
            MTLSize::new(head_count as u64, 1, 1),
            MTLSize::new(head_dim as u64, 1, 1),
        );
    }

    /// Normalize and rotate Q/K, then append K/V using the K heads' threadgroups.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qk_rmsnorm_rope_kv_append(
        &self,
        encoder: &ComputeCommandEncoderRef,
        queries: &BufferRef,
        new_keys: &BufferRef,
        new_values: &BufferRef,
        q_weight: Option<&BufferRef>,
        k_weight: Option<&BufferRef>,
        rope: &MetalRopeTable,
        cache: &MetalLayerCache,
        num_rows: usize,
        num_q_heads: usize,
        start_pos: usize,
        q_eps: f32,
        k_eps: f32,
    ) {
        let head_dim = rope.head_dim;
        assert!(num_q_heads > 0 && cache.kv_dim.is_multiple_of(head_dim));
        let num_kv_heads = cache.kv_dim / head_dim;
        assert!(
            head_dim as u64
                <= self
                    .qk_rmsnorm_rope_kv_append
                    .max_total_threads_per_threadgroup()
        );
        assert_eq!(
            self.qk_rmsnorm_rope_kv_append.thread_execution_width(),
            self.qk_rmsnorm_rope.thread_execution_width()
        );
        let end_pos = start_pos.checked_add(num_rows).unwrap();
        assert!(end_pos <= rope.capacity && end_pos <= cache.capacity);
        let q_head_count = num_rows.checked_mul(num_q_heads).unwrap();
        let kv_head_count = num_rows.checked_mul(num_kv_heads).unwrap();
        check_buffer(queries, q_head_count.checked_mul(head_dim).unwrap());
        check_buffer(new_keys, kv_head_count.checked_mul(head_dim).unwrap());
        check_buffer(new_values, kv_head_count.checked_mul(head_dim).unwrap());
        for weight in [q_weight, k_weight].into_iter().flatten() {
            check_buffer(weight, head_dim);
        }
        if num_rows == 0 {
            return;
        }
        encoder.set_compute_pipeline_state(&self.qk_rmsnorm_rope_kv_append);
        encoder.set_buffer(0, Some(queries), 0);
        encoder.set_buffer(1, Some(new_keys), 0);
        encoder.set_buffer(2, Some(new_values), 0);
        encoder.set_buffer(3, Some(q_weight.unwrap_or(queries)), 0);
        encoder.set_buffer(4, Some(k_weight.unwrap_or(new_keys)), 0);
        encoder.set_buffer(5, Some(&rope.buffer), 0);
        encoder.set_buffer(6, Some(&cache.keys), 0);
        encoder.set_buffer(7, Some(&cache.values), 0);
        set_u32(encoder, 8, head_dim);
        set_u32(encoder, 9, num_q_heads);
        set_u32(encoder, 10, num_kv_heads);
        set_u32(encoder, 11, q_head_count);
        set_u32(encoder, 12, start_pos);
        set_f32(encoder, 13, q_eps);
        set_f32(encoder, 14, k_eps);
        set_u32(encoder, 15, usize::from(q_weight.is_some()));
        set_u32(encoder, 16, usize::from(k_weight.is_some()));
        encoder.set_threadgroup_memory_length(0, f32_bytes(head_dim).div_ceil(16) * 16);
        encoder.dispatch_thread_groups(
            MTLSize::new(
                q_head_count.checked_add(kv_head_count).unwrap() as u64,
                1,
                1,
            ),
            MTLSize::new(head_dim as u64, 1, 1),
        );
    }

    pub fn encode_kv_append(
        &self,
        encoder: &ComputeCommandEncoderRef,
        new_keys: &BufferRef,
        new_values: &BufferRef,
        cache: &MetalLayerCache,
        start_pos: usize,
        num_rows: usize,
    ) {
        assert!(start_pos.checked_add(num_rows).unwrap() <= cache.capacity);
        let count = num_rows.checked_mul(cache.kv_dim).unwrap();
        check_buffer(new_keys, count);
        check_buffer(new_values, count);
        encoder.set_compute_pipeline_state(&self.kv_append);
        encoder.set_buffer(0, Some(new_keys), 0);
        encoder.set_buffer(1, Some(new_values), 0);
        encoder.set_buffer(2, Some(&cache.keys), 0);
        encoder.set_buffer(3, Some(&cache.values), 0);
        set_u32(encoder, 4, start_pos.checked_mul(cache.kv_dim).unwrap());
        dispatch(encoder, &self.kv_append, count);
    }

    /// Fused f32 causal attention; output is [num_rows, num_q_heads, head_dim].
    /// K/V through start_pos + num_rows must have been appended before this dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attention(
        &self,
        encoder: &ComputeCommandEncoderRef,
        queries: &BufferRef,
        cache: &MetalLayerCache,
        output: &BufferRef,
        num_rows: usize,
        start_pos: usize,
        num_q_heads: usize,
        head_dim: usize,
    ) {
        assert!(num_q_heads > 0 && head_dim > 0);
        assert_eq!(head_dim, self.attention_head_dim);
        assert!(cache.kv_dim.is_multiple_of(head_dim));
        let cached_len = start_pos.checked_add(num_rows).unwrap();
        assert!(cached_len <= cache.capacity);
        let heads = num_rows.checked_mul(num_q_heads).unwrap();
        let count = heads.checked_mul(head_dim).unwrap();
        check_buffer(queries, count);
        check_buffer(output, count);
        if num_rows == 0 {
            return;
        }
        // Four SIMD groups split the keys; only their maxima, sums and accumulators are shared.
        assert_eq!(self.attention.thread_execution_width(), 32);
        assert!(self.attention.max_total_threads_per_threadgroup() >= 128);
        encoder.set_compute_pipeline_state(&self.attention);
        encoder.set_buffer(0, Some(queries), 0);
        encoder.set_buffer(1, Some(&cache.keys), 0);
        encoder.set_buffer(2, Some(&cache.values), 0);
        encoder.set_buffer(3, Some(output), 0);
        set_u32(encoder, 4, num_q_heads);
        set_u32(encoder, 5, cache.kv_dim / head_dim);
        set_u32(encoder, 6, start_pos);
        // Compute the CPU's sqrt once, then preserve its dot / scale expression in the shader.
        set_f32(encoder, 7, (head_dim as f32).sqrt());
        encoder.set_threadgroup_memory_length(
            0,
            f32_bytes(head_dim.checked_add(2).unwrap().checked_mul(4).unwrap()),
        );
        encoder.dispatch_thread_groups(MTLSize::new(heads as u64, 1, 1), MTLSize::new(128, 1, 1));
    }

    pub fn encode_silu_mul(
        &self,
        encoder: &ComputeCommandEncoderRef,
        gate: &BufferRef,
        up: &BufferRef,
        count: usize,
    ) {
        check_buffer(gate, count);
        check_buffer(up, count);
        encoder.set_compute_pipeline_state(&self.silu_mul);
        encoder.set_buffer(0, Some(gate), 0);
        encoder.set_buffer(1, Some(up), 0);
        dispatch(encoder, &self.silu_mul, count);
    }

    /// values[i] = residual[i] + values[i], as in TransformerBlock::forward.
    pub fn encode_residual_add(
        &self,
        encoder: &ComputeCommandEncoderRef,
        values: &BufferRef,
        residual: &BufferRef,
        count: usize,
    ) {
        check_buffer(values, count);
        check_buffer(residual, count);
        encoder.set_compute_pipeline_state(&self.residual_add);
        encoder.set_buffer(0, Some(values), 0);
        encoder.set_buffer(1, Some(residual), 0);
        dispatch(encoder, &self.residual_add, count);
    }
}

fn f32_bytes(count: usize) -> u64 {
    u32::try_from(count).expect("buffer element count exceeds Metal shader uint range");
    (count * mem::size_of::<f32>()) as u64
}

fn check_buffer(buffer: &BufferRef, count: usize) {
    assert!(
        buffer.length() >= f32_bytes(count),
        "Metal buffer too small"
    );
}

fn set_u32(encoder: &ComputeCommandEncoderRef, index: u64, value: usize) {
    let value = u32::try_from(value).expect("value exceeds Metal shader uint range");
    encoder.set_bytes(
        index,
        mem::size_of::<u32>() as u64,
        (&value as *const u32).cast::<c_void>(),
    );
}

fn set_f32(encoder: &ComputeCommandEncoderRef, index: u64, value: f32) {
    encoder.set_bytes(
        index,
        mem::size_of::<f32>() as u64,
        (&value as *const f32).cast::<c_void>(),
    );
}

// Exact 1D grids for elementwise kernels.
fn dispatch(encoder: &ComputeCommandEncoderRef, pipeline: &ComputePipelineStateRef, count: usize) {
    if count == 0 {
        return;
    }
    let width = 64
        .min(pipeline.max_total_threads_per_threadgroup())
        .min(count as u64);
    encoder.dispatch_threads(MTLSize::new(count as u64, 1, 1), MTLSize::new(width, 1, 1));
}
