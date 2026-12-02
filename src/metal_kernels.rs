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
    device float* head = values + head_index * head_dim;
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
    uint pos = start_pos + head_index / num_heads;
    if (lane < half_dim) {
        float2 cs = rope[pos * half_dim + lane];
        float x0 = scratch[lane];
        float x1 = scratch[lane + half_dim];
        head[lane] = x0 * cs.x - x1 * cs.y;
        head[lane + half_dim] = x1 * cs.x + x0 * cs.y;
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

kernel void attention_scores(
    device const float* queries [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& num_q_heads [[buffer(3)]],
    constant uint& num_kv_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& cached_len [[buffer(6)]],
    constant uint& start_pos [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint i [[thread_position_in_grid]])
{
    uint key_pos = i % cached_len;
    uint q_head = (i / cached_len) % num_q_heads;
    uint pos = i / (cached_len * num_q_heads);
    if (key_pos > start_pos + pos) {
        scores[i] = -INFINITY;
        return;
    }
    uint kv_head = q_head * num_kv_heads / num_q_heads;
    uint q_start = (pos * num_q_heads + q_head) * head_dim;
    uint k_start = (key_pos * num_kv_heads + kv_head) * head_dim;
    float dot = -0.0;
    for (uint dim = 0; dim < head_dim; ++dim) {
        dot += queries[q_start + dim] * keys[k_start + dim];
    }
    scores[i] = dot / scale;
}

kernel void softmax(
    device float* scores [[buffer(0)]],
    constant uint& width [[buffer(1)]],
    uint row [[thread_position_in_grid]])
{
    device float* x = scores + row * width;
    float maximum = -INFINITY;
    for (uint i = 0; i < width; ++i) {
        maximum = max(maximum, x[i]);
    }
    float sum = 0.0;
    for (uint i = 0; i < width; ++i) {
        x[i] = precise::exp(x[i] - maximum);
        sum += x[i];
    }
    for (uint i = 0; i < width; ++i) {
        x[i] /= sum;
    }
}

kernel void weighted_v(
    device const float* scores [[buffer(0)]],
    device const float* values [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& num_q_heads [[buffer(3)]],
    constant uint& num_kv_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& cached_len [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    uint dim = i % head_dim;
    uint q_head = (i / head_dim) % num_q_heads;
    uint pos = i / (head_dim * num_q_heads);
    uint kv_head = q_head * num_kv_heads / num_q_heads;
    uint score_start = (pos * num_q_heads + q_head) * cached_len;
    float sum = 0.0;
    for (uint key_pos = 0; key_pos < cached_len; ++key_pos) {
        uint v_start = (key_pos * num_kv_heads + kv_head) * head_dim;
        sum += scores[score_start + key_pos] * values[v_start + dim];
    }
    output[i] = sum;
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
    rmsnorm: ComputePipelineState,
    qk_rmsnorm_rope: ComputePipelineState,
    kv_append: ComputePipelineState,
    attention_scores: ComputePipelineState,
    softmax: ComputePipelineState,
    weighted_v: ComputePipelineState,
    silu_mul: ComputePipelineState,
    residual_add: ComputePipelineState,
}

impl MetalKernels {
    pub fn new(device: &DeviceRef) -> Result<Self, String> {
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let library = device.new_library_with_source(SHADER_SOURCE, &options)?;
        let pipeline = |name: &str| -> Result<ComputePipelineState, String> {
            let function = library.get_function(name, None)?;
            device.new_compute_pipeline_state_with_function(&function)
        };
        Ok(Self {
            rmsnorm: pipeline("rmsnorm")?,
            qk_rmsnorm_rope: pipeline("qk_rmsnorm_rope")?,
            kv_append: pipeline("kv_append")?,
            attention_scores: pipeline("attention_scores")?,
            softmax: pipeline("softmax")?,
            weighted_v: pipeline("weighted_v")?,
            silu_mul: pipeline("silu_mul")?,
            residual_add: pipeline("residual_add")?,
        })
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
        // One partial sum per SIMD group; a threadgroup has at most 32 of them.
        encoder.set_threadgroup_memory_length(0, f32_bytes(32));
        let max_threads = 256.min(self.rmsnorm.max_total_threads_per_threadgroup());
        let simd_width = self.rmsnorm.thread_execution_width();
        let threads = if max_threads < simd_width {
            max_threads
        } else {
            max_threads / simd_width * simd_width
        };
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

    /// Scores are [num_rows, num_q_heads, start_pos + num_rows], including the causal mask.
    /// K/V through start_pos + num_rows must have been appended before this dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attention_scores(
        &self,
        encoder: &ComputeCommandEncoderRef,
        queries: &BufferRef,
        cache: &MetalLayerCache,
        scores: &BufferRef,
        num_rows: usize,
        start_pos: usize,
        num_q_heads: usize,
        head_dim: usize,
    ) {
        assert!(num_q_heads > 0 && head_dim > 0);
        assert!(cache.kv_dim.is_multiple_of(head_dim));
        let cached_len = start_pos.checked_add(num_rows).unwrap();
        assert!(cached_len <= cache.capacity);
        let heads = num_rows.checked_mul(num_q_heads).unwrap();
        check_buffer(queries, heads.checked_mul(head_dim).unwrap());
        let count = heads.checked_mul(cached_len).unwrap();
        check_buffer(scores, count);
        encoder.set_compute_pipeline_state(&self.attention_scores);
        encoder.set_buffer(0, Some(queries), 0);
        encoder.set_buffer(1, Some(&cache.keys), 0);
        encoder.set_buffer(2, Some(scores), 0);
        set_u32(encoder, 3, num_q_heads);
        set_u32(encoder, 4, cache.kv_dim / head_dim);
        set_u32(encoder, 5, head_dim);
        set_u32(encoder, 6, cached_len);
        set_u32(encoder, 7, start_pos);
        // Compute the CPU's sqrt once, then preserve its dot / scale expression in the shader.
        set_f32(encoder, 8, (head_dim as f32).sqrt());
        dispatch(encoder, &self.attention_scores, count);
    }

    /// In-place softmax of [num_rows, width]. Each row needs at least one finite score.
    pub fn encode_softmax(
        &self,
        encoder: &ComputeCommandEncoderRef,
        scores: &BufferRef,
        num_rows: usize,
        width: usize,
    ) {
        assert!(width > 0);
        check_buffer(scores, num_rows.checked_mul(width).unwrap());
        encoder.set_compute_pipeline_state(&self.softmax);
        encoder.set_buffer(0, Some(scores), 0);
        set_u32(encoder, 1, width);
        dispatch(encoder, &self.softmax, num_rows);
    }

    /// Reduce over cached positions in CPU order. Output is [num_rows, num_q_heads, head_dim].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_weighted_v(
        &self,
        encoder: &ComputeCommandEncoderRef,
        scores: &BufferRef,
        cache: &MetalLayerCache,
        output: &BufferRef,
        num_rows: usize,
        cached_len: usize,
        num_q_heads: usize,
        head_dim: usize,
    ) {
        assert!(num_q_heads > 0 && head_dim > 0 && cached_len > 0);
        assert!(cached_len <= cache.capacity && cache.kv_dim.is_multiple_of(head_dim));
        let heads = num_rows.checked_mul(num_q_heads).unwrap();
        check_buffer(scores, heads.checked_mul(cached_len).unwrap());
        let count = heads.checked_mul(head_dim).unwrap();
        check_buffer(output, count);
        encoder.set_compute_pipeline_state(&self.weighted_v);
        encoder.set_buffer(0, Some(scores), 0);
        encoder.set_buffer(1, Some(&cache.values), 0);
        encoder.set_buffer(2, Some(output), 0);
        set_u32(encoder, 3, num_q_heads);
        set_u32(encoder, 4, cache.kv_dim / head_dim);
        set_u32(encoder, 5, head_dim);
        set_u32(encoder, 6, cached_len);
        dispatch(encoder, &self.weighted_v, count);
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

// Exact 1D grids; one thread owns each row/head, score, or output element.
fn dispatch(encoder: &ComputeCommandEncoderRef, pipeline: &ComputePipelineStateRef, count: usize) {
    if count == 0 {
        return;
    }
    let width = 64
        .min(pipeline.max_total_threads_per_threadgroup())
        .min(count as u64);
    encoder.dispatch_threads(MTLSize::new(count as u64, 1, 1), MTLSize::new(width, 1, 1));
}
