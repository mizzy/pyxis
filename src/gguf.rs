use crate::weights::Weights;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

const DATA_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q8_0,
    Q5_K,
    Q6_K,
    BF16,
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub tensor_type: GgmlType,
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub data_offset: u64,
    mmap: Mmap,
}

impl GgufFile {
    pub fn parse(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut reader = header::Reader::new(&mmap);

        if reader.u32("GGUF magic")? != u32::from_le_bytes(*b"GGUF") {
            return Err(invalid_data("invalid GGUF magic"));
        }

        let version = reader.u32("GGUF version")?;
        if version != 3 {
            return Err(invalid_data(format!("unsupported GGUF version: {version}")));
        }

        let n_tensors = reader.count_u64("tensor count")?;
        let n_kv = reader.count_u64("metadata count")?;

        let metadata = reader
            .list(n_kv, |reader| {
                let key = reader.string("metadata key")?;
                let value_type = reader.u32("metadata value type")?;
                let value = reader.value(value_type)?;
                Ok((key, value))
            })?
            .into_iter()
            .collect();

        let tensors = reader.list(n_tensors, |reader| {
            let name = reader.string("tensor name")?;
            let n_dims = reader.count_u32("dimension count")?;
            let dims = reader.list(n_dims, |reader| reader.u64("tensor dimension"))?;
            let tensor_type = GgmlType::from_u32(reader.u32("tensor type")?)?;
            let offset = reader.u64("tensor offset")?;
            Ok(GgufTensorInfo {
                name,
                dims,
                tensor_type,
                offset,
            })
        })?;

        let data_offset = align_to(reader.position(), DATA_ALIGNMENT)?;

        Ok(Self {
            version,
            metadata,
            tensors,
            data_offset,
            mmap,
        })
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key)? {
            GgufValue::U32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            GgufValue::F32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            GgufValue::String(v) => Some(v),
            _ => None,
        }
    }

    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn tensor_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        let info = self.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("tensor not found: {name}"))
        })?;
        let n_elements = tensor_element_count(&info.dims)?;
        let data_start = self.data_offset.checked_add(info.offset).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "tensor data offset overflow")
        })?;

        match info.tensor_type {
            GgmlType::F32 => self.read_f32_tensor(data_start, n_elements),
            GgmlType::F16 => self.read_f16_tensor(data_start, n_elements),
            GgmlType::BF16 => self.read_bf16_tensor(data_start, n_elements),
            GgmlType::Q8_0 => self.read_q8_0_tensor(data_start, n_elements),
            GgmlType::Q5_K | GgmlType::Q6_K
                if info.dims.first().is_none_or(|row| !row.is_multiple_of(256)) =>
            {
                Err(invalid_data(
                    "Q5_K and Q6_K tensor row length must be a multiple of 256",
                ))
            }
            GgmlType::Q5_K => self.read_q5_k_tensor(data_start, n_elements),
            GgmlType::Q6_K => self.read_q6_k_tensor(data_start, n_elements),
        }
    }

    pub fn tensor_weights(&self, name: &str) -> io::Result<Weights> {
        let info = self.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("tensor not found: {name}"))
        })?;
        let n_elements = tensor_element_count(&info.dims)?;
        let data_start = self.data_offset.checked_add(info.offset).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "tensor data offset overflow")
        })?;

        match info.tensor_type {
            GgmlType::BF16 => {
                let byte_len = checked_byte_len(n_elements, 2)?;
                let bytes = self.tensor_bytes(data_start, byte_len)?;
                Ok(Weights::Bf16(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
                        .collect(),
                ))
            }
            GgmlType::Q8_0 => self.read_q8_0_weights(data_start, n_elements),
            GgmlType::F32 | GgmlType::F16 | GgmlType::Q5_K | GgmlType::Q6_K => {
                Ok(Weights::F32(self.tensor_f32(name)?))
            }
        }
    }

    pub fn tensor_f32_by_pyxis_name(&self, pyxis_name: &str) -> io::Result<Vec<f32>> {
        if self.tensor_info(pyxis_name).is_some() {
            return self.tensor_f32(pyxis_name);
        }

        self.tensor_f32(&pyxis_to_gguf_name(pyxis_name))
    }

    pub fn tensor_weights_by_pyxis_name(&self, pyxis_name: &str) -> io::Result<Weights> {
        if self.tensor_info(pyxis_name).is_some() {
            return self.tensor_weights(pyxis_name);
        }

        self.tensor_weights(&pyxis_to_gguf_name(pyxis_name))
    }

    pub fn has_tensor_by_pyxis_name(&self, pyxis_name: &str) -> bool {
        self.tensor_info(pyxis_name).is_some()
            || self.tensor_info(&pyxis_to_gguf_name(pyxis_name)).is_some()
    }

    fn read_f32_tensor(&self, start: u64, n_elements: usize) -> io::Result<Vec<f32>> {
        let byte_len = checked_byte_len(n_elements, 4)?;
        let bytes = self.tensor_bytes(start, byte_len)?;

        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    fn read_f16_tensor(&self, start: u64, n_elements: usize) -> io::Result<Vec<f32>> {
        let byte_len = checked_byte_len(n_elements, 2)?;
        let bytes = self.tensor_bytes(start, byte_len)?;

        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
            .collect())
    }

    fn read_bf16_tensor(&self, start: u64, n_elements: usize) -> io::Result<Vec<f32>> {
        let byte_len = checked_byte_len(n_elements, 2)?;
        let bytes = self.tensor_bytes(start, byte_len)?;

        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| half::bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
            .collect())
    }

    fn read_q8_0_tensor(&self, start: u64, n_elements: usize) -> io::Result<Vec<f32>> {
        let block_size = 32;
        let bytes_per_block = 34;
        let n_blocks = n_elements.div_ceil(block_size);
        let byte_len = checked_byte_len(n_blocks, bytes_per_block)?;
        let bytes = self.tensor_bytes(start, byte_len)?;

        let mut result = Vec::with_capacity(n_elements);
        for block in bytes.chunks_exact(bytes_per_block) {
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            for &value in &block[2..] {
                result.push(value as i8 as f32 * scale);
            }
        }
        result.truncate(n_elements);
        Ok(result)
    }

    fn read_q8_0_weights(&self, start: u64, n_elements: usize) -> io::Result<Weights> {
        let block_size = 32;
        let bytes_per_block = 34;
        let n_blocks = n_elements.div_ceil(block_size);
        let byte_len = checked_byte_len(n_blocks, bytes_per_block)?;
        let bytes = self.tensor_bytes(start, byte_len)?;

        let mut data = Vec::with_capacity(n_elements);
        let mut scales = Vec::with_capacity(n_blocks);

        for block in bytes.chunks_exact(bytes_per_block) {
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            scales.push(scale);
            for &value in &block[2..] {
                data.push(value as i8);
            }
        }
        data.truncate(n_elements);

        Ok(Weights::Int8 {
            data,
            scales,
            block_size,
            num_elements: n_elements,
        })
    }

    fn read_q5_k_tensor(&self, start: u64, n_elements: usize) -> io::Result<Vec<f32>> {
        let block_size = 256;
        let bytes_per_block = 176;
        let n_blocks = n_elements / block_size;
        let byte_len = checked_byte_len(n_blocks, bytes_per_block)?;
        let bytes = self.tensor_bytes(start, byte_len)?;

        let mut result = Vec::with_capacity(n_elements);
        for block in bytes.chunks_exact(bytes_per_block) {
            let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
            let scales = &block[4..16];
            let qh = &block[16..48];
            let qs = &block[48..];

            for j in 0..8 {
                let (ls, lm) = if j < 4 {
                    (scales[j] & 63, scales[j + 4] & 63)
                } else {
                    (
                        (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
                        (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                    )
                };
                let scale = d * f32::from(ls);
                let min = dmin * f32::from(lm);
                for (l, &high) in qh.iter().enumerate() {
                    let low = (qs[(j / 2) * 32 + l] >> (4 * (j % 2))) & 0x0f;
                    let quant = low | (((high >> j) & 1) << 4);
                    result.push(scale * f32::from(quant) - min);
                }
            }
        }
        Ok(result)
    }

    fn read_q6_k_tensor(&self, start: u64, n_elements: usize) -> io::Result<Vec<f32>> {
        let block_size = 256;
        let bytes_per_block = 210;
        let n_blocks = n_elements / block_size;
        let byte_len = checked_byte_len(n_blocks, bytes_per_block)?;
        let bytes = self.tensor_bytes(start, byte_len)?;

        let mut result = Vec::with_capacity(n_elements);
        for block in bytes.chunks_exact(bytes_per_block) {
            let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();
            let ql = &block[..128];
            let qh = &block[128..192];
            let scales = &block[192..208];

            for j in 0..8 {
                let half = j / 4;
                let group = j % 4;
                for l in 0..32 {
                    let low = (ql[half * 64 + (group % 2) * 32 + l] >> (4 * (group / 2))) & 0x0f;
                    let high = (qh[half * 32 + l] >> (2 * group)) & 3;
                    let quant = (low | (high << 4)) as i8 - 32;
                    let scale = d * f32::from(scales[j * 2 + l / 16] as i8);
                    result.push(scale * f32::from(quant));
                }
            }
        }
        Ok(result)
    }

    fn tensor_bytes(&self, start: u64, byte_len: usize) -> io::Result<&[u8]> {
        let start = u64_to_usize(start, "tensor start offset")?;
        let end = start.checked_add(byte_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "tensor end offset overflow")
        })?;

        if end > self.mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "tensor data extends past end of file",
            ));
        }

        Ok(&self.mmap[start..end])
    }
}

pub fn gguf_to_pyxis_name(gguf_name: &str) -> String {
    match gguf_name {
        "token_embd.weight" => "model.embed_tokens.weight".to_string(),
        "output_norm.weight" => "model.norm.weight".to_string(),
        "output.weight" => "lm_head.weight".to_string(),
        _ => {
            if let Some(rest) = gguf_name.strip_prefix("blk.")
                && let Some((n, suffix)) = rest.split_once('.')
            {
                let mapped_suffix = match suffix {
                    "attn_q.weight" => "self_attn.q_proj.weight",
                    "attn_k.weight" => "self_attn.k_proj.weight",
                    "attn_v.weight" => "self_attn.v_proj.weight",
                    "attn_output.weight" => "self_attn.o_proj.weight",
                    "attn_q_norm.weight" => "self_attn.q_norm.weight",
                    "attn_k_norm.weight" => "self_attn.k_norm.weight",
                    "attn_norm.weight" => "input_layernorm.weight",
                    "ffn_norm.weight" => "post_attention_layernorm.weight",
                    "ffn_gate.weight" => "mlp.gate_proj.weight",
                    "ffn_up.weight" => "mlp.up_proj.weight",
                    "ffn_down.weight" => "mlp.down_proj.weight",
                    other => other,
                };
                return format!("model.layers.{n}.{mapped_suffix}");
            }
            gguf_name.to_string()
        }
    }
}

pub fn pyxis_to_gguf_name(pyxis_name: &str) -> String {
    match pyxis_name {
        "model.embed_tokens.weight" => "token_embd.weight".to_string(),
        "model.norm.weight" => "output_norm.weight".to_string(),
        "lm_head.weight" => "output.weight".to_string(),
        _ => {
            if let Some(rest) = pyxis_name.strip_prefix("model.layers.")
                && let Some((n, suffix)) = rest.split_once('.')
            {
                let mapped_suffix = match suffix {
                    "self_attn.q_proj.weight" => "attn_q.weight",
                    "self_attn.k_proj.weight" => "attn_k.weight",
                    "self_attn.v_proj.weight" => "attn_v.weight",
                    "self_attn.o_proj.weight" => "attn_output.weight",
                    "self_attn.q_norm.weight" => "attn_q_norm.weight",
                    "self_attn.k_norm.weight" => "attn_k_norm.weight",
                    "input_layernorm.weight" => "attn_norm.weight",
                    "post_attention_layernorm.weight" => "ffn_norm.weight",
                    "mlp.gate_proj.weight" => "ffn_gate.weight",
                    "mlp.up_proj.weight" => "ffn_up.weight",
                    "mlp.down_proj.weight" => "ffn_down.weight",
                    other => other,
                };
                return format!("blk.{n}.{mapped_suffix}");
            }
            pyxis_name.to_string()
        }
    }
}

impl GgmlType {
    fn from_u32(value: u32) -> io::Result<Self> {
        match value {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            28 => Ok(Self::BF16),
            _ => Err(invalid_data(format!(
                "unsupported GGML tensor type: {value}"
            ))),
        }
    }
}

mod header {
    use super::{GgufValue, invalid_data};
    use std::io;

    pub(super) struct Reader<'a> {
        bytes: &'a [u8],
        position: u64,
    }

    pub(super) struct Count {
        value: u64,
        field: &'static str,
    }

    impl<'a> Reader<'a> {
        pub(super) fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, position: 0 }
        }

        fn take(&mut self, len: u64) -> io::Result<&'a [u8]> {
            if len > self.bytes.len() as u64 {
                return Err(invalid_data("length exceeds remaining GGUF header bytes"));
            }
            let (bytes, remaining) = self.bytes.split_at(len as usize);
            self.bytes = remaining;
            self.position += len;
            Ok(bytes)
        }

        fn fixed<const N: usize>(&mut self, field: &str) -> io::Result<[u8; N]> {
            let mut bytes = [0; N];
            bytes.copy_from_slice(
                self.take(N as u64)
                    .map_err(|error| invalid_data(format!("{field}: {error}")))?,
            );
            Ok(bytes)
        }

        pub(super) fn u32(&mut self, field: &str) -> io::Result<u32> {
            Ok(u32::from_le_bytes(self.fixed(field)?))
        }

        pub(super) fn u64(&mut self, field: &str) -> io::Result<u64> {
            Ok(u64::from_le_bytes(self.fixed(field)?))
        }

        pub(super) fn string(&mut self, field: &str) -> io::Result<String> {
            let len = self.u64(field)?;
            let bytes = self
                .take(len)
                .map_err(|error| invalid_data(format!("{field} length: {error}")))?;
            let value = std::str::from_utf8(bytes)
                .map_err(|error| invalid_data(format!("{field}: {error}")))?;
            Ok(value.to_owned())
        }

        pub(super) fn count_u64(&mut self, field: &'static str) -> io::Result<Count> {
            Ok(Count {
                value: self.u64(field)?,
                field,
            })
        }

        pub(super) fn count_u32(&mut self, field: &'static str) -> io::Result<Count> {
            Ok(Count {
                value: u64::from(self.u32(field)?),
                field,
            })
        }

        pub(super) fn list<T>(
            &mut self,
            count: Count,
            mut item: impl FnMut(&mut Self) -> io::Result<T>,
        ) -> io::Result<Vec<T>> {
            // Every header list item consumes at least one byte.
            if count.value > self.bytes.len() as u64 {
                return Err(invalid_data(format!(
                    "{} exceeds remaining GGUF header bytes",
                    count.field
                )));
            }
            let mut values = Vec::new();
            for _ in 0..count.value {
                values.push(
                    item(self)
                        .map_err(|error| invalid_data(format!("{}: {error}", count.field)))?,
                );
            }
            Ok(values)
        }

        pub(super) fn position(&self) -> u64 {
            self.position
        }

        pub(super) fn value(&mut self, value_type: u32) -> io::Result<GgufValue> {
            if value_type != 9 {
                return self.scalar_value(value_type);
            }
            let element_type = self.u32("array element type")?;
            if !matches!(element_type, 0..=8 | 10..=12) {
                return Err(invalid_data(format!(
                    "unsupported GGUF array element type: {element_type}"
                )));
            }
            let count = self.count_u64("array count")?;
            Ok(GgufValue::Array(
                self.list(count, |reader| reader.scalar_value(element_type))?,
            ))
        }

        fn scalar_value(&mut self, value_type: u32) -> io::Result<GgufValue> {
            Ok(match value_type {
                0 => GgufValue::U8(u8::from_le_bytes(self.fixed("u8 value")?)),
                1 => GgufValue::I8(i8::from_le_bytes(self.fixed("i8 value")?)),
                2 => GgufValue::U16(u16::from_le_bytes(self.fixed("u16 value")?)),
                3 => GgufValue::I16(i16::from_le_bytes(self.fixed("i16 value")?)),
                4 => GgufValue::U32(self.u32("u32 value")?),
                5 => GgufValue::I32(i32::from_le_bytes(self.fixed("i32 value")?)),
                6 => GgufValue::F32(f32::from_le_bytes(self.fixed("f32 value")?)),
                7 => match u8::from_le_bytes(self.fixed("bool value")?) {
                    0 => GgufValue::Bool(false),
                    1 => GgufValue::Bool(true),
                    value => return Err(invalid_data(format!("invalid bool value: {value}"))),
                },
                8 => GgufValue::String(self.string("string value")?),
                10 => GgufValue::U64(self.u64("u64 value")?),
                11 => GgufValue::I64(i64::from_le_bytes(self.fixed("i64 value")?)),
                12 => GgufValue::F64(f64::from_le_bytes(self.fixed("f64 value")?)),
                _ => {
                    return Err(invalid_data(format!(
                        "unsupported GGUF value type: {value_type}"
                    )));
                }
            })
        }
    }
}

fn align_to(value: u64, alignment: u64) -> io::Result<u64> {
    let mask = alignment - 1;
    let value = value
        .checked_add(mask)
        .ok_or_else(|| invalid_data("aligned offset overflow"))?;
    Ok(value & !mask)
}

fn u64_to_usize(value: u64, field: &str) -> io::Result<usize> {
    usize::try_from(value).map_err(|_| invalid_data(format!("{field} does not fit in usize")))
}

fn tensor_element_count(dims: &[u64]) -> io::Result<usize> {
    let count = dims.iter().try_fold(1u64, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| invalid_data("tensor element count overflow"))
    })?;
    u64_to_usize(count, "tensor element count")
}

fn checked_byte_len(n_elements: usize, element_size: usize) -> io::Result<usize> {
    n_elements
        .checked_mul(element_size)
        .ok_or_else(|| invalid_data("tensor byte length overflow"))
}

pub(crate) fn invalid_data(
    error: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}
