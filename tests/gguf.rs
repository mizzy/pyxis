use std::io::{ErrorKind, Write};
use std::path::Path;

use pyxis::gguf::{GgmlType, GgufFile, GgufValue};
use pyxis::safetensors::TensorStore;
use pyxis::weights::Weights;

const GGUF_PATH: &str = "/Users/mizzy/models/Qwen3-Embedding-0.6B-Q8_0.gguf";

fn load_test_gguf() -> Option<GgufFile> {
    let path = Path::new(GGUF_PATH);
    if !path.exists() {
        return None;
    }

    Some(GgufFile::parse(path).expect("parse gguf file"))
}

fn write_string(file: &mut impl Write, value: &str) {
    file.write_all(&(value.len() as u64).to_le_bytes())
        .expect("write string len");
    file.write_all(value.as_bytes()).expect("write string");
}

fn write_minimal_gguf(
    file: &mut impl Write,
    name: &str,
    dims: &[u64],
    tensor_type: u32,
    data: &[u8],
) {
    file.write_all(b"GGUF").expect("write magic");
    file.write_all(&3u32.to_le_bytes()).expect("write version");
    file.write_all(&1u64.to_le_bytes())
        .expect("write tensor count");
    file.write_all(&0u64.to_le_bytes())
        .expect("write metadata count");

    write_string(file, name);
    file.write_all(&(dims.len() as u32).to_le_bytes())
        .expect("write dim count");
    for dim in dims {
        file.write_all(&dim.to_le_bytes()).expect("write dim");
    }
    file.write_all(&tensor_type.to_le_bytes())
        .expect("write tensor type");
    file.write_all(&0u64.to_le_bytes()).expect("write offset");

    let header_len = 4 + 4 + 8 + 8 + 8 + name.len() + 4 + dims.len() * 8 + 4 + 8;
    let data_offset = (header_len + 31) & !31;
    file.write_all(&vec![0; data_offset - header_len])
        .expect("write padding");
    file.write_all(data).expect("write tensor data");
}

fn header(tensors: u64, metadata: u64) -> Vec<u8> {
    [
        b"GGUF".as_slice(),
        &3u32.to_le_bytes(),
        &tensors.to_le_bytes(),
        &metadata.to_le_bytes(),
    ]
    .concat()
}

fn assert_invalid_header(bytes: &[u8], field: &str) -> std::io::Error {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(bytes).unwrap();
    let error = GgufFile::parse(file.path()).expect_err("reject corrupt header");
    assert_eq!(
        error.kind(),
        ErrorKind::InvalidData,
        "{field}, {} bytes: {error}",
        bytes.len()
    );
    error
}

fn assert_invalid_counts(count: u64) {
    let key = [1u64.to_le_bytes().as_slice(), b"k"].concat();
    let dimensions = count.min(u64::from(u32::MAX)) as u32;
    for (field, item, tensors, metadata, payload) in [
        (
            "metadata count",
            "metadata key",
            0,
            count,
            [key.as_slice(), &10u32.to_le_bytes(), &7u64.to_le_bytes()].concat(),
        ),
        (
            "tensor count",
            "tensor name",
            count,
            0,
            [
                key.as_slice(),
                &1u32.to_le_bytes(),
                &1u64.to_le_bytes(),
                &0u32.to_le_bytes(),
                &0u64.to_le_bytes(),
            ]
            .concat(),
        ),
        (
            "array count",
            "u64 value",
            0,
            1,
            [
                key.as_slice(),
                &9u32.to_le_bytes(),
                &10u32.to_le_bytes(),
                &count.to_le_bytes(),
                &7u64.to_le_bytes(),
            ]
            .concat(),
        ),
        (
            "metadata key length",
            "metadata key length",
            0,
            1,
            [count.to_le_bytes().as_slice(), b"k"].concat(),
        ),
        (
            "string value length",
            "string value length",
            0,
            1,
            [
                key.as_slice(),
                &8u32.to_le_bytes(),
                &count.to_le_bytes(),
                b"v",
            ]
            .concat(),
        ),
        (
            "tensor name length",
            "tensor name length",
            1,
            0,
            [count.to_le_bytes().as_slice(), b"t"].concat(),
        ),
        (
            "dimension count",
            "tensor dimension",
            1,
            0,
            [
                key.as_slice(),
                &dimensions.to_le_bytes(),
                &1u64.to_le_bytes(),
            ]
            .concat(),
        ),
    ] {
        let mut bytes = header(tensors, metadata);
        bytes.extend_from_slice(&payload);
        let error = assert_invalid_header(&bytes, field);
        let expected_field = if count == 2 { item } else { field };
        assert_eq!(
            error.to_string(),
            format!("{expected_field} exceeds remaining GGUF header bytes"),
            "{field}: {count}"
        );
    }
}

#[test]
fn parse_rejects_invalid_header_counts() {
    for count in [2, 1 << 44, u64::MAX] {
        assert_invalid_counts(count);
    }
}

fn assert_invalid_nested_array(depth: usize) {
    let mut bytes = header(0, 1);
    write_string(&mut bytes, "nested");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    for _ in 0..depth {
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
    }
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    let error = assert_invalid_header(&bytes, "array element type");
    assert_eq!(error.to_string(), "nested GGUF arrays are not supported");
}

#[test]
fn parse_rejects_deeply_nested_arrays() {
    assert_invalid_nested_array(16_384);
}

#[test]
fn parse_rejects_empty_nested_array() {
    assert_invalid_nested_array(0);
}

#[test]
fn parse_rejects_invalid_metadata_values() {
    for (value_type, payload, message) in [
        (
            8u32,
            [1u64.to_le_bytes().as_slice(), &[0xff]].concat(),
            "string value: invalid utf-8",
        ),
        (7, vec![2], "invalid bool value: 2"),
        (13, vec![], "unsupported GGUF value type: 13"),
    ] {
        let mut bytes = header(0, 1);
        write_string(&mut bytes, "key");
        bytes.extend_from_slice(&value_type.to_le_bytes());
        bytes.extend_from_slice(&payload);
        let error = assert_invalid_header(&bytes, message);
        assert!(error.to_string().starts_with(message), "{error}");
    }
}

fn all_value_types_header() -> Vec<u8> {
    let mut string = Vec::new();
    write_string(&mut string, "héllo");
    let mut strings = [8u32.to_le_bytes().as_slice(), &3u64.to_le_bytes()].concat();
    for value in ["", "text", "世界"] {
        write_string(&mut strings, value);
    }
    let values = [
        vec![255],
        (-7i8).to_le_bytes().to_vec(),
        1234u16.to_le_bytes().to_vec(),
        (-1234i16).to_le_bytes().to_vec(),
        123_456u32.to_le_bytes().to_vec(),
        (-123_456i32).to_le_bytes().to_vec(),
        1.25f32.to_le_bytes().to_vec(),
        vec![1],
        string,
        strings,
        u64::MAX.to_le_bytes().to_vec(),
        i64::MIN.to_le_bytes().to_vec(),
        (-3.5f64).to_le_bytes().to_vec(),
    ];
    let mut bytes = header(1, values.len() as u64);
    for (kind, value) in values.iter().enumerate() {
        write_string(&mut bytes, &kind.to_string());
        bytes.extend_from_slice(&(kind as u32).to_le_bytes());
        bytes.extend_from_slice(value);
    }
    write_string(&mut bytes, "tensor");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes
}

#[test]
fn parse_rejects_every_truncated_header() {
    let bytes = all_value_types_header();
    for len in 0..bytes.len() {
        assert_invalid_header(&bytes[..len], "");
    }
}

#[test]
fn parse_reads_all_value_types() {
    let mut bytes = all_value_types_header();
    let data_offset = bytes.len().next_multiple_of(32);
    bytes.resize(data_offset, 0);
    for value in [1.0f32, -2.0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    let gguf = GgufFile::parse(file.path()).expect("parse every value type");
    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.metadata.len(), 13);
    assert!(matches!(gguf.metadata["0"], GgufValue::U8(255)));
    assert!(matches!(gguf.metadata["1"], GgufValue::I8(-7)));
    assert!(matches!(gguf.metadata["2"], GgufValue::U16(1234)));
    assert!(matches!(gguf.metadata["3"], GgufValue::I16(-1234)));
    assert_eq!(gguf.get_u32("4"), Some(123_456));
    assert!(matches!(gguf.metadata["5"], GgufValue::I32(-123_456)));
    assert_eq!(gguf.get_f32("6"), Some(1.25));
    assert!(matches!(gguf.metadata["7"], GgufValue::Bool(true)));
    assert_eq!(gguf.get_str("8"), Some("héllo"));
    let GgufValue::Array(strings) = &gguf.metadata["9"] else {
        panic!("expected an array of strings");
    };
    assert_eq!(strings.len(), 3);
    for (actual, expected) in strings.iter().zip(["", "text", "世界"]) {
        assert!(matches!(actual, GgufValue::String(value) if value == expected));
    }
    assert!(matches!(gguf.metadata["10"], GgufValue::U64(u64::MAX)));
    assert!(matches!(gguf.metadata["11"], GgufValue::I64(i64::MIN)));
    assert!(matches!(gguf.metadata["12"], GgufValue::F64(value) if value == -3.5));
    assert_eq!(gguf.tensors.len(), 1);
    assert_eq!(gguf.tensors[0].name, "tensor");
    assert_eq!(gguf.tensors[0].dims, [1, 2]);
    assert_eq!(gguf.tensors[0].tensor_type, GgmlType::F32);
    assert_eq!(gguf.tensors[0].offset, 0);
    assert_eq!(gguf.data_offset, data_offset as u64);
    assert_eq!(gguf.tensor_f32("tensor").unwrap(), [1.0, -2.0]);
}

fn pack_q5_k_block(
    d: f32,
    dmin: f32,
    scales: [u8; 8],
    mins: [u8; 8],
    values: &[u8; 256],
) -> [u8; 176] {
    let mut block = [0u8; 176];
    block[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    block[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
    for j in 0..4 {
        block[4 + j] = scales[j] | ((scales[j + 4] >> 4) << 6);
        block[8 + j] = mins[j] | ((mins[j + 4] >> 4) << 6);
        block[12 + j] = (scales[j + 4] & 15) | ((mins[j + 4] & 15) << 4);
    }
    for (i, &value) in values.iter().enumerate() {
        let subblock = i / 32;
        block[16 + i % 32] |= (value >> 4) << subblock;
        block[48 + (i / 64) * 32 + i % 32] |= (value & 15) << (4 * (subblock % 2));
    }
    block
}

fn pack_q6_k_block(d: f32, scales: [i8; 16], values: &[i8; 256]) -> [u8; 210] {
    let mut block = [0u8; 210];
    for (i, &value) in values.iter().enumerate() {
        let quant = (value + 32) as u8;
        let half = i / 128;
        let group = (i % 128) / 32;
        let lane = i % 32;
        block[half * 64 + (group % 2) * 32 + lane] |= (quant & 15) << (4 * (group / 2));
        block[128 + half * 32 + lane] |= (quant >> 4) << (2 * group);
    }
    for (i, &scale) in scales.iter().enumerate() {
        block[192 + i] = scale as u8;
    }
    block[208..].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    block
}

#[test]
fn q5_k_dequantize_known_values_and_weights() {
    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    let mut data = Vec::new();
    let mut expected = Vec::new();
    for (d, dmin, scales, mins, offset) in [
        (
            0.5,
            0.25,
            [1, 17, 33, 63, 47, 31, 50, 0],
            [62, 34, 18, 5, 49, 23, 0, 45],
            0,
        ),
        (
            0.125,
            0.5,
            [60, 36, 20, 4, 25, 41, 9, 57],
            [3, 19, 35, 51, 13, 29, 45, 61],
            11,
        ),
    ] {
        let quants = std::array::from_fn(|i| ((i * 7 + (i / 32) * 11 + offset) % 32) as u8);
        data.extend_from_slice(&pack_q5_k_block(d, dmin, scales, mins, &quants));
        expected.extend(quants.iter().enumerate().map(|(i, &quant)| {
            d * f32::from(scales[i / 32]) * f32::from(quant) - dmin * f32::from(mins[i / 32])
        }));
    }
    write_minimal_gguf(&mut file, "q5.weight", &[512], 13, &data);
    file.flush().expect("flush gguf");

    let gguf = GgufFile::parse(file.path()).expect("parse q5 gguf");
    let values = gguf.tensor_f32("q5.weight").expect("read q5 tensor");
    assert_eq!(values, expected);

    let Weights::F32(values) = gguf.tensor_weights("q5.weight").expect("read q5 weights") else {
        panic!("expected f32 weights");
    };
    assert_eq!(values, expected);
}

#[test]
fn q6_k_dequantize_known_values_and_weights() {
    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    let mut data = Vec::new();
    let mut expected = Vec::new();
    for (d, scales, offset) in [
        (
            0.25,
            [
                -128, -63, -31, -17, -1, 0, 1, 17, 31, 47, 63, 79, 95, 111, 126, 127,
            ],
            0,
        ),
        (
            0.125,
            [
                127, 113, 97, 81, 65, 49, 33, 17, 1, -15, -31, -47, -63, -79, -95, -127,
            ],
            23,
        ),
    ] {
        let quants = std::array::from_fn(|i| ((i * 13 + (i / 16) * 7 + offset) % 64) as i8 - 32);
        data.extend_from_slice(&pack_q6_k_block(d, scales, &quants));
        expected.extend(
            quants
                .iter()
                .enumerate()
                .map(|(i, &quant)| d * f32::from(scales[i / 16]) * f32::from(quant)),
        );
    }
    write_minimal_gguf(&mut file, "q6.weight", &[256, 2], 14, &data);
    file.flush().expect("flush gguf");

    let gguf = GgufFile::parse(file.path()).expect("parse q6 gguf");
    let values = gguf.tensor_f32("q6.weight").expect("read q6 tensor");
    assert_eq!(values, expected);

    let Weights::F32(values) = gguf.tensor_weights("q6.weight").expect("read q6 weights") else {
        panic!("expected f32 weights");
    };
    assert_eq!(values, expected);
}

#[test]
fn k_quantized_tensors_reject_invalid_row_lengths() {
    for (tensor_type, block_bytes) in [(13, 176), (14, 210)] {
        for dims in [&[128, 2][..], &[257][..], &[][..]] {
            let mut file = tempfile::NamedTempFile::new().expect("create temp file");
            write_minimal_gguf(
                &mut file,
                "invalid.weight",
                dims,
                tensor_type,
                &vec![0; block_bytes * 2],
            );
            file.flush().expect("flush gguf");

            let gguf = GgufFile::parse(file.path()).expect("parse gguf");
            let error = gguf
                .tensor_f32("invalid.weight")
                .expect_err("reject invalid tensor row");
            assert_eq!(error.kind(), ErrorKind::InvalidData);
            let error = gguf
                .tensor_weights("invalid.weight")
                .expect_err("reject invalid weights row");
            assert_eq!(error.kind(), ErrorKind::InvalidData);
        }
    }
}

#[test]
fn k_quantized_tensors_reject_truncated_data() {
    for (tensor_type, block_bytes) in [(13, 176), (14, 210)] {
        let mut file = tempfile::NamedTempFile::new().expect("create temp file");
        write_minimal_gguf(
            &mut file,
            "truncated.weight",
            &[256, 2],
            tensor_type,
            &vec![0; block_bytes * 2 - 1],
        );
        file.flush().expect("flush gguf");

        let gguf = GgufFile::parse(file.path()).expect("parse gguf");
        let error = gguf
            .tensor_f32("truncated.weight")
            .expect_err("reject truncated tensor data");
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
        let error = gguf
            .tensor_weights("truncated.weight")
            .expect_err("reject truncated weights data");
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    }
}

#[test]
fn parse_rejects_unsupported_q4_k_type() {
    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    write_minimal_gguf(&mut file, "q4.weight", &[256], 12, &[0; 144]);
    file.flush().expect("flush gguf");

    let error = GgufFile::parse(file.path()).expect_err("reject unsupported q4 type");
    assert_eq!(error.kind(), ErrorKind::InvalidData);
}

#[test]
fn q8_0_dequantize_known_values() {
    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    let mut data = Vec::new();
    data.extend_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    for value in -16i8..16 {
        data.push(value as u8);
    }
    write_minimal_gguf(&mut file, "q8.weight", &[32], 8, &data);
    file.flush().expect("flush gguf");

    let gguf = GgufFile::parse(file.path()).expect("parse gguf");
    let values = gguf.tensor_f32("q8.weight").expect("read q8 tensor");

    let expected: Vec<f32> = (-16i8..16).map(|value| value as f32 * 0.5).collect();
    assert_eq!(values, expected);
}

#[test]
fn tensor_weights_q8_0_returns_int8() {
    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    let mut data = Vec::new();
    data.extend_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
    for value in 0i8..32 {
        data.push(value as u8);
    }
    data.extend_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    for value in -16i8..16 {
        data.push(value as u8);
    }
    write_minimal_gguf(&mut file, "q8.weight", &[40], 8, &data);
    file.flush().expect("flush gguf");

    let gguf = GgufFile::parse(file.path()).expect("parse gguf");
    let weights = gguf.tensor_weights("q8.weight").expect("read q8 weights");

    let Weights::Int8 {
        data,
        scales,
        block_size,
        num_elements,
    } = weights
    else {
        panic!("expected int8 weights");
    };
    let mut expected_data: Vec<i8> = (0i8..32).collect();
    expected_data.extend(-16i8..-8);

    assert_eq!(block_size, 32);
    assert_eq!(num_elements, 40);
    assert_eq!(scales, vec![0.25, 0.5]);
    assert_eq!(data, expected_data);
}

#[test]
fn tensor_store_loads_gguf_file() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join("tiny.gguf");
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let data: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut file = std::fs::File::create(&path).expect("create gguf");
    write_minimal_gguf(&mut file, "output_norm.weight", &[4], 0, &data);
    file.flush().expect("flush gguf");

    let store = TensorStore::load(&path).expect("load gguf store");

    assert!(matches!(store, TensorStore::Gguf(_)));
    assert!(store.has_tensor("model.norm.weight"));
    assert_eq!(store.tensor_f32("model.norm.weight").unwrap(), values);
}

#[test]
fn pyxis_to_gguf_name_mapping() {
    assert_eq!(
        pyxis::gguf::pyxis_to_gguf_name("model.embed_tokens.weight"),
        "token_embd.weight"
    );
    assert_eq!(
        pyxis::gguf::pyxis_to_gguf_name("model.layers.3.self_attn.q_proj.weight"),
        "blk.3.attn_q.weight"
    );
    assert_eq!(
        pyxis::gguf::pyxis_to_gguf_name("model.layers.3.mlp.down_proj.weight"),
        "blk.3.ffn_down.weight"
    );
}

#[test]
fn gguf_to_pyxis_name_mapping() {
    assert_eq!(
        pyxis::gguf::gguf_to_pyxis_name("token_embd.weight"),
        "model.embed_tokens.weight"
    );
    assert_eq!(
        pyxis::gguf::gguf_to_pyxis_name("blk.12.attn_output.weight"),
        "model.layers.12.self_attn.o_proj.weight"
    );
    assert_eq!(
        pyxis::gguf::gguf_to_pyxis_name("blk.12.ffn_gate.weight"),
        "model.layers.12.mlp.gate_proj.weight"
    );
}

#[test]
fn tensor_f32_from_gguf() {
    let Some(gguf) = load_test_gguf() else {
        return;
    };

    let values = gguf
        .tensor_f32("output_norm.weight")
        .expect("read output norm tensor");

    assert_eq!(values.len(), 1024);
    assert!(!values.is_empty());
}

#[test]
fn tensor_f32_q8_0_from_gguf() {
    let Some(gguf) = load_test_gguf() else {
        return;
    };

    let info = gguf
        .tensor_info("token_embd.weight")
        .expect("token embedding tensor info");
    let expected_len: usize = info.dims.iter().product::<u64>() as usize;

    let values = gguf
        .tensor_f32("token_embd.weight")
        .expect("read q8 token embedding tensor");

    assert_eq!(values.len(), expected_len);
}

#[test]
fn has_tensor_gguf() {
    let path = Path::new(GGUF_PATH);
    if !path.exists() {
        return;
    }

    let store = TensorStore::load(path).expect("load gguf tensor store");

    assert!(store.has_tensor("model.embed_tokens.weight"));
    assert!(store.has_tensor("model.norm.weight"));
    assert!(!store.has_tensor("model.layers.0.missing.weight"));
}

#[test]
fn parse_reads_header() {
    let Some(gguf) = load_test_gguf() else {
        return;
    };

    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.tensors.len(), 310);
    assert_eq!(gguf.metadata.len(), 36);
}

#[test]
fn parse_reads_metadata() {
    let Some(gguf) = load_test_gguf() else {
        return;
    };

    assert_eq!(gguf.get_str("general.architecture"), Some("qwen3"));
    assert_eq!(gguf.get_u32("qwen3.block_count"), Some(28));
    assert_eq!(gguf.get_u32("qwen3.embedding_length"), Some(1024));
}

#[test]
fn parse_reads_tensor_info() {
    let Some(gguf) = load_test_gguf() else {
        return;
    };

    let first = gguf.tensors.first().expect("first tensor");
    assert_eq!(first.name, "output_norm.weight");
    assert_eq!(first.dims, [1024]);
    assert_eq!(first.tensor_type, GgmlType::F32);

    let token_embd = gguf
        .tensor_info("token_embd.weight")
        .expect("token_embd.weight tensor");
    assert_eq!(token_embd.tensor_type, GgmlType::Q8_0);
}

#[test]
fn parse_errors_on_invalid_magic() {
    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    file.write_all(b"NOPE").expect("write invalid magic");

    let result = GgufFile::parse(file.path());

    assert!(result.is_err());
}

#[test]
fn get_u32_returns_value() {
    let Some(gguf) = load_test_gguf() else {
        return;
    };

    assert_eq!(gguf.get_u32("qwen3.block_count"), Some(28));
}

#[test]
fn tensor_info_finds_by_name() {
    let Some(gguf) = load_test_gguf() else {
        return;
    };

    let tensor = gguf
        .tensor_info("token_embd.weight")
        .expect("token_embd.weight tensor");

    assert_eq!(tensor.dims, [1024, 151669]);
}
