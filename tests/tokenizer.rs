use std::io::{ErrorKind, Write};
use std::path::Path;

use pyxis::gguf::{GgufFile, GgufValue};
use pyxis::tokenizer::PyxisTokenizer;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

const TOKENIZER_PATH: &str = "/Users/mizzy/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer.json";

fn load_test_tokenizer() -> Option<PyxisTokenizer> {
    let tokenizer_path = Path::new(TOKENIZER_PATH);
    if !tokenizer_path.exists() {
        return None;
    }

    Some(PyxisTokenizer::load(tokenizer_path).expect("load tokenizer"))
}

#[test]
fn encode_returns_token_ids() {
    let Some(tokenizer) = load_test_tokenizer() else {
        return;
    };

    let token_ids = tokenizer.encode("Hello");

    assert!(!token_ids.is_empty());
}

#[test]
fn decode_roundtrips_with_encode() {
    let Some(tokenizer) = load_test_tokenizer() else {
        return;
    };
    let input = "Hello, Pyxis!";

    let token_ids = tokenizer.encode(input);
    let output = tokenizer.decode(&token_ids);

    assert_eq!(output, input);
}

#[test]
fn encode_empty_string() {
    let Some(tokenizer) = load_test_tokenizer() else {
        return;
    };

    let token_ids = tokenizer.encode("");

    assert!(token_ids.is_empty());
}

#[test]
fn load_returns_error_for_missing_file() {
    let path = Path::new("/tmp/pyxis-missing-tokenizer.json");

    let result = PyxisTokenizer::load(path);

    assert!(result.is_err());
}

fn tiny_gguf() -> GgufFile {
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let mut tokens: Vec<_> = ["[UNK]", "[PAD]", "<s>", "</s>"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    tokens.extend(alphabet.into_iter().map(|c| c.to_string()));
    tokens.extend(["ab", "bc", "ãģ", "ãģĤ"].map(str::to_owned));

    let mut file = tempfile::NamedTempFile::new().expect("create tiny GGUF");
    file.write_all(b"GGUF").unwrap();
    file.write_all(&3u32.to_le_bytes()).unwrap();
    file.write_all(&0u64.to_le_bytes()).unwrap();
    file.write_all(&6u64.to_le_bytes()).unwrap();

    fn write_string(file: &mut impl Write, text: &str) {
        file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        file.write_all(text.as_bytes()).unwrap();
    }

    for (key, text) in [
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "gpt2-small-japanese-char"),
    ] {
        write_string(&mut file, key);
        file.write_all(&8u32.to_le_bytes()).unwrap();
        write_string(&mut file, text);
    }
    for (key, values) in [
        ("tokenizer.ggml.tokens", tokens.as_slice()),
        (
            "tokenizer.ggml.merges",
            &["b c", "a b", "ã ģ", "ãģ Ĥ"].map(str::to_owned),
        ),
    ] {
        write_string(&mut file, key);
        file.write_all(&9u32.to_le_bytes()).unwrap();
        file.write_all(&8u32.to_le_bytes()).unwrap();
        file.write_all(&(values.len() as u64).to_le_bytes())
            .unwrap();
        for value in values {
            write_string(&mut file, value);
        }
    }
    write_string(&mut file, "tokenizer.ggml.token_type");
    file.write_all(&9u32.to_le_bytes()).unwrap();
    file.write_all(&5u32.to_le_bytes()).unwrap();
    file.write_all(&(tokens.len() as u64).to_le_bytes())
        .unwrap();
    for id in 0..tokens.len() {
        file.write_all(&(if id < 4 { 3i32 } else { 1i32 }).to_le_bytes())
            .unwrap();
    }
    write_string(&mut file, "tokenizer.ggml.eos_token_id");
    file.write_all(&4u32.to_le_bytes()).unwrap();
    file.write_all(&2u32.to_le_bytes()).unwrap();
    file.flush().unwrap();
    GgufFile::parse(file.path()).expect("parse tiny GGUF")
}

fn token_id(gguf: &GgufFile, token: &str) -> u32 {
    let GgufValue::Array(tokens) = &gguf.metadata["tokenizer.ggml.tokens"] else {
        panic!("expected token array");
    };
    tokens
        .iter()
        .position(|value| matches!(value, GgufValue::String(text) if text == token))
        .expect("token in test vocabulary") as u32
}

#[test]
fn gguf_uses_merge_rank_instead_of_vocabulary_order() {
    let mut gguf = tiny_gguf();
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).expect("build GGUF tokenizer");
    assert_eq!(
        tokenizer.encode("abc"),
        [token_id(&gguf, "a"), token_id(&gguf, "bc")]
    );

    let GgufValue::Array(merges) = gguf.metadata.get_mut("tokenizer.ggml.merges").unwrap() else {
        panic!("expected merge array");
    };
    merges.swap(0, 1);
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(
        tokenizer.encode("abc"),
        [token_id(&gguf, "ab"), token_id(&gguf, "c")]
    );
}

#[test]
fn gguf_merges_utf8_bytes_and_falls_back_to_individual_bytes() {
    let gguf = tiny_gguf();
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).unwrap();
    let expected = ["ãģĤ", "ãģ", "Ħ", "é", "Ľ", "¨"].map(|token| token_id(&gguf, token));
    assert_eq!(tokenizer.encode("\u{3042}\u{3044}\u{96e8}"), expected);
    assert_eq!(tokenizer.decode(&expected), "\u{3042}\u{3044}\u{96e8}");
}

#[test]
fn gguf_preserves_text_without_adding_bos_or_eos() {
    let gguf = tiny_gguf();
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).unwrap();
    assert!(tokenizer.encode("").is_empty());
    assert_eq!(tokenizer.encode("a"), [token_id(&gguf, "a")]);
    assert_eq!(
        tokenizer.encode(" a\n\t "),
        ["Ġ", "a", "Ċ", "ĉ", "Ġ"].map(|token| token_id(&gguf, token))
    );
    let text = "  ab\r\n\t\u{3042}\u{3000}\u{ff41}e\u{301}  ";
    assert_eq!(tokenizer.decode(&tokenizer.encode(text)), text);
}

#[test]
fn gguf_literal_control_tokens_are_encoded_as_text() {
    let gguf = tiny_gguf();
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).unwrap();
    let text = "</s><s>[UNK][PAD]";
    let expected: Vec<_> = text
        .chars()
        .map(|c| token_id(&gguf, &c.to_string()))
        .collect();
    assert_eq!(tokenizer.encode(text), expected);
    assert!(expected.iter().all(|&id| id >= 4));
    assert_eq!(tokenizer.decode(&expected), text);
}

#[test]
fn gguf_eos_comes_from_vocabulary_and_decode_skips_controls() {
    let mut gguf = tiny_gguf();
    assert_eq!(gguf.get_u32("tokenizer.ggml.eos_token_id"), Some(2));
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tokenizer.eos_token_id(), 3);
    assert_eq!(tokenizer.decode(&[0, 1, 2, token_id(&gguf, "a"), 3]), "a");

    let GgufValue::Array(tokens) = gguf.metadata.get_mut("tokenizer.ggml.tokens").unwrap() else {
        panic!("expected token array");
    };
    tokens.swap(1, 3);
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tokenizer.eos_token_id(), 1);
}

#[test]
fn gguf_unknown_pieces_contribute_no_ids() {
    let mut gguf = tiny_gguf();
    let space_id = token_id(&gguf, "Ġ") as usize;
    let GgufValue::Array(tokens) = gguf.metadata.get_mut("tokenizer.ggml.tokens").unwrap() else {
        panic!("expected token array");
    };
    tokens[space_id] = GgufValue::String("unused".to_owned());
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(
        tokenizer.encode(" a b "),
        [token_id(&gguf, "a"), token_id(&gguf, "b")]
    );
    assert!(tokenizer.encode(" ").is_empty());
}

fn assert_invalid_gguf(gguf: &GgufFile) {
    let error = PyxisTokenizer::from_gguf(gguf)
        .err()
        .expect("reject invalid tokenizer metadata");
    assert_eq!(error.kind(), ErrorKind::InvalidData, "{error}");
}

#[test]
fn gguf_rejects_missing_or_wrongly_typed_metadata() {
    for key in [
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.token_type",
    ] {
        let mut gguf = tiny_gguf();
        let original = gguf.metadata.remove(key).unwrap();
        assert_invalid_gguf(&gguf);
        gguf.metadata.insert(key.to_owned(), GgufValue::U32(1));
        assert_invalid_gguf(&gguf);
        if let GgufValue::Array(mut values) = original {
            values[0] = GgufValue::Bool(false);
            gguf.metadata
                .insert(key.to_owned(), GgufValue::Array(values));
            assert_invalid_gguf(&gguf);
        }
    }
}

#[test]
fn gguf_rejects_unsupported_model_or_pre_tokenizer() {
    for (key, value) in [
        ("tokenizer.ggml.model", "llama"),
        ("tokenizer.ggml.pre", "gpt2"),
    ] {
        let mut gguf = tiny_gguf();
        gguf.metadata
            .insert(key.to_owned(), GgufValue::String(value.to_owned()));
        assert_invalid_gguf(&gguf);
    }
}

#[test]
fn gguf_rejects_malformed_or_out_of_vocabulary_merges() {
    for merge in [
        "",
        "a",
        "a ",
        " b",
        "a  b",
        "a b c",
        "a\tb",
        "a\nb",
        "missing b",
        "a missing",
        "a c",
    ] {
        let mut gguf = tiny_gguf();
        gguf.metadata.insert(
            "tokenizer.ggml.merges".to_owned(),
            GgufValue::Array(vec![GgufValue::String(merge.to_owned())]),
        );
        assert_invalid_gguf(&gguf);
    }
}

#[test]
fn gguf_rejects_duplicate_tokens_and_missing_eos() {
    for (id, replacement) in [(4, "[UNK]"), (3, "missing-eos")] {
        let mut gguf = tiny_gguf();
        let GgufValue::Array(tokens) = gguf.metadata.get_mut("tokenizer.ggml.tokens").unwrap()
        else {
            panic!("expected token array");
        };
        tokens[id] = GgufValue::String(replacement.to_owned());
        assert_invalid_gguf(&gguf);
    }
}

#[test]
fn gguf_rejects_mismatched_or_unsupported_token_types() {
    for types in [vec![GgufValue::I32(3)], vec![GgufValue::I32(2); 264]] {
        let mut gguf = tiny_gguf();
        gguf.metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            GgufValue::Array(types),
        );
        assert_invalid_gguf(&gguf);
    }
}

#[test]
fn tokenizer_json_keeps_qwen3_eos_and_special_token_behavior() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(br#"{
        "added_tokens": [{"id": 1, "content": "<special>", "special": true,
                          "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}],
        "model": {"type": "BPE", "vocab": {"a": 0, "<special>": 1}, "merges": []}
    }"#).unwrap();
    let tokenizer = PyxisTokenizer::load(file.path()).unwrap();
    assert_eq!(tokenizer.eos_token_id(), 151_645);
    assert_eq!(tokenizer.encode("a<special>"), [0, 1]);
    assert_eq!(tokenizer.decode(&[0, 1]), "a");
}

#[test]
#[ignore = "requires PYXIS_ZENZ_GGUF"]
fn zenz_gguf_matches_llama_cpp() {
    let path = std::env::var_os("PYXIS_ZENZ_GGUF")
        .expect("set PYXIS_ZENZ_GGUF to the zenz-v3.2-small GGUF file to run this test");
    let gguf = GgufFile::parse(Path::new(&path)).expect("parse zenz GGUF");
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).expect("build zenz tokenizer");
    assert_eq!(tokenizer.eos_token_id(), 3);
    for (text, expected) in [
        (
            "\u{EE02}\u{7a7a}\u{304c}\u{3069}\u{3093}\u{3088}\u{308a}\u{3068}\u{66c7}\u{3063}\u{3066}\u{304d}\u{305f}\u{3002}\u{EE00}\u{30a2}\u{30e1}\u{30ac}\u{30d5}\u{30ea}\u{30bd}\u{30a6}\u{30c7}\u{30b9}\u{EE01}",
            vec![
                172, 120, 204, 862, 254, 317, 285, 293, 265, 247, 2795, 261, 245, 282, 249, 248,
                172, 120, 202, 298, 381, 643, 338, 296, 647, 400, 406, 271, 172, 120, 203,
            ],
        ),
        (
            "\u{EE00}\u{30cb}\u{30e2}\u{30c4}\u{30f2}\u{30cf}\u{30b3}\u{30d6}\u{EE01}",
            vec![
                172, 120, 202, 444, 523, 579, 2661, 623, 363, 426, 172, 120, 203,
            ],
        ),
        (
            "\u{96e8}\u{304c}\u{964d}\u{308a}\u{305d}\u{3046}\u{3067}\u{3059}",
            vec![1530, 254, 1129, 265, 300, 266, 246, 255],
        ),
        (
            "Hello, World 123\u{3000}\u{ff41}\u{ff01}\u{ff1f}\u{9435}\u{1f363}",
            vec![
                43, 72, 79, 79, 82, 15, 58, 82, 85, 79, 71, 20, 21, 22, 567, 2737, 469, 608, 3918,
                3690, 100,
            ],
        ),
    ] {
        assert_eq!(tokenizer.encode(text), expected, "{text}");
    }
    let sentence = "\u{96e8}\u{304c}\u{964d}\u{308a}\u{305d}\u{3046}\u{3067}\u{3059}";
    assert_eq!(tokenizer.decode(&tokenizer.encode(sentence)), sentence);

    let GgufValue::Array(tokens) = &gguf.metadata["tokenizer.ggml.tokens"] else {
        panic!("expected zenz token array");
    };
    assert!(
        !tokens
            .iter()
            .any(|value| matches!(value, GgufValue::String(token) if token.contains('Ġ')))
    );
    assert!(tokenizer.encode(" ").is_empty());
    assert_eq!(
        tokenizer.decode(&tokenizer.encode("Hello, World 123")),
        "Hello,World123"
    );
}
