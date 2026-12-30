use crate::gguf::{GgufFile, GgufValue, invalid_data};
use std::io;
use std::path::Path;
use tokenizers::AddedToken;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

const QWEN3_EOS_TOKEN_ID: u32 = 151_645;

pub struct PyxisTokenizer {
    inner: tokenizers::Tokenizer,
    eos_token_id: u32,
}

impl PyxisTokenizer {
    pub fn load(path: &Path) -> io::Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path).map_err(io::Error::other)?;
        Ok(Self {
            inner,
            eos_token_id: QWEN3_EOS_TOKEN_ID,
        })
    }

    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        for (key, expected) in [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "gpt2-small-japanese-char"),
        ] {
            if gguf.get_str(key) != Some(expected) {
                return Err(invalid_data(format!("GGUF {key} must be {expected:?}")));
            }
        }

        let tokens = gguf_strings(gguf, "tokenizer.ggml.tokens")?;
        let token_types = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(types)) if types.len() == tokens.len() => types,
            _ => {
                return Err(invalid_data(
                    "GGUF tokenizer.ggml.token_type must match tokens",
                ));
            }
        };
        let mut vocab = Vocab::with_capacity(tokens.len());
        let mut controls = Vec::new();
        for (id, (token, token_type)) in tokens.iter().zip(token_types).enumerate() {
            let id = u32::try_from(id).map_err(invalid_data)?;
            if vocab.insert((*token).to_owned(), id).is_some() {
                return Err(invalid_data(format!("duplicate GGUF token: {token:?}")));
            }
            match token_type {
                GgufValue::I32(1) => {}
                GgufValue::I32(3) => controls.push(AddedToken::from(*token, true)),
                _ => return Err(invalid_data(format!("invalid GGUF token type at id {id}"))),
            }
        }

        // zenz's metadata incorrectly uses <s> (2) as EOS; its output ends with </s>.
        let eos_token_id = *vocab
            .get("</s>")
            .ok_or_else(|| invalid_data("GGUF vocabulary is missing </s>"))?;
        let merges = gguf_strings(gguf, "tokenizer.ggml.merges")?
            .into_iter()
            .map(|merge| {
                let (left, right) = merge
                    .split_once(' ')
                    .ok_or_else(|| invalid_data(format!("malformed GGUF merge: {merge:?}")))?;
                Ok((left.to_owned(), right.to_owned()))
            })
            .collect::<io::Result<Vec<_>>>()?;

        // Bytes missing from the vocabulary (zenz's ASCII space and newline) emit no IDs, as in llama.cpp.
        // The only known difference is that missing bytes don't stop neighbouring merges; in zenz,
        // this can only affect unassigned or private-use characters at U+80000 and above.
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(invalid_data)?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(ByteLevel::new(false, false, true)));
        inner.with_decoder(Some(ByteLevel::default()));
        // Skip controls when decoding, but encode their literal spellings as ordinary text.
        inner.add_special_tokens(&controls);
        inner.set_encode_special_tokens(true);

        Ok(Self {
            inner,
            eos_token_id,
        })
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.try_encode(text).unwrap()
    }

    pub(crate) fn try_encode(&self, text: &str) -> io::Result<Vec<u32>> {
        self.inner
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(io::Error::other)
    }

    pub fn decode(&self, token_ids: &[u32]) -> String {
        self.inner.decode(token_ids, true).unwrap()
    }
}

pub(crate) fn gguf_strings<'a>(gguf: &'a GgufFile, key: &str) -> io::Result<Vec<&'a str>> {
    let Some(GgufValue::Array(values)) = gguf.metadata.get(key) else {
        return Err(invalid_data(format!("GGUF {key} must be a string array")));
    };
    values
        .iter()
        .map(|value| match value {
            GgufValue::String(text) => Ok(text.as_str()),
            _ => Err(invalid_data(format!("GGUF {key} must be a string array"))),
        })
        .collect()
}
