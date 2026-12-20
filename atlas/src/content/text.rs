use std::path::Path;

use anyhow::{anyhow, Context};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use rayon::{ThreadPool, ThreadPoolBuilder};
use tokenizers::{Tokenizer, TruncationParams};

pub const TEXT_DIMENSIONS: usize = 384;
pub type TextVector = [f32; TEXT_DIMENSIONS];

/// The most tokens we read from a single post.
const MAX_TOKENS: usize = 128;

/// The most characters we read from a single post.
const MAX_CHARACTERS: usize = 500;

/// Posts that don't have a lot of text are similar to almost everything, so we ignore them.
const MIN_LETTERS: usize = 25;

/// Represents the text embedding model.
// Currently multilingual-e5-small.
pub struct TextModel {
    model: BertModel,
    tokenizer: Tokenizer,

    /// By default, `candle` uses all cores. We only want to use one.
    thread_pool: ThreadPool
}

impl TextModel {
    /// Loads the model.
    pub fn load(directory: &Path) -> anyhow::Result<TextModel> {
        let config_path = directory.join("config.json");
        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(&config_path).with_context(|| format!("Could not read {}.", config_path.display()))?
        ).with_context(|| format!("{} is malformed.", config_path.display()))?;

        let weights_path = directory.join("model.safetensors");
        let weights = candle_core::safetensors::load(&weights_path, &Device::Cpu)
            .with_context(|| format!("Could not read {}.", weights_path.display()))?;

        let model = BertModel::load(VarBuilder::from_tensors(weights, DType::F32, &Device::Cpu), &config)
            .context("The text model doesn't match its configuration.")?;

        let tokenizer_path = directory.join("tokenizer.json");
        let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|err| anyhow!("Could not load {}: {err}", tokenizer_path.display()))?;

        tokenizer
            .with_truncation(Some(TruncationParams { max_length: MAX_TOKENS, ..Default::default() }))
            .map_err(|err| anyhow!("Could not set up the tokenizer: {err}"))?;

        let thread_pool = ThreadPoolBuilder::new().num_threads(1).build()?;

        Ok(TextModel { model, tokenizer, thread_pool })
    }

    /// Returns the normalized vector of the given text, or `None` if it's too short.
    pub fn embed(&self, text: &str) -> anyhow::Result<Option<Box<TextVector>>> {
        let text = clean(text);
        if text.chars().filter(|char| char.is_alphabetic()).count() < MIN_LETTERS {
            return Ok(None);
        }

        // multilingual-e5-small expects every text to start with either "query: " or "passage: "
        let input: String = "query: ".chars().chain(text.chars().take(MAX_CHARACTERS)).collect();
        let encoding = self.tokenizer
            .encode(input, true)
            .map_err(|err| anyhow!("Could not tokenize a post: {err}"))?;

        let vector = self.thread_pool.install(|| self.run(encoding.get_ids()))?;
        Ok(Some(vector))
    }

    fn run(&self, tokens: &[u32]) -> anyhow::Result<Box<TextVector>> {
        let tokens = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
        let mean = self.model
            .forward(&tokens, &tokens.zeros_like()?, None)?
            .squeeze(0)?
            .mean(0)?;

        let length = mean.sqr()?.sum_all()?.sqrt()?;
        let vector = mean.broadcast_div(&length)?.to_vec1::<f32>()?;

        vector.try_into().map_err(|vector: Vec<f32>| {
            anyhow!("The text model has {} dimensions, but we expected {TEXT_DIMENSIONS}.", vector.len())
        })
    }
}

/// Cleans up a piece of text for embedding.
fn clean(text: &str) -> String {
    let words: Vec<_> = text
        .split_whitespace()
        .map(|word| {
            let link_start = ["http://", "https://"].iter().filter_map(|scheme| word.find(scheme)).min();
            &word[..link_start.unwrap_or(word.len())]
        })
        .filter(|word| !word.is_empty())
        .collect();

    words.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_links() {
        assert_eq!(clean("look  at\nthis: https://soggy.cat/github/ (http://soggy.cat) wow"), "look at this: ( wow");
    }
}
