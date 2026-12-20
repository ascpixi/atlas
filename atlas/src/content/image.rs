use std::path::Path;

use anyhow::{anyhow, Context};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Linear, VarBuilder};
use candle_transformers::models::clip::vision_model::{ClipVisionConfig, ClipVisionTransformer};
use image::imageops::FilterType;
use rayon::ThreadPool;

pub const IMAGE_DIMENSIONS: usize = 512;
pub type ImageVector = [f32; IMAGE_DIMENSIONS];

// The mean and standard deviation of each color channel in the images CLIP was trained on.
const CHANNEL_MEANS: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CHANNEL_DEVIATIONS: [f32; 3] = [0.26862954, 0.261_302_6, 0.275_777_1];

/// Represents the image embedding model.
// Currently clip-vit-base-patch32.
pub struct ImageModel {
    model: ClipVisionTransformer,
    projection: Linear,
    image_size: usize,
    thread_pool: ThreadPool
}

impl ImageModel {
    /// Loads the model.
    pub fn load(directory: &Path) -> anyhow::Result<ImageModel> {
        let weights_path = directory.join("pytorch_model.bin");
        let weights = VarBuilder::from_pth(&weights_path, DType::F32, &Device::Cpu)
            .with_context(|| format!("Could not read {}.", weights_path.display()))?;

        let config = ClipVisionConfig::vit_base_patch32();
        let model = ClipVisionTransformer::new(weights.pp("vision_model"), &config)
            .context("The image model doesn't match its configuration.")?;

        let projection = candle_nn::linear_no_bias(
            config.embed_dim,
            config.projection_dim,
            weights.pp("visual_projection")
        )?;

        Ok(ImageModel {
            model,
            projection,
            image_size: config.image_size,
            thread_pool: super::single_threaded_pool()?
        })
    }

    /// Returns the normalized vector of an encoded image (e.g. a JPEG).
    pub fn embed(&self, encoded: &[u8]) -> anyhow::Result<Box<ImageVector>> {
        let size = self.image_size;

        let pixels = image::load_from_memory(encoded)
            .context("The image is malformed.")?
            .resize_exact(size as u32, size as u32, FilterType::CatmullRom)
            .to_rgb8()
            .into_raw();

        let normalized: Vec<_> = pixels
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                let channel = index % 3;
                (value as f32 / 255.0 - CHANNEL_MEANS[channel]) / CHANNEL_DEVIATIONS[channel]
            })
            .collect();

        let vector = self.thread_pool.install(|| {
            let pixels = Tensor::from_vec(normalized, (1, size, size, 3), &Device::Cpu)?.permute((0, 3, 1, 2))?;
            let vector = self.projection.forward(&self.model.forward(&pixels)?)?.squeeze(0)?;
            let length = vector.sqr()?.sum_all()?.sqrt()?;

            vector.broadcast_div(&length)?.to_vec1::<f32>()
        })?;

        vector.try_into().map_err(|vector: Vec<f32>| {
            anyhow!("The image model has {} dimensions, but we expected {IMAGE_DIMENSIONS}.", vector.len())
        })
    }
}
