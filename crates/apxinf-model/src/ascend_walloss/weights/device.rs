use apxinf_core::{Error, Result, Tensor};

use super::super::backend::{upload, Context};
use super::CheckpointWeights;

pub(in super::super) struct PatchWeights {
    pub weight: Tensor,
    pub bias: Tensor,
    pub features: usize,
    pub width: usize,
}

impl PatchWeights {
    pub fn upload(ctx: &Context, checkpoint: &CheckpointWeights) -> Result<Self> {
        let weight = checkpoint
            .get("model.visual.patch_embed.proj.weight")
            .ok_or(Error::Contract("Nano patch weight is required"))?;
        let bias = checkpoint
            .get("model.visual.patch_embed.proj.bias")
            .ok_or(Error::Contract("Nano patch bias is required"))?;
        let &[width, features] = weight.shape().dims() else {
            return Err(Error::Contract("Nano patch projection must be a matrix"));
        };
        let source = weight.as_bf16()?;
        let mut transposed = Vec::with_capacity(source.len());
        for column in 0..features {
            transposed.extend(source.chunks_exact(features).map(|row| row[column]));
        }
        Ok(Self {
            weight: upload(ctx, &Tensor::from_bf16((features, width), &transposed)?)?,
            bias: upload(ctx, bias)?,
            features,
            width,
        })
    }
}

#[cfg(not(feature = "ascend-950-fusions"))]
pub(in super::super) struct DeviceWeights(std::collections::HashMap<String, Tensor>);

#[cfg(not(feature = "ascend-950-fusions"))]
impl DeviceWeights {
    pub fn load(ctx: &Context, checkpoint: &CheckpointWeights) -> Result<Self> {
        let mut tensors = std::collections::HashMap::new();
        for (key, value) in checkpoint.tensors() {
            if key == "model.visual.pos_embed.weight" {
                continue;
            }
            let data = if value.ndim() == 2 && !key.ends_with("embed_tokens.weight") {
                let transpose = value.transpose_last_two()?;
                if value.dtype() == apxinf_core::DType::BF16 {
                    let values = transpose
                        .to_f32_vec()?
                        .into_iter()
                        .map(half::bf16::from_f32)
                        .collect::<Vec<_>>();
                    Tensor::from_bf16(transpose.shape().clone(), &values)?
                } else {
                    transpose
                }
            } else {
                value.clone()
            };
            tensors.insert(key.to_owned(), upload(ctx, &data)?);
        }
        let width = checkpoint.geometry().text().linear_key_head_dim;
        let ones = vec![half::bf16::ONE; width];
        tensors.insert(
            "ones.sum".into(),
            upload(ctx, &Tensor::from_bf16((width, 1), &ones)?)?,
        );
        tensors.insert(
            "ones.delta_norm".into(),
            upload(ctx, &Tensor::from_f32(vec![width], &vec![1.0; width])?)?,
        );
        let width = checkpoint.geometry().action().action_hidden_size;
        tensors.insert(
            "ones.adarms".into(),
            upload(ctx, &Tensor::from_f32(vec![width], &vec![1.0; width])?)?,
        );
        Ok(Self(tensors))
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.optional(name)
            .ok_or_else(|| Error::Other(format!("missing device Nano weight {name}")))
    }

    pub fn optional(&self, name: &str) -> Option<&Tensor> {
        self.0.get(name)
    }
}
