use apxinf_core::{Result, Tensor};

use crate::ascend_walloss::backend::{
    ops::gemm::{gemm_bias_before_rounding, GemmBiasArgs},
    Context, GemmArgs,
};
use crate::ascend_walloss::weights::PatchWeights;

/// Weights for the independently replayable vision patch projection.
pub(in crate::ascend_walloss) struct PatchEmbedding(PatchWeights);

impl PatchEmbedding {
    pub fn load(
        ctx: &Context,
        checkpoint: &crate::ascend_walloss::CheckpointWeights,
    ) -> Result<Self> {
        crate::ascend_walloss::backend::ops::validate_device(ctx)?;
        Ok(Self(PatchWeights::upload(ctx, checkpoint)?))
    }

    pub fn widths(&self) -> [usize; 2] {
        [self.0.features, self.0.width]
    }

    pub fn enqueue(&self, ctx: &Context, patches: &Tensor, output: &mut Tensor) -> Result<()> {
        gemm_bias_before_rounding(
            ctx,
            GemmBiasArgs {
                gemm: GemmArgs::new(patches, &self.0.weight, output),
                bias: &self.0.bias,
            },
        )
    }
}

#[cfg(not(feature = "ascend-950-fusions"))]
pub(super) fn vision(
    math: &super::math::Math<'_>,
    cfg: &crate::ascend_walloss::CheckpointGeometry,
    input: &super::Inputs,
) -> Result<Tensor> {
    use crate::ascend_walloss::backend::ops::pointwise::arithmetic::Unary;
    let v = cfg.vision();
    let base = "model.visual";
    let prefix = format!("{base}.patch_embed.proj");
    let projected = math.linear(&input.patches, &prefix)?;
    let mut x = math.add(&projected, &input.vision_bias)?;
    let rows = x.shape().dims()[0];
    let tnd = (rows, v.num_heads, v.hidden_size / v.num_heads);
    for i in 0..v.depth {
        let prefix = format!("{base}.blocks.{i}");
        let normalized = math.layer_norm(&x, &format!("{prefix}.norm1"))?;
        let qkv = math.linear(&normalized, &format!("{prefix}.attn.qkv"))?;
        let q = math.slice(&qkv, 1, 0, v.hidden_size)?.reshape(tnd)?;
        let k = math
            .slice(&qkv, 1, v.hidden_size, v.hidden_size)?
            .reshape(tnd)?;
        let values = math
            .slice(&qkv, 1, 2 * v.hidden_size, v.hidden_size)?
            .reshape(tnd)?;
        let q = math.rotate(&q, &input.vision_cos, &input.vision_sin)?;
        let k = math.rotate(&k, &input.vision_cos, &input.vision_sin)?;
        let attended = math.attention(&q, &k, &values, &input.vision_mask)?;
        x = math.add(&x, &math.linear(&attended, &format!("{prefix}.attn.proj"))?)?;
        let normalized = math.layer_norm(&x, &format!("{prefix}.norm2"))?;
        let hidden = math.linear(&normalized, &format!("{prefix}.mlp.linear_fc1"))?;
        let hidden = math.unary(Unary::GeluTanh, &hidden)?;
        x = math.add(
            &x,
            &math.linear(&hidden, &format!("{prefix}.mlp.linear_fc2"))?,
        )?;
    }
    let merge = v.spatial_merge_size * v.spatial_merge_size;
    let normalized = math.layer_norm(&x, &format!("{base}.merger.norm"))?;
    let grouped = normalized.reshape((rows / merge, v.hidden_size * merge))?;
    let hidden = math.linear(&grouped, &format!("{base}.merger.linear_fc1"))?;
    let hidden = math.unary(Unary::GeluExact, &hidden)?;
    math.linear(&hidden, &format!("{base}.merger.linear_fc2"))
}
