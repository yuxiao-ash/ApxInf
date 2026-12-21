use apxinf_core::{DType, Error, Result, Tensor};

use super::super::{
    backend::{
        ops::{attention::AttentionVisibility, linear_attention::GatedDeltaRule},
        Context,
    },
    CheckpointGeometry,
};
use super::{
    action::action,
    math::Math,
    prefill::{prefill, Kv},
    vision::vision,
};

pub(in super::super) struct Inputs {
    pub patches: Tensor,
    pub image_spans: Vec<(usize, usize)>,
    pub vision_bias: Tensor,
    pub vision_cos: Tensor,
    pub vision_sin: Tensor,
    pub vision_mask: AttentionVisibility,
    pub token_ids: Tensor,
    pub prompt_live: Tensor,
    pub prompt_cos: Tensor,
    pub prompt_sin: Tensor,
    pub prompt_mask: AttentionVisibility,
    pub conv_zero: Tensor,
    pub action_cos: Tensor,
    pub action_sin: Tensor,
    pub action_mask: AttentionVisibility,
    pub noise: Tensor,
    pub dof: Tensor,
    pub uncommanded: Tensor,
    pub padding_action: Tensor,
    pub pinned: Option<Tensor>,
    pub times: Tensor,
}

/// Allocate one prompt + action cache pair for each full-attention layer.
pub(in super::super) fn prepare_kv(
    ctx: &Context,
    cfg: &CheckpointGeometry,
    prompt: usize,
    horizon: usize,
) -> Result<Vec<Option<Kv>>> {
    let text = cfg.text();
    let rows = prompt
        .checked_add(horizon)
        .ok_or(Error::Contract("Nano KV row count overflow"))?;
    let dims = (rows, text.num_key_value_heads, text.head_dim);
    rows.checked_mul(text.num_key_value_heads)
        .and_then(|n| n.checked_mul(text.head_dim))
        .and_then(|n| n.checked_mul(DType::BF16.size_in_bytes()))
        .ok_or(Error::Contract("Nano KV allocation overflow"))?;
    let allocate = || ctx.allocate_output(dims.into(), DType::BF16);
    text.layer_types
        .iter()
        .map(|kind| match kind {
            super::super::LayerKind::LinearAttention => Ok(None),
            super::super::LayerKind::FullAttention => Ok(Some(Kv {
                key: allocate()?,
                value: allocate()?,
            })),
        })
        .collect()
}

pub(in super::super) fn forward(
    math: &Math<'_>,
    cfg: &CheckpointGeometry,
    inputs: &Inputs,
    recurrence: &mut GatedDeltaRule<'_>,
    cache: &mut [Option<Kv>],
) -> Result<Tensor> {
    let vision = vision(math, cfg, inputs)?;
    prefill(math, cfg, inputs, &vision, recurrence, cache)?;
    action(math, cfg, inputs, cache)
}
