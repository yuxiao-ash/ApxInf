use apxinf_core::{DType, Error, Result, Tensor};

use super::{
    action::action,
    math::Math,
    prefill::{prefill, Kv},
    vision::vision,
    Inputs,
};
use crate::ascend_walloss::{
    backend::{ops::linear_attention::GatedDeltaRule, Context},
    weights::DeviceWeights,
    CheckpointGeometry, LayerKind,
};

/// Allocate one prompt + action cache pair for each full-attention layer.
fn prepare_kv(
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
            LayerKind::LinearAttention => Ok(None),
            LayerKind::FullAttention => Ok(Some(Kv {
                key: allocate()?,
                value: allocate()?,
            })),
        })
        .collect()
}

pub(in crate::ascend_walloss::model) struct PreparedBlocks<'a> {
    math: Math<'a>,
    cfg: &'a CheckpointGeometry,
    recurrence: GatedDeltaRule<'a>,
    cache: Vec<Option<Kv>>,
}

impl<'a> PreparedBlocks<'a> {
    pub fn prepare(
        ctx: &'a Context,
        weights: &'a DeviceWeights,
        cfg: &'a CheckpointGeometry,
        prompt: usize,
        horizon: usize,
    ) -> Result<Self> {
        let text = cfg.text();
        Ok(Self {
            math: Math { ctx, weights },
            cfg,
            recurrence: GatedDeltaRule::prepare(
                ctx,
                prompt,
                text.linear_num_key_heads,
                text.linear_num_value_heads,
            )?,
            cache: prepare_kv(ctx, cfg, prompt, horizon)?,
        })
    }

    pub fn forward(&mut self, inputs: &Inputs) -> Result<Tensor> {
        let vision = vision(&self.math, self.cfg, inputs)?;
        prefill(
            &self.math,
            self.cfg,
            inputs,
            &vision,
            &mut self.recurrence,
            &mut self.cache,
        )?;
        action(&self.math, self.cfg, inputs, &mut self.cache)
    }
}
