use apxinf_core::{DType, Result, Tensor};

use super::{
    math::Math,
    prefill::{qkv, Kv},
    Inputs,
};
use crate::ascend_walloss::{backend::ops::pointwise::arithmetic::Unary, CheckpointGeometry};

fn condition(math: &Math<'_>, time_embedding: &Tensor) -> Result<Tensor> {
    let name = "model.action_processor";
    let first = math.unary(
        Unary::Silu,
        &math.linear(time_embedding, &format!("{name}.time_mlp_in"))?,
    )?;
    let second = math.unary(
        Unary::Silu,
        &math.linear(&first, &format!("{name}.time_mlp_out"))?,
    )?;
    math.cast(&second, DType::BF16)
}

fn adarms(
    math: &Math<'_>,
    x: &Tensor,
    cond: &Tensor,
    name: &str,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let width = x.shape().dims()[1];
    let modulation = math.linear(cond, &format!("{name}.dense"))?;
    let scale = math.cast(&math.slice(&modulation, 1, 0, width)?, DType::F32)?;
    let shift = math.cast(&math.slice(&modulation, 1, width, width)?, DType::F32)?;
    let gate = math.slice(&modulation, 1, 2 * width, width)?;
    let normed = math.rms(x, math.weights.get("ones.adarms")?, eps)?;
    let scale = math.unary(Unary::AddScalar(1.0), &scale)?;
    let result = math.add(&math.mul(&normed, &scale)?, &shift)?;
    Ok((math.cast(&result, DType::BF16)?, gate))
}

fn pin(math: &Math<'_>, x: &Tensor, input: &Inputs) -> Result<Tensor> {
    let Some(prefix) = &input.pinned else {
        return Ok(x.clone());
    };
    let rows = x.shape().dims()[0];
    let delay = prefix.shape().dims()[0];
    if delay == rows {
        return Ok(prefix.clone());
    }
    math.cat(&[prefix, &math.slice(x, 0, delay, rows - delay)?], 0)
}

pub(super) fn action(
    math: &Math<'_>,
    cfg: &CheckpointGeometry,
    input: &Inputs,
    cache: &mut [Option<Kv>],
) -> Result<Tensor> {
    let head = "model.action_processor";
    let language = "model.language_model";
    let eps = cfg.text().rms_norm_eps;
    let horizon = input.noise.shape().dims()[0];
    let prompt_capacity = input.token_ids.numel();
    let delay = input
        .pinned
        .as_ref()
        .map_or(0, |value| value.shape().dims()[0]);
    let pinned_time = condition(
        math,
        &math.slice(&input.times, 0, cfg.flow_steps().len(), 1)?,
    )?;
    let padding = math.sub(&input.padding_action, &input.noise)?;
    let padding = math.mul(&padding, &input.uncommanded)?;
    let mut z = input.noise.clone();
    for (step, flow) in cfg.flow_steps().iter().enumerate() {
        let step_condition = condition(math, &math.slice(&input.times, 0, step, 1)?)?;
        let cond = if delay == 0 {
            step_condition
        } else {
            let rows = (0..horizon)
                .map(|i| {
                    if i < delay {
                        &pinned_time
                    } else {
                        &step_condition
                    }
                })
                .collect::<Vec<_>>();
            math.cat(&rows, 0)?
        };
        z = pin(math, &z, input)?;
        let combined = math.cat(&[&z, &input.dof], 1)?;
        let mut x = math.cast(&math.linear(&combined, &format!("{head}.w1"))?, DType::BF16)?;
        for (index, layer_cache) in cache.iter_mut().enumerate() {
            let name = format!("{language}.layers.{index}");
            let (normed, gate) = adarms(
                math,
                &x,
                &cond,
                &format!("{name}.input_layernorm_action"),
                eps,
            )?;
            let mixed = if let Some(layer_cache) = layer_cache {
                let name = format!("{name}.self_attn");
                let qkv = qkv(
                    math,
                    &normed,
                    &name,
                    "_action",
                    cfg,
                    &input.action_cos,
                    &input.action_sin,
                )?;
                layer_cache.write(math, prompt_capacity, &qkv.kv)?;
                let y = math.attention(
                    &qkv.query,
                    &layer_cache.key,
                    &layer_cache.value,
                    &input.action_mask,
                )?;
                let output_gate = math.unary(Unary::Sigmoid, &qkv.gate)?;
                math.linear(
                    &math.mul(&y, &output_gate)?,
                    &format!("{name}.o_proj_action"),
                )?
            } else {
                normed
            };
            x = math.add(&x, &math.mul(&mixed, &gate)?)?;
            let (normed, gate) = adarms(
                math,
                &x,
                &cond,
                &format!("{name}.post_attention_layernorm_action"),
                eps,
            )?;
            let mlp = math.mlp(
                &normed,
                &format!("{name}.mlp_action_expert"),
                cfg.action().action_mlp_intermediate_size,
            )?;
            x = math.add(&x, &math.mul(&mlp, &gate)?)?;
        }
        let (normed, _) = adarms(math, &x, &cond, &format!("{language}.norm_action"), eps)?;
        let velocity = math.cast(
            &math.linear(&normed, &format!("{head}.action_proj_back"))?,
            DType::F32,
        )?;
        let velocity = math.add(&math.mul(&velocity, &input.dof)?, &padding)?;
        let displacement = math.unary(Unary::MultiplyScalar(flow.delta), &velocity)?;
        z = math.add(&z, &displacement)?;
    }
    pin(math, &z, input)
}
