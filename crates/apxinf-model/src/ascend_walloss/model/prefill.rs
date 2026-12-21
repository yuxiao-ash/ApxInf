use apxinf_core::{DType, Error, Result, Tensor};

use super::super::{backend::ops, CheckpointGeometry, LayerKind};
use super::{math::Math, model::Inputs};
use ops::{
    linear_attention::{GatedDeltaRule, GatedDeltaRuleArgs},
    pointwise::arithmetic::Unary,
};

pub(in super::super) struct Kv {
    pub key: Tensor,
    pub value: Tensor,
}

impl Kv {
    pub(super) fn write(&mut self, math: &Math<'_>, start: usize, rows: &Self) -> Result<()> {
        ops::cache::write_rows(math.ctx, &mut self.key, start, &rows.key)?;
        ops::cache::write_rows(math.ctx, &mut self.value, start, &rows.value)
    }
}

pub(super) struct Qkv {
    pub query: Tensor,
    pub kv: Kv,
    pub gate: Tensor,
}

pub(super) fn qkv(
    math: &Math<'_>,
    x: &Tensor,
    name: &str,
    suffix: &str,
    geometry: &CheckpointGeometry,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Qkv> {
    let cfg = geometry.text();
    let rows = x.shape().dims()[0];
    let width = cfg.head_dim;
    let q = math
        .linear(x, &format!("{name}.q_proj{suffix}"))?
        .reshape((rows, cfg.num_attention_heads, 2 * width))?;
    let gate = math
        .slice(&q, 2, width, width)?
        .reshape((rows, cfg.num_attention_heads * width))?;
    let q = math.slice(&q, 2, 0, width)?;
    let k = math
        .linear(x, &format!("{name}.k_proj{suffix}"))?
        .reshape((rows, cfg.num_key_value_heads, width))?;
    let v = math
        .linear(x, &format!("{name}.v_proj{suffix}"))?
        .reshape((rows, cfg.num_key_value_heads, width))?;
    let norm_rotate = |x: &Tensor, part: &str| {
        let w = math
            .weights
            .get(&format!("{name}.{part}_norm{suffix}.weight"))?;
        let normed = math.rms(&x.reshape((x.numel() / width, width))?, w, cfg.rms_norm_eps)?;
        let normed = math
            .cast(&normed, DType::BF16)?
            .reshape(x.shape().clone())?;
        math.rotate(&normed, cos, sin)
    };
    Ok(Qkv {
        query: norm_rotate(&q, "q")?,
        kv: Kv {
            key: norm_rotate(&k, "k")?,
            value: v,
        },
        gate,
    })
}

fn l2(math: &Math<'_>, input: &Tensor) -> Result<Tensor> {
    let width = *input
        .shape()
        .dims()
        .last()
        .expect("rank checked at device admission");
    let x = input.reshape((input.numel() / width, width))?;
    let squared = math.mul(&x, &x)?;
    let norm = math.matmul(&squared, math.weights.get("ones.sum")?)?;
    let norm = math.unary(Unary::AddScalar(1e-6), &norm)?;
    let norm = math.unary(Unary::Rsqrt, &norm)?;
    math.mul(&x, &norm)?.reshape(input.shape().clone())
}

fn causal_convolution(
    math: &Math<'_>,
    x: &Tensor,
    filter: &Tensor,
    zero: &Tensor,
) -> Result<Tensor> {
    let rows = x.shape().dims()[0];
    let channels = x.shape().dims()[1];
    let taps = filter.shape().dims()[2];
    let x = math.cast(x, DType::F32)?;
    let filter = math.cast(filter, DType::F32)?;
    let mut total = None;
    for delay in 0..taps.min(rows) {
        let input = if delay == 0 {
            x.clone()
        } else {
            math.cat(
                &[
                    &math.slice(zero, 0, 0, delay)?,
                    &math.slice(&x, 0, 0, rows - delay)?,
                ],
                0,
            )?
        };
        let filter = math
            .slice(&filter, 2, taps - delay - 1, 1)?
            .reshape((1, channels))?;
        let value = math.mul(&input, &filter)?;
        total = Some(match total {
            Some(acc) => math.add(&acc, &value)?,
            None => value,
        });
    }
    let total = total.ok_or(Error::Contract("empty Nano convolution"))?;
    math.unary(Unary::Silu, &math.cast(&total, DType::BF16)?)
}

fn delta(
    math: &Math<'_>,
    x: &Tensor,
    name: &str,
    input: &Inputs,
    cfg: &CheckpointGeometry,
    recurrence: &mut GatedDeltaRule<'_>,
) -> Result<Tensor> {
    let cfg = cfg.text();
    let rows = x.shape().dims()[0];
    let heads = cfg.linear_num_value_heads;
    let width = cfg.linear_value_head_dim;
    let channels = heads * width;
    let x = math.mul(x, &input.prompt_live)?;
    let projected = math.linear(&x, &format!("{name}.in_proj_qkv"))?;
    let qkv = causal_convolution(
        math,
        &projected,
        math.weights.get(&format!("{name}.conv1d.weight"))?,
        &input.conv_zero,
    )?;
    let tnd = (rows, heads, width);
    let q = l2(math, &math.slice(&qkv, 1, 0, channels)?.reshape(tnd)?)?;
    let k = l2(
        math,
        &math.slice(&qkv, 1, channels, channels)?.reshape(tnd)?,
    )?;
    let v = math.slice(&qkv, 1, 2 * channels, channels)?.reshape(tnd)?;
    let beta = math.unary(
        Unary::Sigmoid,
        &math.linear(&x, &format!("{name}.in_proj_b"))?,
    )?;
    let a = math.cast(&math.linear(&x, &format!("{name}.in_proj_a"))?, DType::F32)?;
    let dt = math.cast(math.weights.get(&format!("{name}.dt_bias"))?, DType::F32)?;
    let a = math.add(&a, &dt)?;
    // Stable softplus, matching the linear branch of the reference up to
    // the F32 rounding error for large positive arguments.
    let abs = math.unary(Unary::Abs, &a)?;
    let positive = math.unary(Unary::MultiplyScalar(0.5), &math.add(&a, &abs)?)?;
    let minus_abs = math.unary(Unary::MultiplyScalar(-1.0), &abs)?;
    let exp = math.unary(Unary::Exp, &minus_abs)?;
    let exp_one = math.unary(Unary::AddScalar(1.0), &exp)?;
    let softplus = math.add(&positive, &math.unary(Unary::Log, &exp_one)?)?;
    let decay = math.cast(math.weights.get(&format!("{name}.A_log"))?, DType::F32)?;
    let decay = math.unary(
        Unary::MultiplyScalar(-1.0),
        &math.unary(Unary::Exp, &decay)?,
    )?;
    let log_decay = math.mul(&softplus, &decay)?;
    let mut output = math.output(tnd, DType::BF16)?;
    recurrence.enqueue(GatedDeltaRuleArgs {
        query: &q,
        key: &k,
        value: &v,
        beta: &beta,
        log_decay: &log_decay,
        output: &mut output,
    })?;
    let normalized = output.reshape((rows * heads, width))?;
    let weight = math.weights.get(&format!("{name}.norm.weight"))?;
    let normalized = math.rms(
        &normalized,
        math.weights.get("ones.delta_norm")?,
        cfg.rms_norm_eps,
    )?;
    let normalized = math.mul(&math.cast(&normalized, DType::BF16)?, weight)?;
    let gate = math
        .linear(&x, &format!("{name}.in_proj_z"))?
        .reshape((rows * heads, width))?;
    let gate = math.unary(Unary::Silu, &math.cast(&gate, DType::F32)?)?;
    let y = math.mul(&math.cast(&normalized, DType::F32)?, &gate)?;
    math.linear(
        &math.cast(&y, DType::BF16)?.reshape((rows, channels))?,
        &format!("{name}.out_proj"),
    )
}

pub(super) fn prefill(
    math: &Math<'_>,
    cfg: &CheckpointGeometry,
    input: &Inputs,
    vision: &Tensor,
    recurrence: &mut GatedDeltaRule<'_>,
    cache: &mut [Option<Kv>],
) -> Result<()> {
    let table = math
        .weights
        .get("model.language_model.embed_tokens.weight")?;
    let rows = input.token_ids.numel();
    let width = cfg.text().hidden_size;
    let mut text = math.output((rows, width), DType::BF16)?;
    ops::gather::lookup(math.ctx, table, &input.token_ids, &mut text)?;
    let mut cursor = 0;
    let mut visual_cursor = 0;
    let mut pieces = Vec::with_capacity(input.image_spans.len() * 2 + 1);
    for &(start, count) in &input.image_spans {
        if start > cursor {
            pieces.push(math.slice(&text, 0, cursor, start - cursor)?);
        }
        pieces.push(math.slice(vision, 0, visual_cursor, count)?);
        cursor = start + count;
        visual_cursor += count;
    }
    if cursor < rows {
        pieces.push(math.slice(&text, 0, cursor, rows - cursor)?);
    }
    let mut x = math.cat(&pieces.iter().collect::<Vec<_>>(), 0)?;
    let last = cfg
        .prompt_kv_layers()
        .last()
        .ok_or(Error::Contract("missing full-attention layer"))?;
    for (index, kind) in cfg.text().layer_types.iter().take(last + 1).enumerate() {
        let head = format!("model.language_model.layers.{index}");
        let eps = cfg.text().rms_norm_eps;
        let normalize = |x: &Tensor, norm: &str| {
            let w = math.weights.get(&format!("{head}.{norm}.weight"))?;
            math.cast(&math.rms(x, w, eps)?, DType::BF16)
        };
        let n = normalize(&x, "input_layernorm")?;
        let mixed = match kind {
            LayerKind::LinearAttention => delta(
                math,
                &n,
                &format!("{head}.linear_attn"),
                input,
                cfg,
                recurrence,
            )?,
            LayerKind::FullAttention => {
                let name = format!("{head}.self_attn");
                let binding = qkv(
                    math,
                    &n,
                    &name,
                    "",
                    cfg,
                    &input.prompt_cos,
                    &input.prompt_sin,
                )?;
                let layer = cache[index]
                    .as_mut()
                    .ok_or(Error::Contract("missing Nano full-attention KV buffer"))?;
                layer.write(math, 0, &binding.kv)?;
                if index == last {
                    break;
                }
                let y = math.attention(
                    &binding.query,
                    &binding.kv.key,
                    &binding.kv.value,
                    &input.prompt_mask,
                )?;
                let gate = math.unary(Unary::Sigmoid, &binding.gate)?;
                math.linear(&math.mul(&y, &gate)?, &format!("{name}.o_proj"))?
            }
        };
        x = math.add(&x, &mixed)?;
        let n = normalize(&x, "post_attention_layernorm")?;
        x = math.add(
            &x,
            &math.mlp(&n, &format!("{head}.mlp"), cfg.text().intermediate_size)?,
        )?;
    }
    Ok(())
}
