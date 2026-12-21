//! Host preparation of the canonical packed-patch request.

use apxinf_core::{DType, Device, Error, Result, Tensor};
use half::bf16;

use super::super::{
    backend::{ops::attention::AttentionVisibility, transfers::copy_cpu_to_npu, upload, Context},
    model::model::Inputs,
    CheckpointGeometry,
};
use super::ActionVisibility;

/// One packed vision patch, in merge-group order. Corners and weights are
/// checkpoint-defined vision position-table interpolation metadata.
#[derive(Clone, Copy, Debug)]
pub struct VisionPatchPosition {
    pub axes: [u32; 2],
    pub corners: [usize; 4],
    pub weights: [f32; 4],
}

/// Canonical WALL-OSS-1.0-Nano inputs. Camera resize, tokenization and pose
/// normalization happen in the policy's input adapter.
pub struct NanoBf16Request<'a> {
    pub patches: &'a Tensor,
    pub vision_positions: &'a [VisionPatchPosition],
    /// Cumulative exclusive ends, one nonempty range for each image frame.
    pub vision_frame_ends: &'a [usize],
    pub token_ids: &'a [u32],
    pub prompt_valid: usize,
    /// Already include checkpoint-specific M-RoPE layout and RTC gap.
    pub prompt_positions: &'a [[u32; 3]],
    pub action_positions: &'a [[u32; 3]],
    pub noise: &'a Tensor,
    pub dof: &'a Tensor,
    pub padding_action: &'a Tensor,
    /// Normalized FP32 RTC rows only, excluding unpinned padding.
    pub pinned: Option<&'a Tensor>,
}

/// Validated host data. A rejected request never touches the prepared buffers.
pub(super) struct HostInputs {
    image_spans: Vec<(usize, usize)>,
    tensors: InputTensors,
    vision_mask: Vec<bool>,
    prompt_mask: Vec<bool>,
    action_mask: Vec<bool>,
    pinned: Option<Tensor>,
}

struct InputTensors {
    patches: Tensor,
    vision_bias: Tensor,
    vision_cos: Tensor,
    vision_sin: Tensor,
    token_ids: Tensor,
    prompt_live: Tensor,
    prompt_cos: Tensor,
    prompt_sin: Tensor,
    action_cos: Tensor,
    action_sin: Tensor,
    noise: Tensor,
    dof: Tensor,
    uncommanded: Tensor,
    padding_action: Tensor,
}

pub(super) fn prepare_inputs(
    geometry: &CheckpointGeometry,
    visual_table: &Tensor,
    vocabulary: usize,
    request: &NanoBf16Request<'_>,
    action_shape: [usize; 2],
) -> Result<HostInputs> {
    let [horizon, action_dim] = action_shape;
    let vision = geometry.vision();
    let text = geometry.text();
    let patches = request.vision_positions.len();
    let prompt = request.token_ids.len();
    let patch_width =
        vision.in_channels * vision.temporal_patch_size * vision.patch_size * vision.patch_size;
    let merge = vision.spatial_merge_size * vision.spatial_merge_size;
    let visual_head = vision.hidden_size / vision.num_heads;
    let visual = visual_table.as_f32()?;
    if request.patches.device() != Device::Cpu
        || request.patches.dtype() != DType::BF16
        || request.patches.shape().dims() != [patches, patch_width]
        || patches == 0
        || patches % merge != 0
        || visual_head % 4 != 0
        || visual_head == 0
        || request.vision_frame_ends.last().copied() != Some(patches)
        || request.prompt_positions.len() != prompt
        || request.action_positions.len() != horizon
        || request.prompt_valid == 0
        || request.prompt_valid > prompt
        || request
            .token_ids
            .iter()
            .any(|&value| value as usize >= vocabulary || value > i32::MAX as u32)
    {
        return Err(Error::Contract(
            "invalid canonical Nano patch or prompt geometry",
        ));
    }
    let mut frame_labels = Vec::with_capacity(patches);
    let mut start = 0;
    for (frame, &end) in request.vision_frame_ends.iter().enumerate() {
        if end <= start || end > patches || (end - start) % merge != 0 {
            return Err(Error::Contract("invalid Nano packed frame boundaries"));
        }
        frame_labels.resize(end, frame);
        start = end;
    }
    let image_id = geometry.vision_tokens().image_token_id;
    let mut image_spans: Vec<(usize, usize)> = Vec::new();
    let mut image_count = 0;
    for (index, &id) in request.token_ids.iter().enumerate() {
        if id == image_id {
            if index >= request.prompt_valid {
                return Err(Error::Contract("image token in padded Nano prompt"));
            }
            if let Some((start, count)) = image_spans
                .last_mut()
                .filter(|(start, count)| *start + *count == index)
            {
                let _ = start;
                *count += 1;
            } else {
                image_spans.push((index, 1));
            }
            image_count += 1;
        }
    }
    if image_count != patches / merge {
        return Err(Error::Contract(
            "Nano image token and patch counts disagree",
        ));
    }
    for binding in [request.noise, request.dof, request.padding_action] {
        if binding.device() != Device::Cpu
            || binding.dtype() != DType::F32
            || binding.shape().dims() != [horizon, action_dim]
            || binding.as_f32()?.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Contract(
                "Nano flow operands must be finite host F32 [horizon, action dim]",
            ));
        }
    }
    let dof = request.dof.as_f32()?;
    if dof.iter().any(|&value| value != 0.0 && value != 1.0) {
        return Err(Error::Contract(
            "Nano DOF mask must contain only zero and one",
        ));
    }
    let pinned_rows = if let Some(pinned) = request.pinned {
        let &[rows, dim] = pinned.shape().dims() else {
            return Err(Error::Contract("invalid Nano RTC tensor rank"));
        };
        if pinned.device() != Device::Cpu
            || pinned.dtype() != DType::F32
            || dim != action_dim
            || rows == 0
            || rows > horizon
            || pinned.as_f32()?.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Contract("invalid Nano RTC prefix"));
        }
        rows
    } else {
        0
    };
    let action_visibility =
        ActionVisibility::new(request.prompt_valid, prompt, horizon, pinned_rows)?;
    let vision_visibility = matrix(patches, |row, col| frame_labels[row] == frame_labels[col])?;
    let prompt_visibility = matrix(prompt, |row, col| col <= row && col < request.prompt_valid)?;
    let mut bias = Vec::with_capacity(patches * vision.hidden_size);
    for position in request.vision_positions {
        if position
            .corners
            .iter()
            .any(|&index| index >= vision.num_position_embeddings)
            || position
                .weights
                .iter()
                .any(|&weight| !weight.is_finite() || !(0.0..=1.0).contains(&weight))
            || (position.weights.iter().sum::<f32>() - 1.0).abs() > 1e-5
        {
            return Err(Error::Contract("invalid Nano vision interpolation"));
        }
        for dim in 0..vision.hidden_size {
            let interpolated: f32 = position
                .corners
                .iter()
                .zip(position.weights)
                .map(|(&corner, weight)| visual[corner * vision.hidden_size + dim] * weight)
                .sum();
            bias.push(bf16::from_f32(interpolated));
        }
    }
    let (vision_cos, vision_sin) = rotary_tables(patches, visual_head, false, |row, j| {
        let count = visual_head / 4;
        let axis = j / count;
        let frequency = (1.0 / 10000.0f32.powf((j % count) as f32 / count as f32)) as f32;
        request.vision_positions[row].axes[axis] as f32 * frequency
    })?;
    let rope = |positions: &[[u32; 3]]| {
        let bands = geometry.mrope_section();
        let width = geometry.rotary_dim();
        rotary_tables(positions.len(), width, true, |row, j| {
            let lane = j % 3;
            let axis = if lane > 0 && j / 3 < bands[lane] {
                lane
            } else {
                0
            };
            let inverse = 1.0
                / text
                    .rope_parameters
                    .rope_theta
                    .powf((2 * j) as f32 / width as f32);
            positions[row][axis] as f32 * inverse
        })
    };
    let (prompt_cos, prompt_sin) = rope(request.prompt_positions)?;
    let (action_cos, action_sin) = rope(request.action_positions)?;
    let ids: Vec<_> = request.token_ids.iter().map(|&id| id as i32).collect();
    let live: Vec<_> = (0..prompt)
        .map(|row| {
            if row < request.prompt_valid {
                bf16::ONE
            } else {
                bf16::ZERO
            }
        })
        .collect();
    let uncommanded: Vec<_> = dof.iter().map(|&value| 1.0 - value).collect();
    Ok(HostInputs {
        image_spans,
        tensors: InputTensors {
            patches: request.patches.clone(),
            vision_bias: Tensor::from_bf16((patches, vision.hidden_size), &bias)?,
            vision_cos,
            vision_sin,
            token_ids: Tensor::from_i32(vec![prompt], &ids)?,
            prompt_live: Tensor::from_bf16((prompt, 1), &live)?,
            prompt_cos,
            prompt_sin,
            action_cos,
            action_sin,
            noise: request.noise.clone(),
            dof: request.dof.clone(),
            uncommanded: Tensor::from_f32((horizon, action_dim), &uncommanded)?,
            padding_action: request.padding_action.clone(),
        },
        vision_mask: vision_visibility,
        prompt_mask: prompt_visibility,
        action_mask: action_visibility.as_slice().to_vec(),
        pinned: request.pinned.cloned(),
    })
}

impl HostInputs {
    pub(super) fn upload(&self, ctx: &Context, geometry: &CheckpointGeometry) -> Result<Inputs> {
        let x = &self.tensors;
        let put = |tensor| upload(ctx, tensor);
        let patches = x.patches.shape().dims()[0];
        let prompt = x.token_ids.numel();
        let horizon = x.noise.shape().dims()[0];
        let text = geometry.text();
        let kv_cols = text.linear_num_value_heads * text.linear_value_head_dim;
        let times = time_embeddings(geometry, geometry.action().action_hidden_size)?;
        Ok(Inputs {
            image_spans: self.image_spans.clone(),
            patches: put(&x.patches)?,
            vision_bias: put(&x.vision_bias)?,
            vision_cos: put(&x.vision_cos)?,
            vision_sin: put(&x.vision_sin)?,
            token_ids: put(&x.token_ids)?,
            prompt_live: put(&x.prompt_live)?,
            prompt_cos: put(&x.prompt_cos)?,
            prompt_sin: put(&x.prompt_sin)?,
            action_cos: put(&x.action_cos)?,
            action_sin: put(&x.action_sin)?,
            noise: put(&x.noise)?,
            dof: put(&x.dof)?,
            uncommanded: put(&x.uncommanded)?,
            padding_action: put(&x.padding_action)?,
            vision_mask: AttentionVisibility::upload(ctx, 1, patches, patches, &self.vision_mask)?,
            prompt_mask: AttentionVisibility::upload(ctx, 1, prompt, prompt, &self.prompt_mask)?,
            action_mask: AttentionVisibility::upload(
                ctx,
                1,
                horizon,
                prompt + horizon,
                &self.action_mask,
            )?,
            conv_zero: put(&Tensor::zeros(
                (text.linear_conv_kernel_dim, 3 * kv_cols),
                DType::F32,
            ))?,
            times: put(&times)?,
            pinned: self.pinned.as_ref().map(put).transpose()?,
        })
    }

    pub(super) fn validate_profile(&self, dst: &Inputs) -> Result<()> {
        let x = &self.tensors;
        if self.image_spans != dst.image_spans
            || x.patches.shape() != dst.patches.shape()
            || x.token_ids.shape() != dst.token_ids.shape()
            || self.pinned.as_ref().map(Tensor::shape) != dst.pinned.as_ref().map(Tensor::shape)
        {
            return Err(Error::Contract("Nano request needs a new prepared profile"));
        }
        Ok(())
    }

    pub(super) fn update(&self, ctx: &Context, dst: &mut Inputs) -> Result<()> {
        let x = &self.tensors;
        ctx.ensure_context();
        for (source, destination) in [
            (&x.patches, &dst.patches),
            (&x.vision_bias, &dst.vision_bias),
            (&x.vision_cos, &dst.vision_cos),
            (&x.vision_sin, &dst.vision_sin),
            (&x.token_ids, &dst.token_ids),
            (&x.prompt_live, &dst.prompt_live),
            (&x.prompt_cos, &dst.prompt_cos),
            (&x.prompt_sin, &dst.prompt_sin),
            (&x.action_cos, &dst.action_cos),
            (&x.action_sin, &dst.action_sin),
            (&x.noise, &dst.noise),
            (&x.dof, &dst.dof),
            (&x.uncommanded, &dst.uncommanded),
            (&x.padding_action, &dst.padding_action),
        ] {
            copy_cpu_to_npu(source, destination)?;
        }
        if let (Some(source), Some(destination)) = (&self.pinned, &dst.pinned) {
            copy_cpu_to_npu(source, destination)?;
        }
        dst.vision_mask.update(ctx, &self.vision_mask)?;
        dst.prompt_mask.update(ctx, &self.prompt_mask)?;
        dst.action_mask.update(ctx, &self.action_mask)
    }
}

fn matrix(dim: usize, visible: impl Fn(usize, usize) -> bool) -> Result<Vec<bool>> {
    let size = dim
        .checked_mul(dim)
        .ok_or(Error::Contract("Nano attention mask overflow"))?;
    Ok((0..size).map(|i| visible(i / dim, i % dim)).collect())
}

fn rotary_tables(
    rows: usize,
    width: usize,
    round: bool,
    angle: impl Fn(usize, usize) -> f32,
) -> Result<(Tensor, Tensor)> {
    let round = |value| {
        if round {
            bf16::from_f32(value).to_f32()
        } else {
            value
        }
    };
    let mut cos = Vec::with_capacity(rows * width);
    let mut sin = Vec::with_capacity(rows * width);
    for row in 0..rows {
        for column in 0..width {
            let theta = angle(row, column % (width / 2));
            cos.push(round(theta.cos()));
            sin.push(round(theta.sin()));
        }
    }
    let shape = (rows, 1, width);
    Ok((
        Tensor::from_f32(shape, &cos)?,
        Tensor::from_f32(shape, &sin)?,
    ))
}

fn time_embeddings(cfg: &super::super::CheckpointGeometry, width: usize) -> Result<Tensor> {
    let half = width / 2;
    let scale = 10000.0f32.ln() / (half - 1) as f32;
    let mut data = Vec::with_capacity((cfg.flow_steps().len() + 1) * width);
    for t in cfg
        .flow_steps()
        .iter()
        .map(|step| step.time)
        .chain(std::iter::once(1.0))
    {
        let phases: Vec<_> = (0..half).map(|i| t * (-scale * i as f32).exp()).collect();
        data.extend(phases.iter().map(|x| x.sin()));
        data.extend(phases.iter().map(|x| x.cos()));
    }
    Tensor::from_f32((cfg.flow_steps().len() + 1, width), &data)
}
