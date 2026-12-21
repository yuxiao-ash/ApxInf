use std::path::Path;

use apxinf_ascend::l3::{capture, CapturedGraph, ExecutionSession};
use apxinf_core::{Error, Result, Tensor};

use super::super::{
    backend::{ops::linear_attention::GatedDeltaRule, transfers::to_cpu, Context},
    model::{
        math::Math,
        model::{forward, prepare_kv, Inputs},
        prefill::Kv,
    },
    weights::device::DeviceWeights,
    CheckpointGeometry, CheckpointWeights,
};
use super::canonical::{prepare_inputs, HostInputs, NanoBf16Request};

/// Native BF16 runner for the standard 910 provider. Accepts canonical
/// requests and returns an owned host FP32 normalized action chunk.
pub struct NanoBf16Runner {
    weights: DeviceWeights,
    geometry: CheckpointGeometry,
    visual_positions: Tensor,
    vocabulary: usize,
    ctx: Context,
    action_shape: [usize; 2],
}

impl NanoBf16Runner {
    pub fn load(root: &Path, device: usize, action_shape: [usize; 2]) -> Result<Self> {
        let checkpoint = CheckpointWeights::load(root, action_shape[1])?;
        let geometry = checkpoint.geometry();
        let text = geometry.text();
        let action = geometry.action();
        if action_shape[0] == 0
            || action.action_hidden_size < 4
            || action.action_hidden_size % 2 != 0
            || action.adarms_cond_dim != action.action_hidden_size
            || [text.linear_num_key_heads, text.linear_num_value_heads] != [16, 16]
            || [text.linear_key_head_dim, text.linear_value_head_dim] != [128, 128]
        {
            return Err(Error::Contract("unsupported geometry for Nano 910 BF16"));
        }
        let ctx = Context::new(device)?;
        super::super::backend::ops::validate_device(&ctx)?;
        let weights = DeviceWeights::load(&ctx, &checkpoint)?;
        let (geometry, visual_positions, vocabulary) = checkpoint.into_preparation_assets()?;
        Ok(Self {
            weights,
            geometry,
            visual_positions,
            vocabulary,
            ctx,
            action_shape,
        })
    }

    pub fn prepare<'a>(
        &'a self,
        request: &NanoBf16Request<'_>,
        workspace: usize,
    ) -> Result<PreparedNanoBf16<'a>> {
        let inputs = self
            .host_inputs(request)?
            .upload(&self.ctx, &self.geometry)?;
        let cache = prepare_kv(
            &self.ctx,
            &self.geometry,
            request.token_ids.len(),
            self.action_shape[0],
        )?;
        let text = self.geometry.text();
        let recurrence = GatedDeltaRule::prepare(
            &self.ctx,
            request.token_ids.len(),
            text.linear_num_key_heads,
            text.linear_num_value_heads,
        )?;
        let session = ExecutionSession::with_strict_capacity(workspace, self.ctx.device_id())?;
        Ok(PreparedNanoBf16 {
            captured: None,
            bindings_ready: true,
            runner: self,
            inputs,
            cache,
            recurrence,
            session,
        })
    }

    /// Warm up and capture the same forward used by the eager plan.
    /// Capture errors are returned to the caller without selecting eager.
    pub fn prepare_graph<'a>(
        &'a self,
        sample: &NanoBf16Request<'_>,
        workspace: usize,
    ) -> Result<PreparedNanoBf16<'a>> {
        let mut plan = self.prepare(sample, workspace)?;
        plan.run()?;
        let math = Math {
            ctx: &self.ctx,
            weights: &self.weights,
        };
        let (graph, output) = capture(&self.ctx, &plan.session, || {
            forward(
                &math,
                &self.geometry,
                &plan.inputs,
                &mut plan.recurrence,
                &mut plan.cache,
            )
        })?;
        plan.captured = Some((graph, output));
        Ok(plan)
    }

    fn host_inputs(&self, request: &NanoBf16Request<'_>) -> Result<HostInputs> {
        prepare_inputs(
            &self.geometry,
            &self.visual_positions,
            self.vocabulary,
            request,
            self.action_shape,
        )
    }
}

pub struct PreparedNanoBf16<'a> {
    // Destroy the graph before dropping any captured addresses.
    captured: Option<(CapturedGraph, Tensor)>,
    bindings_ready: bool,
    runner: &'a NanoBf16Runner,
    inputs: Inputs,
    cache: Vec<Option<Kv>>,
    recurrence: GatedDeltaRule<'a>,
    session: ExecutionSession,
}

impl PreparedNanoBf16<'_> {
    /// Validate the new request, then update the existing device bindings.
    /// A different token/patch shape, image span layout, or RTC prefix length
    /// requires a new plan.
    pub fn run_request(&mut self, request: &NanoBf16Request<'_>) -> Result<Tensor> {
        let host = self.runner.host_inputs(request)?;
        host.validate_profile(&self.inputs)?;
        self.bindings_ready = false;
        host.update(&self.runner.ctx, &mut self.inputs)?;
        self.bindings_ready = true;
        self.run()
    }

    /// Execute the current bindings and return an owned host action tensor.
    pub fn run(&mut self) -> Result<Tensor> {
        if !self.bindings_ready {
            return Err(Error::Contract("Nano input bindings must be refreshed"));
        }
        let ctx = &self.runner.ctx;
        ctx.ensure_context();
        let execution = if let Some((graph, output)) = &self.captured {
            graph.replay().map(|()| output.clone())
        } else {
            let math = Math {
                ctx,
                weights: &self.runner.weights,
            };
            self.session.run(|| {
                forward(
                    &math,
                    &self.runner.geometry,
                    &self.inputs,
                    &mut self.recurrence,
                    &mut self.cache,
                )
            })
        };
        let synchronization = ctx.synchronize();
        let output = execution?;
        synchronization?;
        to_cpu(&output)
    }
}
