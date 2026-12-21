use std::path::Path;

use apxinf_core::{Error, Result, Tensor};

use super::super::{
    backend::{capture, transfers::to_cpu, CapturedGraph, Context, ExecutionSession},
    load,
    model::{NanoModel, PreparedForward},
};
use super::canonical::{prepare_inputs, HostInputs, NanoBf16Request};

/// Native BF16 runner for the standard 910 provider. Accepts canonical
/// requests and returns an owned host FP32 normalized action chunk.
pub struct NanoBf16Runner {
    model: NanoModel,
    visual_positions: Tensor,
    vocabulary: usize,
    ctx: Context,
    action_shape: [usize; 2],
}

impl NanoBf16Runner {
    pub fn load(root: &Path, device: usize, action_shape: [usize; 2]) -> Result<Self> {
        load::load(root, device, action_shape)
    }

    pub(in crate::ascend_walloss) fn new(
        model: NanoModel,
        visual_positions: Tensor,
        vocabulary: usize,
        ctx: Context,
        action_shape: [usize; 2],
    ) -> Self {
        Self {
            model,
            visual_positions,
            vocabulary,
            ctx,
            action_shape,
        }
    }

    pub fn prepare<'a>(
        &'a self,
        request: &NanoBf16Request<'_>,
        workspace: usize,
    ) -> Result<PreparedNanoBf16<'a>> {
        let inputs = self
            .host_inputs(request)?
            .upload(&self.ctx, self.model.geometry())?;
        let forward = self.model.prepare(&self.ctx, inputs)?;
        let session = ExecutionSession::with_strict_capacity(workspace, self.ctx.device_id())?;
        Ok(PreparedNanoBf16 {
            captured: None,
            bindings_ready: true,
            runner: self,
            forward,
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
        let (graph, output) = capture(&self.ctx, &plan.session, || plan.forward.enqueue())?;
        plan.captured = Some((graph, output));
        Ok(plan)
    }

    fn host_inputs(&self, request: &NanoBf16Request<'_>) -> Result<HostInputs> {
        prepare_inputs(
            self.model.geometry(),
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
    forward: PreparedForward<'a>,
    session: ExecutionSession,
}

impl PreparedNanoBf16<'_> {
    /// Validate the new request, then update the existing device bindings.
    /// A different token/patch shape, image span layout, or RTC prefix length
    /// requires a new plan.
    pub fn run_request(&mut self, request: &NanoBf16Request<'_>) -> Result<Tensor> {
        let host = self.runner.host_inputs(request)?;
        host.validate_profile(&self.forward.inputs)?;
        self.bindings_ready = false;
        host.update(&self.runner.ctx, &mut self.forward.inputs)?;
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
            self.session.run(|| self.forward.enqueue())
        };
        let synchronization = ctx.synchronize();
        let output = execution?;
        synchronization?;
        to_cpu(&output)
    }
}
