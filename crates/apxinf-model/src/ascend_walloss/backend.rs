use apxinf_core::{Result, Tensor};

pub(super) use apxinf_ascend::l3::{ops, transfers};
pub(super) use apxinf_ascend::l3::{AscendNewContext as Context, GemmArgs};

#[cfg(not(feature = "ascend-950-fusions"))]
pub(super) use ops::attention::AttentionVisibility;

pub(super) fn upload(ctx: &Context, tensor: &Tensor) -> Result<Tensor> {
    ctx.ensure_context();
    ctx.retain_output(&transfers::to_npu(tensor, ctx.device_id())?)
}

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(super) use apxinf_ascend::l3::{capture, CapturedGraph, ExecutionSession};
