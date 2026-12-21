//! Private Nano blocks over the standard 910 operators and the shared patch projection.

#[cfg(not(feature = "ascend-950-bf16"))]
mod action;
#[cfg(not(feature = "ascend-950-bf16"))]
mod math;
#[cfg(not(feature = "ascend-950-bf16"))]
mod prefill;
mod vision;

pub(in crate::ascend_walloss) use vision::PatchEmbedding;

#[cfg(not(feature = "ascend-950-bf16"))]
mod bf16_cann;
#[cfg(not(feature = "ascend-950-bf16"))]
use super::Inputs;
#[cfg(not(feature = "ascend-950-bf16"))]
pub(super) use bf16_cann::PreparedBlocks;
