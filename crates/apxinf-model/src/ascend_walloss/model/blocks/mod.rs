//! Private Nano blocks over the standard 910 operators and the shared patch projection.

#[cfg(not(feature = "ascend-950-fusions"))]
mod action;
#[cfg(not(feature = "ascend-950-fusions"))]
mod math;
#[cfg(not(feature = "ascend-950-fusions"))]
mod prefill;
mod vision;

pub(in crate::ascend_walloss) use vision::PatchEmbedding;

#[cfg(not(feature = "ascend-950-fusions"))]
mod bf16_cann;
#[cfg(not(feature = "ascend-950-fusions"))]
use super::Inputs;
#[cfg(not(feature = "ascend-950-fusions"))]
pub(super) use bf16_cann::PreparedBlocks;
