//! WALL-OSS-1.0-Nano BF16 on Ascend.

#[cfg(all(feature = "ascend-runtime", not(feature = "ascend-950-bf16")))]
mod backend;
mod config;
#[cfg(all(
    feature = "ascend-runtime",
    not(feature = "ascend-950-bf16")
))]
mod load;
mod model;
mod model_runner;
mod weights;

pub use config::{
    ActionConfig, CheckpointGeometry, LayerKind, RopeConfig, TextConfig, VisionConfig, VisionTokens,
};
pub use model::flow::FlowStep;
pub use model_runner::ActionVisibility;
#[cfg(all(feature = "ascend-runtime", not(feature = "ascend-950-bf16")))]
pub use model_runner::VisionPatchProjection;
pub use weights::CheckpointWeights;

#[cfg(all(
    feature = "ascend-runtime",
    not(feature = "ascend-950-bf16")
))]
pub use model_runner::{NanoBf16Request, NanoBf16Runner, PreparedNanoBf16, VisionPatchPosition};
