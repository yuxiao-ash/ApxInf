#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
pub(super) mod device;
mod host;

pub use host::CheckpointWeights;
