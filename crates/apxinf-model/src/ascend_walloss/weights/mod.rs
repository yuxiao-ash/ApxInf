mod device;
#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use device::DeviceWeights;
pub(super) use device::PatchWeights;
mod host;

pub use host::CheckpointWeights;
