#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
mod device;
#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(super) use device::DeviceWeights;
#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
pub(super) use device::PatchWeights;
mod host;

pub use host::CheckpointWeights;
