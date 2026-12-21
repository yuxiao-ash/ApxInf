#[cfg(all(feature = "ascend-runtime", not(feature = "ascend-950-bf16")))]
mod device;
#[cfg(all(
    feature = "ascend-runtime",
    not(feature = "ascend-950-bf16")
))]
pub(super) use device::DeviceWeights;
#[cfg(all(feature = "ascend-runtime", not(feature = "ascend-950-bf16")))]
pub(super) use device::PatchWeights;
mod host;

pub use host::CheckpointWeights;
