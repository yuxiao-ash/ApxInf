mod inputs;
#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
mod prepare;

pub use inputs::ActionVisibility;
#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
pub use prepare::VisionPatchProjection;

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
mod canonical;
#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
mod runner;
#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub use canonical::{NanoBf16Request, VisionPatchPosition};
#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub use runner::{NanoBf16Runner, PreparedNanoBf16};
