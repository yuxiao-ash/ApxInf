mod inputs;
#[cfg(all(feature = "ascend-runtime", not(feature = "ascend-950-bf16")))]
mod prepare;

pub use inputs::ActionVisibility;
#[cfg(all(feature = "ascend-runtime", not(feature = "ascend-950-bf16")))]
pub use prepare::VisionPatchProjection;

#[cfg(all(
    feature = "ascend-runtime",
    not(feature = "ascend-950-bf16")
))]
mod canonical;
#[cfg(all(
    feature = "ascend-runtime",
    not(feature = "ascend-950-bf16")
))]
mod runner;
#[cfg(all(
    feature = "ascend-runtime",
    not(feature = "ascend-950-bf16")
))]
pub use canonical::{NanoBf16Request, VisionPatchPosition};
#[cfg(all(
    feature = "ascend-runtime",
    not(feature = "ascend-950-bf16")
))]
pub use runner::{NanoBf16Runner, PreparedNanoBf16};
