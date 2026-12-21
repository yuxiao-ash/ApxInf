pub(crate) mod flow;
#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
pub(super) mod vision;

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(super) mod math;

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(super) mod action;

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(super) mod model;

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(super) mod prefill;
