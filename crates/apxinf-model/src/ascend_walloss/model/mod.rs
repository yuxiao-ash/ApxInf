pub(crate) mod flow;

#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
mod blocks;
#[cfg(all(feature = "ascend", not(feature = "ascend-910b-bf16")))]
pub(super) use blocks::PatchEmbedding;

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
mod model;
#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
use crate::ascend_walloss::backend::AttentionVisibility;
#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
use apxinf_core::Tensor;
#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(super) use model::{NanoModel, PreparedForward};

#[cfg(all(
    feature = "ascend",
    not(any(feature = "ascend-950-fusions", feature = "ascend-910b-bf16"))
))]
pub(in crate::ascend_walloss) struct Inputs {
    pub patches: Tensor,
    pub image_spans: Vec<(usize, usize)>,
    pub vision_bias: Tensor,
    pub vision_cos: Tensor,
    pub vision_sin: Tensor,
    pub vision_mask: AttentionVisibility,
    pub token_ids: Tensor,
    pub prompt_live: Tensor,
    pub prompt_cos: Tensor,
    pub prompt_sin: Tensor,
    pub prompt_mask: AttentionVisibility,
    pub conv_zero: Tensor,
    pub action_cos: Tensor,
    pub action_sin: Tensor,
    pub action_mask: AttentionVisibility,
    pub noise: Tensor,
    pub dof: Tensor,
    pub uncommanded: Tensor,
    pub padding_action: Tensor,
    pub pinned: Option<Tensor>,
    pub times: Tensor,
}
