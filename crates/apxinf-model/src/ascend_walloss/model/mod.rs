pub(crate) mod flow;

mod blocks;
pub(super) use blocks::PatchEmbedding;

#[cfg(feature = "ascend-910b-bf16-cann")]
mod model;
#[cfg(feature = "ascend-910b-bf16-cann")]
use crate::ascend_walloss::backend::AttentionVisibility;
#[cfg(feature = "ascend-910b-bf16-cann")]
use apxinf_core::Tensor;
#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use model::{NanoModel, PreparedForward};

#[cfg(feature = "ascend-910b-bf16-cann")]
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
