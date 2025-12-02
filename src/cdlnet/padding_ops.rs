use burn::Tensor;
use burn::prelude::Backend;

pub struct PaddingOps<B: Backend> {
    pub mean: Tensor<B, 4>,
    pub pad_config: [usize; 4], // [left, right, top, bottom]
}
