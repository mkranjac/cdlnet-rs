use burn::tensor::Tensor;
use burn::tensor::backend::Backend;

/// Implementation of Soft-Thresholding (ST)
/// The Soft-Thresholding operator is the non-linear activation used in LISTA.
pub fn soft_threshold<B: Backend, const D: usize>(
    z: Tensor<B, D>,
    threshold: Tensor<B, D>,
) -> Tensor<B, D> {
    // 1. |z| - lambda
    let magnitude: Tensor<B, D> = z.clone().abs() - threshold;

    // 2. max(0, |z| - lambda)
    let zero = Tensor::zeros_like(&magnitude);
    let positive = zero.max_pair(magnitude);

    // 3. sign(z) * positive
    z.sign().mul(positive)
}
