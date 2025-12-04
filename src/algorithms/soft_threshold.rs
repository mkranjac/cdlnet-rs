use burn::tensor::Tensor;
use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;

/// Soft-Thresholding (ST)
/// ST(x,λ) = sign(x) ⋅ relu(∣z∣−λ)
///
pub fn soft_threshold<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    threshold: Tensor<B, D>,
) -> Tensor<B, D> {
    let x_abs = x.clone().abs();
    let diff = x_abs - threshold;
    x.sign().mul(relu(diff))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::ndarray::NdArrayDevice;

    type B = burn::backend::NdArray;

    #[test]
    fn test_soft_threshold_basic() {
        let device: NdArrayDevice = Default::default();

        let z: Tensor<B, 1> = Tensor::from_data([3.0f32, -2.0, 0.5, -0.3], &device);
        let threshold: Tensor<B, 1> = Tensor::from_data([1.0f32; 4], &device);
        let result: Tensor<B, 1> = super::soft_threshold(z.clone(), threshold.clone());
        let expected: Tensor<B, 1> = Tensor::from_data([2.0f32, -1.0, 0.0, 0.0], &device);

        assert!(result.all_close(expected, None, None))
    }

    #[test]
    fn test_soft_threshold_zero_threshold() {
        let device: NdArrayDevice = Default::default();

        let z: Tensor<B, 1> = Tensor::from_data([1.0f32, -1.0, 0.0], &device);
        let threshold: Tensor<B, 1> = Tensor::from_data([0.0f32; 3], &device);
        let result: Tensor<B, 1> = super::soft_threshold(z.clone(), threshold.clone());

        assert!(result.all_close(z, None, None)); // should stay the same
    }

    #[test]
    fn test_soft_threshold_large_threshold() {
        let device: NdArrayDevice = Default::default();

        let z: Tensor<B, 1> = Tensor::from_data([0.5f32, -0.5, 2.0], &device);
        let threshold: Tensor<B, 1> = Tensor::from_data([1.0f32, 1.0, 3.0], &device);
        let result: Tensor<B, 1> = super::soft_threshold(z.clone(), threshold.clone());
        let expected: Tensor<B, 1> = Tensor::from_data([0.0f32, 0.0, 0.0], &device);

        assert!(result.all_close(expected, None, None));
    }

    #[test]
    fn test_soft_threshold_multi_dimensional() {
        let device: NdArrayDevice = Default::default();

        // 2x2 tensor
        let z: Tensor<B, 2> = Tensor::from_data([[2.0f32, -3.0], [0.5, -0.5]], &device);
        let threshold: Tensor<B, 2> = Tensor::from_data([[1.0f32, 1.0], [1.0, 1.0]], &device);
        let result: Tensor<B, 2> = super::soft_threshold(z.clone(), threshold.clone());
        let expected: Tensor<B, 2> = Tensor::from_data([[1.0f32, -2.0], [0.0, 0.0]], &device);

        assert!(result.all_close(expected, None, None));
    }

    #[test]
    fn test_soft_threshold_negative_values() {
        let device: NdArrayDevice = Default::default();

        let z: Tensor<B, 1> = Tensor::from_data([-5.0f32, -0.2, -1.5], &device);
        let threshold: Tensor<B, 1> = Tensor::from_data([1.0f32; 3], &device);
        let result: Tensor<B, 1> = super::soft_threshold(z.clone(), threshold.clone());
        let expected: Tensor<B, 1> = Tensor::from_data([-4.0f32, 0.0, -0.5], &device);

        assert!(result.all_close(expected, None, None));
    }
}
