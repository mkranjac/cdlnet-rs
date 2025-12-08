use burn::Tensor;
use burn::prelude::{Backend, ElementConversion, ToElement};

pub fn masked_mean<B: Backend>(x: &Tensor<B, 4>, mask: Tensor<B, 4>) -> Tensor<B, 4> {
    // Practical motivation is to achieve zero mean.
    // This allows the learned dictionary atoms (or convolutional filters) to focus entirely on
    // high-frequency content like edges and textures (the parts of the image that cause the most
    // change from the mean). The overall brightness (mean) can then be modeled separately, often
    // by a single "DC" atom that is not learned through the sparsity objective.
    let x_sum: Tensor<B, 4> = x.clone().sum_dim(1).sum_dim(2).sum_dim(3);
    let mask_sum: Tensor<B, 4> = mask.clone().sum_dim(1).sum_dim(2).sum_dim(3);
    let min_val = 1.0.elem::<B::FloatElem>();
    x_sum / mask_sum.clamp_min(min_val)
}

pub fn psnr<B: Backend, const D: usize>(x: &Tensor<B, D>, x_hat: &Tensor<B, D>) -> f64 {
    let diff = x.clone().sub(x_hat.clone());
    let mse = diff.powf_scalar(2.0).mean().into_scalar().to_f64(); // MSE as Tensor scalar

    if mse <= 0.0 {
        return f64::INFINITY; // perfect reconstruction
    }

    10.0 * (1.0 / mse).log10()
}

#[cfg(test)]
mod tests {
    use burn::backend::ndarray::NdArrayDevice;
    use burn::tensor::{Tensor, Tolerance};
    type B = burn::backend::NdArray;

    use super::masked_mean;

    #[test]
    fn test_masked_mean() {
        let device: NdArrayDevice = Default::default();

        let x: Tensor<B, 4> = Tensor::from_data([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]], &device);
        let mask: Tensor<B, 4> = Tensor::from_data([[[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]], &device);
        let calculated_mean = masked_mean(&x, mask);
        let expected_mean = Tensor::<B, 4>::from_data([[[[7.0]]]], &device);
        calculated_mean
            .into_data()
            .assert_approx_eq(&expected_mean.into_data(), Tolerance::<f64>::default());
    }
}
