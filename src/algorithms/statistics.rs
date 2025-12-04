use burn::Tensor;
use burn::prelude::{Backend, ElementConversion};

pub fn masked_mean<B: Backend>(x: &Tensor<B, 4>, mask: &Tensor<B, 4>) -> Tensor<B, 4> {
    // 1. Calculate the weighted sum of the data (x * mask).
    let weighted: Tensor<B, 4> = x.clone() * mask.clone();

    // 2. Sum the weighted data over spatial and channel dimensions (1, 2, 3).
    // The result is a [Batch, 1, 1, 1] tensor (due to sum_dim keeping the dimension).
    let sum_x: Tensor<B, 4> = weighted.sum_dim(1).sum_dim(2).sum_dim(3);

    // 3. Sum the mask to get the effective count of non-masked elements.
    let count: Tensor<B, 4> = mask.clone().sum_dim(1).sum_dim(2).sum_dim(3);

    // 4. Calculate the mean: sum_x / count.
    // Clamp the count to a minimum value of 1.0 (as the backend's float type)
    // to prevent division by zero in cases where the mask is all zeros (count = 0).
    let min_val = 1.0.elem::<B::FloatElem>();
    sum_x / count.clamp_min(min_val)
}

#[cfg(test)]
mod tests {
    use burn::backend::ndarray::NdArrayDevice;
    use burn::tensor::{Tensor, Tolerance};
    type B = burn::backend::NdArray;

    use super::masked_mean;

    #[test]
    fn test_masked_mean_simple() {
        let device: NdArrayDevice = Default::default();

        // x shape: [1,1,3,4]
        let x: burn::Tensor<B, 4> = Tensor::from_data(
            [[[
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
            ]]],
            &device,
        );

        // mask selects only two elements
        let mask: Tensor<B, 4> = Tensor::from_data(
            [[[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]]],
            &device,
        );

        let calculated_mean = masked_mean(&x, &mask);
        // Expected mean: (1.0 * 1.0 + 6.0 * 1.0) / (1.0 + 1.0) = 7.0 / 2.0 = 3.5
        let expected_mean = Tensor::<B, 4>::from_data([[[[3.5]]]], &device);
        calculated_mean
            .into_data()
            .assert_approx_eq(&expected_mean.into_data(), Tolerance::<f64>::default());
    }
}
