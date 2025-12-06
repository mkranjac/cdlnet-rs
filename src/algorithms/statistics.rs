use burn::Tensor;
use burn::prelude::{Backend, ElementConversion};

pub fn masked_mean<B: Backend>(x: &Tensor<B, 4>, mask: Option<Tensor<B, 4>>) -> Tensor<B, 4> {
    // Mask=None: Standard Mean Subtraction:
    // If mask is a None the function calculates the
    // average pixel value (x_mean) across all channels, height, and width for each image in
    // the batch (dimensions 1, 2, 3).
    //
    // Mask=Tensor: Global Sum / Mask:
    // If mask is a tensor, it calculates :
    // xmean = x.sum(dim=(1,2,3), keepdim=True) / mask.sum(dim=(1,2,3), keepdim=True)
    if let Some(mask) = mask {
        // this algorithm was taken from original repo: model/utils.py#11
        let x_sum: Tensor<B, 4> = x.clone().sum_dim(1).sum_dim(2).sum_dim(3);
        let mask_sum: Tensor<B, 4> = mask.clone().sum_dim(1).sum_dim(2).sum_dim(3);
        let min_val = 1.0.elem::<B::FloatElem>();
        x_sum / mask_sum.clamp_min(min_val)
    } else {
        x.clone().mean_dims(&[1, 2, 3])
    }
}

pub fn median_dim1<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 1> {
    let (batch, len) = (x.shape().dims[0], x.shape().dims[1]);
    let mid = len / 2;

    // sort along dim=1
    let sorted = x.sort(1);

    // take element at position mid along dim=1
    sorted.slice([0..batch, mid..mid+1]).reshape([batch])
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
        let mask: Option<Tensor<B, 4>> = Some(Tensor::from_data(
            [[[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]],
            &device,
        ));
        let calculated_mean = masked_mean(&x, mask);
        let expected_mean = Tensor::<B, 4>::from_data([[[[7.0]]]], &device);
        calculated_mean
            .into_data()
            .assert_approx_eq(&expected_mean.into_data(), Tolerance::<f64>::default());
    }

    #[test]
    fn test_mean() {
        let device: NdArrayDevice = Default::default();

        let x: Tensor<B, 4> = Tensor::from_data([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]], &device);
        let calculated_mean = masked_mean(&x, None);
        let expected_mean = Tensor::<B, 4>::from_data([[[[3.5]]]], &device);
        calculated_mean
            .into_data()
            .assert_approx_eq(&expected_mean.into_data(), Tolerance::<f64>::default());
    }
}
