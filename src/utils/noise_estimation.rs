use crate::utils::wavelets::WaveletFilters;
use burn::prelude::*;
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;

/// Compute outer product of 1D tensor with itself: x ⊗ x -> 2D
pub fn outer_product_2d<B: Backend>(x: &Tensor<B, 1>) -> Tensor<B, 2> {
    let n = x.shape().dims[0];

    // Reshape to [N,1] and [1,N] to broadcast multiplication
    let x_row = x.clone().reshape([n, 1]); // [N,1]
    let x_col = x.clone().reshape([1, n]); // [1,N]

    x_row * x_col // broadcast to [N,N]
}

/// Compute 2D kernel for convolution from rec_hi or dec_hi
pub fn kernel_2d<B: Backend>(filter: &Tensor<B, 1>) -> Tensor<B, 4> {
    // Build 2D kernel = outer product
    // HH = dec_hi ⊗ dec_hi
    let hh2d = outer_product_2d(filter); // [N,N]

    // Flip for convolution (matches PyTorch correlation vs conv)
    let hh2d = hh2d.flip([0, 1]);

    // Reshape to [out_channels, in_channels, kH, kW] = [1,1,N,N]
    hh2d.clone()
        .reshape([1, 1, hh2d.shape().dims[0], hh2d.shape().dims[1]])
}

/// Wavelet-based MAD estimator
/// Plain MAD on pixels: median(|y - median(y)|) mixes image structure (edges, textures) and noise,
/// so it overestimates sigma when the image has structure.
/// The wavelet HH MAD isolates high-frequency coefficients where the image contribution is small,
/// producing much more accurate and robust estimates across natural images.
pub fn wavelet_mad<B: Backend>(x: &Tensor<B, 4>) -> Tensor<B, 4> {
    let filters = WaveletFilters::bior4_4(); // shape [1,1,H,W]
    let hh_1d = kernel_2d(&filters.dec_hi); // [1,1,N,N]
    let c = x.shape().dims[1];
    // Repeat filter for grouped convolution
    let hh = hh_1d.repeat(&[c, 1, 1, 1]); // [C,1,k,k]

    let options = ConvOptions::<2> {
        stride: [2, 2],
        padding: [0, 0],
        dilation: [1, 1],
        groups: c,
    };

    // Wavelet HH coefficients
    let hhy: Tensor<B, 4> = conv2d(x.to_owned(), hh, None, options); // [B, C, H2, W2]

    // MAD estimator
    let [b, c, h2, w2] = hhy.shape().dims();
    let flat_len = c * h2 * w2;

    // Flatten absolute coefficients and sort along dim=1
    let hhy_flat: Tensor<B, 2> = hhy.abs().reshape([b, flat_len]).sort(1);

    let mid: usize = flat_len / 2;

    // Slice the median element along dim=1
    let median: Tensor<B, 1> = hhy_flat.slice_dim(1, s![mid..mid + 1]).squeeze_dim(1);

    // for p = 0.75, we get Q3 = 0.67448975
    let q3 = 0.67448975;
    let sigma: Tensor<B, 1> = median / q3;
    sigma.reshape([b, 1, 1, 1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::ndarray::NdArrayDevice;
    use burn::tensor::Distribution;

    type B = burn::backend::NdArray;

    #[test]
    fn test_hh_mad_shape() {
        let device: NdArrayDevice = Default::default();
        let distribution = Distribution::Uniform(0.0, 1.0);
        let [b, c, h, w] = [2, 3, 16, 16];
        let x: Tensor<B, 4> = Tensor::<B, 4>::random([b, c, h, w], distribution, &device);
        let sigma_hat = wavelet_mad(&x);
        assert_eq!(sigma_hat.shape().dims(), [b, 1, 1, 1]);
    }

    #[test]
    fn test_hh_mad_on_ones() {
        let device: NdArrayDevice = Default::default();
        let shape = Shape::new([1, 1, 256, 256]);
        let x: Tensor<B, 4> = Tensor::<B, 4>::ones(shape.clone(), &device);
        let sigma_hat: Tensor<B, 4> = wavelet_mad(&x);
        let expected = Tensor::<B, 4>::from_data([[[[6.144382e-8]]]], &device);
        assert_eq!(sigma_hat.shape().dims(), [1, 1, 1, 1]);
        assert!(sigma_hat.all_close(expected, None, None)); // should stay the same
    }
}
