#![allow(non_snake_case)]
pub mod cdlnet_config;
mod padding_ops;

use burn::nn::conv::ConvTranspose2d;
use burn::{nn::conv::Conv2d, prelude::*};
use std::ops::Deref;

use crate::algorithms::soft_threshold::soft_threshold;
use crate::algorithms::statistics;
use crate::cdlnet::padding_ops::PaddingOps;
use crate::cdlnet::padding_ops::ProcessingState;
use burn::module::{Module, Param};

#[derive(Module, Debug)]
pub struct CDLNet<B: Backend> {
    pub A: Vec<Conv2d<B>>,          // K=30 in trained model
    pub B: Vec<ConvTranspose2d<B>>, // K=30 in trained model
    pub t: Param<Tensor<B, 5>>,     // shape: [K, 2, M, 1, 1] -> [30, 2, 169, 1, 1]
    pub stride: usize,
    pub demosaic: bool,
}

impl<B: Backend> CDLNet<B> {
    /// image preprocessing: stride-padding and mean subtraction.
    pub fn pre_process(
        x: Tensor<B, 4>,
        stride: usize,
        mask: Tensor<B, 4>,
    ) -> (Tensor<B, 4>, ProcessingState<B>, Tensor<B, 4>) {
        let x_mean = statistics::masked_mean(&x, mask.clone());
        let x = mask.clone() * (x.clone() - x_mean.clone());
        let [_, _, h, w] = x.dims();
        let pad_dims = PaddingOps::calc_pad_2d(h, w, stride);

        let x = PaddingOps::reflect_pad(&x, pad_dims);
        let mask = PaddingOps::reflect_pad(&mask.clone(), pad_dims);

        let state = ProcessingState {
            mean: x_mean,
            pad_config: pad_dims,
        };

        (x, state, mask)
    }

    pub fn post_process(x: Tensor<B, 4>, state: ProcessingState<B>) -> Tensor<B, 4> {
        let [left, right, top, bottom] = state.pad_config;
        let [_, _, h, w] = x.dims();
        let x_unpadded = x.clone().slice([
            0..x.dims()[0],    // Batch
            0..x.dims()[1],    // Channel
            top..(h - bottom), // Height
            left..(w - right), // Width
        ]);
        x_unpadded + state.mean
    }

    pub fn forward(
        &self,
        y: Tensor<B, 4>,
        sigma: Tensor<B, 4>,
        mask: Tensor<B, 4>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let K: usize = self.A.len();
        let stride: usize = self.stride;

        let (yp, params, mask) = Self::pre_process(y, stride, mask);

        // Extract first thresholds (k = 0)
        let t0_t1 = self.t.deref().clone().slice_dim(0, 0..1);

        let t0 = t0_t1.clone().slice_dim(1, 0..1).squeeze_dim(1);
        let t1 = t0_t1.clone().slice_dim(1, 1..2).squeeze_dim(1);

        let lambda = t0 + sigma.clone() * t1;

        // First forward step
        let forward_x = self.A[0].forward(yp.clone());

        // Apply soft-thresholding
        let mut z = soft_threshold(forward_x, lambda);

        for k in 1..K {
            // Extract per-iteration thresholds: shape [1, 2, H, W]
            let tk = self.t.deref().clone().slice_dim(0, k..k + 1);
            let t0 = tk.clone().slice_dim(1, 0..1).squeeze_dim(1);
            let t1 = tk.clone().slice_dim(1, 1..2).squeeze_dim(1);

            let threshold = t0 + sigma.clone() * t1;
            // Forward through B[k] -> apply mask -> forward through A[k]
            let b = self.B[k].forward(z.clone());
            let a = if self.demosaic {
                self.A[k].forward(mask.clone() * b - yp.clone())
            } else {
                self.A[k].forward(b - yp.clone())
            };
            z = soft_threshold(z - a, threshold);
        }

        // Final reconstruction
        let x_phat = self.B[0].forward(z.clone());
        let x_hat = Self::post_process(x_phat, params);

        (x_hat.clamp(0.0, 1.0), z)
    }
}

#[cfg(test)]
mod tests {
    use crate::cdlnet::CDLNet;
    use burn::backend::ndarray::NdArrayDevice;
    use burn::tensor::Tensor;

    type B = burn::backend::NdArray;

    #[test]
    fn test_pre_process() {
        let device: NdArrayDevice = Default::default();
        // Input tensor: [1,1,2,3]
        let x = Tensor::<B, 4>::from_data([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]], &device);
        // Mask: select some pixels, shape [1,1,2,3]
        let mask = Tensor::<B, 4>::from_data([[[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]], &device);

        let stride = 2;
        // Run pre_process
        let (x_padded, _, _) = CDLNet::pre_process(x.clone(), stride, mask.clone());

        let expected_x_padded =
            Tensor::<B, 4>::from_data([[[[-6., -0., -4., -0.], [-0., -2., -0., -2.0]]]], &device);

        assert!(x_padded.all_close(expected_x_padded, None, None));
    }
}
