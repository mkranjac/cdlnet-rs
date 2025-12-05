#![allow(non_snake_case)]
mod padding_ops;

use burn::nn::conv::{Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::{nn::conv::Conv2d, prelude::*};
use std::ops::Deref;

use crate::algorithms::soft_threshold::soft_threshold;
use crate::algorithms::statistics;
use crate::cdlnet::padding_ops::PaddingOps;
use crate::cdlnet::padding_ops::ProcessingState;
use burn::module::{Module, Param};
use burn::nn::PaddingConfig2d;

#[derive(Module, Debug)]
pub struct CDLNet<B: Backend> {
    pub A: Vec<Conv2d<B>>,          // K=30 in trained model
    pub B: Vec<ConvTranspose2d<B>>, // K=30 in trained model
    pub t: Param<Tensor<B, 5>>,     // shape: [K, 2, M, 1, 1] -> [30, 2, 169, 1, 1]
}

impl<B: Backend> CDLNet<B> {
    /// image preprocessing: stride-padding and mean subtraction.
    pub fn pre_process(
        x: Tensor<B, 4>,
        stride: usize,
        mask: Tensor<B, 4>,
    ) -> (Tensor<B, 4>, ProcessingState<B>, Tensor<B, 4>) {
        let x_mean = statistics::masked_mean(&x, Some(mask.clone()));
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

    const K: usize = 30;
    const STRIDE: usize = 1;

    pub fn forward(
        &self,
        y: Tensor<B, 4>,
        sigma: Option<Tensor<B, 4>>,
        mask: Tensor<B, 4>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let (yp, params, mask) = Self::pre_process(y, Self::STRIDE, mask);
        let c: Tensor<B, 4> = sigma
            .map(|s| s / 255.0)
            .unwrap_or_else(|| Tensor::zeros_like(&yp));

        // Extract first thresholds (k = 0)
        let t0_t1 = self.t.deref().clone().slice_dim(0, 0..1);

        let t0 = t0_t1.clone().slice_dim(1, 0..1).squeeze_dim(1);
        let t1 = t0_t1.clone().slice_dim(1, 1..2).squeeze_dim(1);

        let lambda = t0 + c.clone().mul(t1);

        // First forward step
        let forward_x = self.A[0].forward(yp.clone());

        // Apply soft-thresholding
        let mut z = soft_threshold(forward_x, lambda);

        for k in 1..Self::K {
            // Extract per-iteration thresholds: shape [1, 2, H, W]
            let tk = self.t.deref().clone().slice_dim(0, k..k + 1);
            let t0 = tk.clone().slice_dim(1, 0..1).squeeze_dim(1);
            let t1 = tk.clone().slice_dim(1, 1..2).squeeze_dim(1);

            let threshold = t0 + c.clone().mul(t1);
            // Forward through B[k] → apply mask → forward through A[k]
            let b = self.B[k].forward(z.clone());
            let a = self.A[k].forward(mask.clone() * b - yp.clone());

            z = soft_threshold(z - a, threshold);
        }

        // Final reconstruction
        let x_phat = self.B[0].forward(z.clone());
        let x_hat = Self::post_process(x_phat, params);

        (x_hat.clamp(0.0, 1.0), z)
    }
}

#[derive(Config, Debug)]
pub struct CDLNetConfig {}

impl CDLNetConfig {
    pub fn init<B: Backend>(device: &B::Device) -> CDLNet<B> {
        let K: usize = 30;
        let M: usize = 169;
        let P: usize = 7;
        let s: usize = 2;
        let C: usize = 1;
        let t0: i32 = 0;

        let padding = (P - 1) / 2;

        let A = (0..K)
            .map(|_| {
                Conv2dConfig::new([C, M], [P, P])
                    .with_stride([s, s])
                    .with_bias(false)
                    .with_padding(PaddingConfig2d::Explicit(padding, padding))
                    .init(device)
            })
            .collect();

        let B: Vec<ConvTranspose2d<B>> = (0..K)
            .map(|_| {
                ConvTranspose2dConfig::new([M, C], [P, P])
                    .with_stride([s, s])
                    .with_bias(false)
                    .with_padding([padding, padding])
                    .with_padding_out([s - 1, s - 1])
                    .init(device)
            })
            .collect();

        let thresholds: Tensor<B, 5> = Tensor::<B, 5>::ones([K, 2, M, 1, 1], device) * t0;
        let t: Param<Tensor<B, 5>> = Param::from_tensor(thresholds);

        CDLNet { A, B, t }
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

        // --- Assertions using all_close ---
        assert!(x_padded.all_close(expected_x_padded, None, None));
    }
}
