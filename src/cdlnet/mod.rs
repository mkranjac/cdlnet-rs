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
    pub stride: usize,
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
pub struct CDLNetConfig {
    #[config(default = "30")]
    K: usize,
    #[config(default = "169")]
    M: usize,
    #[config(default = "7")]
    P: usize,
    #[config(default = "2")]
    S: usize,
    #[config(default = "1")]
    C: usize,
    #[config(default = "0")]
    t0: i32,
}

impl CDLNetConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> CDLNet<B> {
        let padding = (self.P - 1) / 2;
        let kernel_size = [self.P, self.P];
        let stride = [self.S, self.S];

        let A: Vec<Conv2d<B>> = (0..self.K)
            .map(|_| {
                Conv2dConfig::new([self.C, self.M], kernel_size)
                    .with_stride(stride)
                    .with_bias(false)
                    .with_padding(PaddingConfig2d::Explicit(padding, padding))
                    .init(device)
            })
            .collect();

        let B: Vec<ConvTranspose2d<B>> = (0..self.K)
            .map(|_| {
                ConvTranspose2dConfig::new([self.M, self.C], kernel_size)
                    .with_stride(stride)
                    .with_bias(false)
                    .with_padding([padding, padding])
                    .with_padding_out([self.S - 1, self.S - 1])
                    .init(device)
            })
            .collect();

        let thresholds: Tensor<B, 5> =
            Tensor::<B, 5>::ones([self.K, 2, self.M, 1, 1], device) * self.t0;
        let t: Param<Tensor<B, 5>> = Param::from_tensor(thresholds);

        CDLNet {
            A,
            B,
            t,
            stride: self.S,
        }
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
