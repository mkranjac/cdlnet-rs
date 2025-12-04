#![allow(non_snake_case)]
mod padding_ops;

use burn::nn::conv::{Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::{nn::conv::Conv2d, prelude::*};

use crate::algorithms::soft_threshold::soft_threshold;
use crate::cdlnet::padding_ops::PaddingOps;
use crate::cdlnet::padding_ops::PaddingState;
use burn::module::{Module, Param};
use burn::nn::PaddingConfig2d;
use crate::algorithms::statistics;

#[derive(Module, Debug)]
pub struct CDLNet<B: Backend> {
    pub A: Vec<Conv2d<B>>,          // K=30 in trained model
    pub B: Vec<ConvTranspose2d<B>>, // K=30 in trained model
    pub t: Param<Tensor<B, 5>>,     // shape: [K, 2, M, 1, 1] -> [30, 2, 169, 1, 1]
}

impl<B: Backend> CDLNet<B> {

    pub fn pre_process(
        x: Tensor<B, 4>,
        stride: usize,
        mask: Option<Tensor<B, 4>>,
    ) -> (Tensor<B, 4>, PaddingState<B>, Option<Tensor<B, 4>>) {

        // First step is to adjusts the overall brightness or intensity level of the input signal.
        //
        // Standard Mean Subtraction:
        // If mask is a None the function calculates the
        // average pixel value (x_mean) across all channels, height, and width for each image in
        // the batch (dimensions 1, 2, 3). It then subtracts this mean from every pixel in that
        // image: x - x_mean.
        // This centers the data around zero.
        //
        // Weighted Mean Subtraction (Masking):
        // If mask is a tensor, it calculates a weighted mean.
        // This is crucial when dealing with missing data or irregularly shaped signals.
        // The mean is calculated only over the unmasked, valid pixels.
        // The entire centered signal is then multiplied by the mask: mask * (x - x_mean).
        // This ensures masked-out pixels are set to zero while valid data remains centered.

        let mask_tensor = mask.clone().unwrap_or(Tensor::ones_like(&x));
        let x_mean = statistics::masked_mean(&x, &mask_tensor);

        // This handles both scenarios:
        // - If mask_tensor is M: M * (x - x_mean)
        // - If mask_tensor is 1: 1 * (x - x_mean)
        let x_centered = mask_tensor * (x.clone() - x_mean.clone());

        let [_batch, _c, h, w] = x.dims();

        // 2. Padding
        let pad_dims = PaddingOps::calc_pad_2d(h, w, stride);
        let [l, r, t, b] = pad_dims;
        let x_padded = x_centered.pad((l, r, t, b), 0.0);
        let mask_padded = mask.map(|m| m.pad((l, r, t, b), 0.0));

        let state = PaddingState {
            mean: x_mean,
            pad_config: pad_dims,
        };

        (x_padded, state, mask_padded)
    }

    pub fn post_process(x: Tensor<B, 4>, state: PaddingState<B>) -> Tensor<B, 4> {
        // 1. Unpad
        let [left, right, top, bottom] = state.pad_config;
        let [_, _, h, w] = x.dims();

        // Slice logic: range [start..end]
        // height: top .. h - bottom
        // width:  left .. w - right
        let x_unpadded = x.clone().slice([
            0..x.dims()[0],    // Batch
            0..x.dims()[1],    // Channel
            top..(h - bottom), // Height
            left..(w - right), // Width
        ]);

        // 2. Add Mean
        x_unpadded + state.mean
    }

    const K: usize = 30;
    const ADAPTIVE: bool = true; // Placeholder for self.adaptive

    pub fn forward(
        &self,
        y: Tensor<B, 4>,
        sigma: Option<f32>,
        mask: Option<Tensor<B, 4>>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        // Assuming s=2 from config.
        let stride: usize = 2;
        let device = y.device();

        // 1. Pre-process
        let (yp, params, mask_padded) = Self::pre_process(y, stride, mask);
        let mask_val = mask_padded.unwrap_or(Tensor::ones_like(&yp)); // Use 1.0 if no mask

        // 2. THRESHOLD SCALE-FACTOR c
        let c_scalar: f32 = match sigma {
            Some(s) if Self::ADAPTIVE => s / 255.0,
            _ => 0.0,
        };

        let c: Tensor<B, 5> = if c_scalar == 0.0 {
            Tensor::zeros([1, 1, 1, 1, 1], &device)
        } else {
            Tensor::full([1, 1, 1, 1, 1], c_scalar, &device)
        };

        // === 3. LISTA Initialization ===
        // t0: [1, 2, M, 1, 1]
        let t0 = self.t.val().slice([0..1]);

        // t_base: [1, 1, M, 1, 1] (Noise-Independent Base Threshold)
        let t_base = t0.clone().slice([0..1, 0..1]);

        // t_adaptive_factor: [1, 1, M, 1, 1] (Noise-Adaptive Factor)
        let t_adaptive_factor = t0.clone().slice([0..1, 1..2]);

        // Final noise-adaptive threshold
        let threshold = t_base + c.clone() * t_adaptive_factor;
        // --- CORE FIX: Convert [1, 1, 169, 1, 1] to [1, 1, H, W] ---

        // 1. Aggregate the M=169 dimension (index 2) into a single channel threshold.
        //    Shape: [1, 1, 1, 1, 1] (or whatever is left after mean_dim)
        let threshold_scalar = threshold.clone().mean_dim(2).mean_dim(3).mean_dim(4);

        // 2. Reshape to [1, 1, 1, 1] for 4D expansion
        let threshold_4d_scalar = threshold_scalar.reshape([1, 1, 1, 1]);

        // 3. Expand spatially to match the input data dimensions (yp.dims())
        let threshold_0_broadcasted = threshold_4d_scalar.expand(yp.dims());

        // z = ST(self.A[0](yp), threshold)
        let mut z = soft_threshold(self.A[0].forward(yp.clone()), threshold_0_broadcasted);

        // === 4. LISTA Iterations ===
        for k in 1..Self::K {
            let tk = self.t.val().slice([k..k + 1]); // [1, 2, M, 1, 1]
            let tk_base = tk.clone().slice([0..1, 0..1]);
            let tk_adaptive_factor = tk.clone().slice([0..1, 1..2]);

            // Calculate current iteration 5D threshold
            let threshold_5d_k = tk_base
                + c.clone()
                    .expand(tk_adaptive_factor.dims())
                    .mul(tk_adaptive_factor);

            // Broadcast FIX repeated for the loop (similar aggregation and expansion)
            let threshold_scalar_k = threshold_5d_k.mean_dim(2).mean_dim(3).mean_dim(4);
            let threshold_4d_scalar_k = threshold_scalar_k.reshape([1, 1, 1, 1]);
            let threshold_k_broadcasted = threshold_4d_scalar_k.expand(z.dims()); // Expand to z's shape

            // The LISTA update formula:
            let b_of_z = self.B[k].forward(z.clone());
            let error_signal = mask_val.clone() * b_of_z;
            let residual = error_signal - yp.clone();
            let a_of_residual = self.A[k].forward(residual);
            let z_update = z - a_of_residual;

            // 5. ST(...)
            z = soft_threshold(z_update, threshold_k_broadcasted);
        }

        // === 5. DICTIONARY SYNTHESIS ===
        let D = &self.B[0];
        let xphat = D.forward(z.clone());

        // === 6. Post-process ===
        let xhat = Self::post_process(xphat, params);

        (xhat, z)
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
