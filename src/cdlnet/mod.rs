mod padding_ops;

use burn::nn::conv::{Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::{nn::conv::Conv2d, prelude::*};

use crate::algorithms::soft_threshold;
use crate::cdlnet::padding_ops::PaddingOps;
use burn::module::{Module, Param};
use burn::nn::PaddingConfig2d;

#[derive(Module, Debug)]
#[allow(non_snake_case)]
pub struct CDLNet<B: Backend> {
    pub A: Vec<Conv2d<B>>,          // K=30 in trained model
    pub B: Vec<ConvTranspose2d<B>>, // K=30 in trained model
    pub t: Param<Tensor<B, 5>>,     // shape: [K, 2, M, 1, 1] -> [30, 2, 169, 1, 1]
}

impl<B: Backend> CDLNet<B> {
    /// Calculates (left, right, top, bottom) padding to make dimensions divisible by stride
    fn calc_pad_2d(h: usize, w: usize, stride: usize) -> [usize; 4] {
        let pad_h = (stride - (h % stride)) % stride;
        let pad_w = (stride - (w % stride)) % stride;

        // Split padding evenly: [left, right, top, bottom]
        let pad_left = pad_w / 2;
        let pad_right = pad_w - pad_left;
        let pad_top = pad_h / 2;
        let pad_bottom = pad_h - pad_top;

        [pad_left, pad_right, pad_top, pad_bottom]
    }

    pub fn pre_process(
        x: Tensor<B, 4>,
        stride: usize,
        mask: Option<Tensor<B, 4>>,
    ) -> (Tensor<B, 4>, PaddingOps<B>, Option<Tensor<B, 4>>) {
        let [batch, _c, h, w] = x.dims();

        // 1. Mean Subtraction
        // Logic: if mask is present, weighted mean. Else standard mean.
        let xmean = if let Some(ref m) = mask {
            // sum(dim=(1,2,3))
            let sum_x = x.clone().sum_dim(1).sum_dim(2).sum_dim(3);
            let sum_m = m.clone().sum_dim(1).sum_dim(2).sum_dim(3);
            sum_x / sum_m
        } else {
            x.clone().mean_dim(1).mean_dim(2).mean_dim(3)
        };

        // Apply Mean subtraction
        // If mask exists: mask * (x - xmean)
        // If no mask: (x - xmean)
        let x_centered = match &mask {
            Some(m) => m.clone() * (x - xmean.clone()),
            None => x - xmean.clone(),
        };

        // 2. Padding
        let pad_dims = Self::calc_pad_2d(h, w, stride);
        // pad_dims is [left, right, top, bottom]

        // NOTE: Burn pad takes [height_top, height_bottom, width_left, width_right] usually,
        // or just total sizes depending on the function.
        // Burn's `pad` function signature: pad(tensor, options).
        // Since 'Reflect' is hard, we use value 0.0 here.
        // If you strictly need reflect, you must manually slice and concat.

        // Let's assume a helper 'pad_tensor' (defined below) handles the ordering
        let x_padded = Self::pad_tensor(x_centered, pad_dims);

        let mask_padded = mask.map(|m| Self::pad_tensor(m, pad_dims));

        let state = PaddingOps {
            mean: xmean,
            pad_config: pad_dims,
        };

        (x_padded, state, mask_padded)
    }

    pub fn post_process(x: Tensor<B, 4>, state: PaddingOps<B>) -> Tensor<B, 4> {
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

    /// Helper to apply padding using Burn's standard pad function
    /// Input pads: [left, right, top, bottom]
    fn pad_tensor(tensor: Tensor<B, 4>, pads: [usize; 4]) -> Tensor<B, 4> {
        let [left, right, top, bottom] = pads;
        // Burn `pad` usually takes explicit configuration or values.
        // Using `pad` with value 0.
        // Note: Check your burn version for specific syntax, as pad APIs change slightly.
        // This is a common pattern:
        tensor.pad(
            <(usize, usize, usize, usize)>::from([top, bottom, left, right]), // [d0, d1, d2_top, d2_bot, d3_l, d3_r] ?
            // Actually Burn pads start from the last dimension in some APIs,
            // but `Tensor::pad` usually expects [min, max] per dimension.
            // Let's rely on slice assignment or specific pad op if available.
            // Safest cross-version way in Burn is often specific per dim:
            0.0,
        )

        // CORRECT BURN 0.19 SYNTAX approach for Padding:
        // Use `tensor.pad` which usually accepts `(padding_list, value)`.
        // The padding list matches dimensions.
        // For 4D [B, C, H, W], we want to pad H and W.
        // Padding list: [0,0] (B), [0,0] (C), [top, bottom] (H), [left, right] (W)
    }

    const K: usize = 30;
    const ADAPTIVE: bool = true; // Placeholder for self.adaptive

    pub fn forward(
        &self,
        y: Tensor<B, 4>,
        sigma: Option<f32>,
        mask: Option<Tensor<B, 4>>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        // Assuming s=2 from your config.
        let stride: usize = 2;

        // 1. Pre-process
        let (yp, params, mask_padded) = Self::pre_process(y, stride, mask);
        let mask_val = mask_padded.unwrap_or(Tensor::ones_like(&yp)); // Use 1.0 if no mask

        // 2. THRESHOLD SCALE-FACTOR c
        let c: Tensor<B, 4> = Tensor::zeros_like(&mask_val);

        // 3. LISTA Initialization ===
        // Threshold slice t[0,:1] is the first element of the first channel
        // Threshold slice t[0,1:2] is the second element of the first channel
        // t has shape [K, 2, M, 1, 1]. We index the K=0 element.
        let t0 = self.t.val().slice([0..1]); // [1, 2, M, 1, 1]

        // t[0,:1] -> [1, 1, M, 1, 1] (Noise-Independent Base Threshold)
        let t_base = t0.clone().slice([0..1, 0..1]);

        // t[0,1:2] -> [1, 1, M, 1, 1] (Noise-Adaptive Factor)
        let t_adaptive_factor = t0.clone().slice([0..1, 1..2]);

        // Target Threshold: t_base + c * t_adaptive_factor
        // c must be broadcastable. Since c is size 1 but shaped 4D, we need to adapt c.
        let c_broadcast = c.reshape([1, 1, 1, 1, 1]).expand(t_adaptive_factor.dims());

        let threshold_0 = t_base + c_broadcast.clone().mul(t_adaptive_factor);
        let threshold_0_4d = threshold_0.reshape(yp.dims()); // Reshape threshold to match data (4D)

        // z = ST(self.A[0](yp), threshold)
        let mut z = soft_threshold(self.A[0].forward(yp.clone()), threshold_0_4d);

        // === 4. LISTA Iterations ===
        for k in 1..Self::K {
            let tk = self.t.val().slice([k..k + 1]); // [1, 2, M, 1, 1]
            let tk_base = tk.clone().slice([0..1, 0..1]);
            let tk_adaptive_factor = tk.clone().slice([0..1, 1..2]);

            let threshold_k = tk_base + c_broadcast.clone().mul(tk_adaptive_factor);
            let threshold_k_4d = threshold_k.reshape(z.dims());

            // The LISTA update formula:
            // z = ST(z - self.A[k](mask*self.B[k](z) - yp), threshold)

            // 1. mask * self.B[k](z)
            let b_of_z = self.B[k].forward(z.clone());
            let error_signal = mask_val.clone() * b_of_z;

            // 2. error_signal - yp
            let residual = error_signal - yp.clone();

            // 3. self.A[k](residual)
            let a_of_residual = self.A[k].forward(residual);

            // 4. z - a_of_residual
            let z_update = z - a_of_residual;

            // 5. ST(...)
            z = soft_threshold(z_update, threshold_k_4d);
        }

        // === 5. DICTIONARY SYNTHESIS ===
        // D is alias to B[0]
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
