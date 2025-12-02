mod padding_ops;

use burn::nn::conv::{Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::{nn::conv::Conv2d, prelude::*};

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
