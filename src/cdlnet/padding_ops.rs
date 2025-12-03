use burn::Tensor;
use burn::prelude::Backend;

pub struct PaddingState<B: Backend> {
    pub mean: Tensor<B, 4>,
    pub pad_config: [usize; 4], // [left, right, top, bottom]
}

pub struct PaddingOps {}
impl PaddingOps {
    /// Calculates (left, right, top, bottom) padding to make dimensions divisible by stride
    pub fn calc_pad_2d(h: usize, w: usize, stride: usize) -> [usize; 4] {
        let pad_h = (stride - (h % stride)) % stride;
        let pad_w = (stride - (w % stride)) % stride;

        // Split padding evenly: [left, right, top, bottom]
        let pad_left = pad_w / 2;
        let pad_right = pad_w - pad_left;
        let pad_top = pad_h / 2;
        let pad_bottom = pad_h - pad_top;

        [pad_left, pad_right, pad_top, pad_bottom]
    }

    /// Helper to apply padding using Burn's standard pad function
    /// Input pads: [left, right, top, bottom]
    pub fn pad_tensor<B: Backend>(tensor: Tensor<B, 4>, pads: [usize; 4]) -> Tensor<B, 4> {
        let [left, right, top, bottom] = pads;
        // For 4D [B, C, H, W], we want to pad H and W.
        // Padding list: [0,0] (B), [0,0] (C), [top, bottom] (H), [left, right] (W)
        tensor.pad(
            <(usize, usize, usize, usize)>::from([top, bottom, left, right]), // [d0, d1, d2_top, d2_bot, d3_l, d3_r] ?
            0.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calc_pad_2d() {
        // --- Case 1: divisible by stride (no padding needed) ---
        assert_eq!(PaddingOps::calc_pad_2d(16, 32, 8), [0, 0, 0, 0]);
        assert_eq!(PaddingOps::calc_pad_2d(8, 8, 4), [0, 0, 0, 0]);

        // --- Case 2: not divisible by stride, even padding ---
        // h=15, w=31, stride=8 -> pad_h=1, pad_w=1 -> split: 0,1 / 0,1
        assert_eq!(PaddingOps::calc_pad_2d(15, 31, 8), [0, 1, 0, 1]);

        // --- Case 3: not divisible, odd padding ---
        // h=17, w=33, stride=8 -> pad_h=7, pad_w=7 -> split: 3,4 / 3,4
        assert_eq!(PaddingOps::calc_pad_2d(17, 33, 8), [3, 4, 3, 4]);

        // --- Case 4: stride = 1 (always divisible) ---
        assert_eq!(PaddingOps::calc_pad_2d(1, 1, 1), [0, 0, 0, 0]);
        assert_eq!(PaddingOps::calc_pad_2d(10, 10, 1), [0, 0, 0, 0]);

        // --- Case 5: small dimensions less than stride ---
        // h=3, w=5, stride=8 -> pad_h=5, pad_w=3 -> split: 1,2 / 2,3
        assert_eq!(PaddingOps::calc_pad_2d(3, 5, 8), [1, 2, 2, 3]);

        // --- Case 6: h divisible, w not divisible ---
        assert_eq!(PaddingOps::calc_pad_2d(16, 31, 8), [0, 1, 0, 0]);

        // --- Case 7: h not divisible, w divisible ---
        assert_eq!(PaddingOps::calc_pad_2d(17, 32, 8), [0, 0, 3, 4]);
    }
}
