use burn::prelude::Backend;
use burn::Tensor;

pub struct PaddingState<B: Backend> {
    pub mean: Tensor<B, 4>,
    pub pad_config: [usize; 4], // [left, right, top, bottom]
}

pub struct PaddingOps {}
impl PaddingOps {
    /// Calculates (left, right, top, bottom) padding to make dimensions divisible by stride
    pub fn calc_pad_2d(h: usize, w: usize, stride: usize) -> [usize; 4] {
        // Calculate padding for Width (W) -> (left, right)
        let [pad_left, pad_right] = Self::calc_pad_1d(w, stride);

        // Calculate padding for Height (H) -> (top, bottom)
        let [pad_top, pad_bottom] = Self::calc_pad_1d(h, stride);

        [pad_left, pad_right, pad_top, pad_bottom]
    }

    /// Calculates pad sizes for length L 1D signal to be divided by M.
    pub fn calc_pad_1d(l: usize, m: usize) -> [usize; 2] {
        let pad = (m - (l % m)) % m;
        let l = pad / 2;
        let r = pad - l;
        [l, r]
    }
}

#[cfg(test)]
mod padding_tests {
    use super::*;

    #[test]
    fn test_calc_pad_1d() {
        assert_eq!(PaddingOps::calc_pad_1d(10, 4), [1, 1]);
        assert_eq!(PaddingOps::calc_pad_1d(11, 4), [0, 1]);
        assert_eq!(PaddingOps::calc_pad_1d(12, 4), [0, 0]);
        assert_eq!(PaddingOps::calc_pad_1d(13, 4), [1, 2]);
    }

    #[test]
    fn test_calc_pad_2d() {
        // --- Case 1: divisible by stride (no padding needed) ---
        assert_eq!(PaddingOps::calc_pad_2d(16, 32, 8), [0, 0, 0, 0]);
        assert_eq!(PaddingOps::calc_pad_2d(8, 8, 4), [0, 0, 0, 0]);

        // --- Case 2: not divisible by stride, even padding ---
        assert_eq!(PaddingOps::calc_pad_2d(15, 31, 8), [0, 1, 0, 1]);

        // --- Case 3: not divisible, odd padding ---
        assert_eq!(PaddingOps::calc_pad_2d(17, 33, 8), [3, 4, 3, 4]);

        // --- Case 4: stride = 1 (always divisible) ---
        assert_eq!(PaddingOps::calc_pad_2d(1, 1, 1), [0, 0, 0, 0]);
        assert_eq!(PaddingOps::calc_pad_2d(10, 10, 1), [0, 0, 0, 0]);

        // --- Case 5: small dimensions less than stride ---
        assert_eq!(PaddingOps::calc_pad_2d(3, 5, 8), [1, 2, 2, 3]);

        // --- Case 6: h divisible, w not divisible ---
        assert_eq!(PaddingOps::calc_pad_2d(16, 31, 8), [0, 1, 0, 0]);

        // --- Case 7: h not divisible, w divisible ---
        assert_eq!(PaddingOps::calc_pad_2d(17, 32, 8), [0, 0, 3, 4]);
    }
}
