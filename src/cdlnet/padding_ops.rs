use burn::Tensor;
use burn::prelude::{Backend, s};

pub struct ProcessingState<B: Backend> {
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

    /// Reflect pad a 4-D tensor [B, C, H, W].
    /// `pad` = [left, right, top, bottom]
    pub fn reflect_pad<B: Backend>(x: &Tensor<B, 4>, pad: [usize; 4]) -> Tensor<B, 4> {
        let [pad_left, pad_right, pad_top, pad_bottom] = pad;
        let mut x_padded = x.clone();

        // --- Pad height (top) ---
        if pad_top > 0 {
            // take first pad_top rows **excluding the first row** and flip
            let top = x_padded
                .clone()
                .slice(s![.., .., 1..=pad_top, ..])
                .flip([2]);
            x_padded = Tensor::cat(vec![top, x_padded], 2);
        }

        // --- Pad height (bottom) ---
        if pad_bottom > 0 {
            let h_new = x_padded.dims()[2];
            // take last pad_bottom rows **excluding last row** and flip
            let bottom = x_padded
                .clone()
                .slice(s![.., .., (h_new - pad_bottom - 1)..(h_new - 1), ..])
                .flip([2]);
            x_padded = Tensor::cat(vec![x_padded, bottom], 2);
        }

        // --- Pad width (left) ---
        if pad_left > 0 {
            let left = x_padded
                .clone()
                .slice(s![.., .., .., 1..=pad_left])
                .flip([3]);
            x_padded = Tensor::cat(vec![left, x_padded], 3);
        }

        // --- Pad width (right) ---
        if pad_right > 0 {
            let w_new = x_padded.dims()[3];
            let right = x_padded
                .clone()
                .slice(s![.., .., .., (w_new - pad_right - 1)..(w_new - 1)])
                .flip([3]);
            x_padded = Tensor::cat(vec![x_padded, right], 3);
        }

        x_padded
    }
}

#[cfg(test)]
mod padding_tests {
    use super::*;

    use burn::backend::ndarray::NdArrayDevice;

    type B = burn::backend::NdArray;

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

    #[test]
    fn test_reflect_pad() {
        let device: NdArrayDevice = Default::default();

        let tensor: Tensor<B, 4> = Tensor::from_data([[[[1, 2, 3], [4, 5, 6]]]], &device);
        let result: Tensor<B, 4> = PaddingOps::reflect_pad(&tensor, [1, 1, 1, 1]);
        let expected: burn::Tensor<B, 4> = Tensor::from_data(
            [[[
                [5, 4, 5, 6, 5],
                [2, 1, 2, 3, 2],
                [5, 4, 5, 6, 5],
                [2, 1, 2, 3, 2],
            ]]],
            &device,
        );
        assert!(result.all_close(expected, None, None))
    }
}
