use burn::Tensor;
use burn::prelude::{Backend, s};

pub mod image_tools {
    use burn::Tensor;
    use burn::prelude::{Backend, TensorData};
    use burn::tensor::Device;
    use image::{GrayImage, Luma, Rgb, RgbImage};

    /// Open image and return  Burn tensor `[B, C, H, W]`
    /// Convert data to Vec<f32> in range [0.0, 1.0]
    pub fn open_as_1d_tensor<B: Backend>(
        path: &str,
        is_rgb: bool,
        device: &Device<B>,
    ) -> Tensor<B, 4> {
        let img = image::open(path).expect("Should be able to load image");
        let height = img.height() as usize;
        let width = img.width() as usize;

        let (data, channel) = match is_rgb {
            true => (img.into_rgb8().into_raw(), 3),
            false => (img.into_luma8().into_raw(), 1),
        };

        let t = Tensor::<B, 3>::from_data(
            TensorData::new(data, [height, width, channel]).convert::<B::FloatElem>(),
            device,
        )
        .permute([2, 0, 1]) // [C, H, W];
            / 255; // normalize between [0, 1] across all channels

        t.unsqueeze::<4>() // [B, C, H, W]
    }

    /// Convert a Burn tensor `[1, 1, H, W]` -> grayscale image.
    /// Supports input in [0,1] or [0,255].
    pub fn tensor_to_gray_image<B: Backend>(tensor: &Tensor<B, 4>) -> GrayImage {
        // 1) Move tensor data to CPU (host) in a simple Vec<f32>
        let data: TensorData = tensor.clone().to_data();
        // Extract shape [1, 1, H, W]
        let [_b, _c, h, w] = data.shape[..] else {
            panic!("Tensor must be [1,1,H,W]");
        };
        let arr: Vec<f32> = data.iter::<f32>().collect();
        // Detect scale: [0,1] or [0,255]
        let max_val = arr.iter().copied().fold(0.0_f32, f32::max);
        let scale = if max_val <= 1.0 { 255.0 } else { 1.0 };

        let mut img = GrayImage::new(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let v = arr[idx] * scale;
                let px = v.round().clamp(0.0, 255.0) as u8;
                img.put_pixel(x as u32, y as u32, Luma([px]));
            }
        }
        img
    }

    /// Convert a Burn tensor `[1, 3, H, W]` -> color image.
    /// Supports input in [0,1] or [0,255].
    pub fn tensor_to_image<B: Backend>(tensor: &Tensor<B, 4>) -> RgbImage {
        // 1) Move tensor data to CPU (host) in a simple Vec<f32>
        let data: TensorData = tensor.clone().to_data();
        // Extract shape [1, 1, H, W]
        let [_, c, h, w] = data.shape[..] else {
            panic!("Tensor must be [1,3,H,W]");
        };
        assert_eq!(c, 3, "Tensor must have 3 channels for RGB");

        let arr: Vec<f32> = data.iter::<f32>().collect();

        // Detect scale: [0,1] or [0,255]
        let max_val = arr.iter().copied().fold(0.0_f32, f32::max);
        let scale = if max_val <= 1.0 { 255.0 } else { 1.0 };

        let mut img = RgbImage::new(w as u32, h as u32);

        for y in 0..h {
            for x in 0..w {
                // compute index for each channel
                let idx_r = 0 * h * w + y * w + x; // channel 0
                let idx_g = 1 * h * w + y * w + x; // channel 1
                let idx_b = 2 * h * w + y * w + x; // channel 2

                let r = (arr[idx_r] * scale).round().clamp(0.0, 255.0) as u8;
                let g = (arr[idx_g] * scale).round().clamp(0.0, 255.0) as u8;
                let b = (arr[idx_b] * scale).round().clamp(0.0, 255.0) as u8;

                img.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
            }
        }

        img
    }
}

/// Generate an RGGB Bayer mask with shape [B, 3, H, W]
/// Input `x` is only used to read batch size and spatial dims.
pub fn gen_bayer_mask<B: Backend>(x: &Tensor<B, 4>) -> Tensor<B, 4> {
    let [b, c, h, w] = x.shape().dims();
    assert_eq!(c, 3, "gen_bayer_mask expects input with 3 channels (R,G,B)");

    // 2x2 patterns for RGGB (per-channel)
    // R: [[1,0],
    //     [0,0]]
    let r_pat = Tensor::<B, 1>::from_data([1.0f32, 0.0, 0.0, 0.0], &x.device()).reshape([2, 2]);

    // G: [[0,1],
    //     [1,0]]
    let g_pat = Tensor::<B, 1>::from_data([0.0f32, 1.0, 1.0, 0.0], &x.device()).reshape([2, 2]);

    // B: [[0,0],
    //     [0,1]]
    let b_pat = Tensor::<B, 1>::from_data([0.0f32, 0.0, 0.0, 1.0], &x.device()).reshape([2, 2]);

    // number of times to tile the 2x2 pattern to cover H x W
    let tiles_h = (h + 1) / 2; // ceil(h/2)
    let tiles_w = (w + 1) / 2; // ceil(w/2)

    // tile to at least H x W (result shape: [2*tiles_h, 2*tiles_w])
    let r_tiled = r_pat.repeat(&[tiles_h, tiles_w]); // [2*tiles_h, 2*tiles_w]
    let g_tiled = g_pat.repeat(&[tiles_h, tiles_w]);
    let b_tiled = b_pat.repeat(&[tiles_h, tiles_w]);

    // slice to exact H,W
    let r_hw = r_tiled.slice(s![0..h, 0..w]).reshape([1, 1, h, w]);
    let g_hw = g_tiled.slice(s![0..h, 0..w]).reshape([1, 1, h, w]);
    let b_hw = b_tiled.slice(s![0..h, 0..w]).reshape([1, 1, h, w]);

    // concatenate into channels dim -> [1, 3, H, W]
    let mask_single = Tensor::<B, 4>::cat(vec![r_hw, g_hw, b_hw], 1);

    // repeat across batch dimension -> [B, 3, H, W]
    mask_single.repeat(&[b, 1, 1, 1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::ndarray::NdArrayDevice;
    type B = burn::backend::NdArray;

    #[test]
    fn test_gen_bayer_mask_shape_and_values() {
        let device: NdArrayDevice = Default::default();
        // create dummy input only to provide shapes & device
        let x = Tensor::<B, 4>::zeros([2, 3, 5, 7], &device);
        let m = gen_bayer_mask(&x);

        // shape
        assert_eq!(m.shape().dims(), [2, 3, 5, 7]);

        // spot-check a few RGGB positions for the first batch
        // R at (0,0)
        let r00 = m.clone().slice(s![0..1, 0..1, 0..1, 0..1]).into_scalar();
        assert_eq!(r00, 1.0f32);

        // G at (0,1)
        let g01 = m.clone().slice(s![0..1, 1..2, 0..1, 1..2]).into_scalar();
        assert_eq!(g01, 1.0f32);

        // G at (1,0)
        let g10 = m.clone().slice(s![0..1, 1..2, 1..2, 0..1]).into_scalar();
        assert_eq!(g10, 1.0f32);

        // B at (1,1)
        let b11 = m.clone().slice(s![0..1, 2..3, 1..2, 1..2]).into_scalar();
        assert_eq!(b11, 1.0f32);

        // check other positions are zero where expected (example)
        let r01 = m.clone().slice(s![0..1, 0..1, 0..1, 1..2]).into_scalar();
        assert_eq!(r01, 0.0f32);
    }
}
