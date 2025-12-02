pub mod image_tools {
    use burn::prelude::{Backend, Shape, TensorData};
    use burn::tensor::Device;
    use burn::Tensor;
    use image::{GrayImage, Luma};

    pub fn open_as_grayscale_tensor<B: Backend>(path: &str, device: &Device<B>) -> Tensor<B, 4> {
        let img = image::open(path).expect("Failed to open image");
        let width = img.width() as usize;
        let height = img.height() as usize;
        let gray: GrayImage = img.into_luma8();

        // Convert to Vec<f32> in range [0.0, 1.0]
        let vec_f32: Vec<f32> = gray.pixels().map(|p| (p[0] as f32) / 255.0).collect();
        // Final tensor: [1, 1, H, W] — NCHW format
        let shape = Shape::new([1, 1, height, width]);
        Tensor::from_data(TensorData::new(vec_f32, shape), device)
    }

    /// Convert a Burn tensor `[1, 1, H, W]` → grayscale image.
    /// Supports input in [0,1] or [0,255].
    pub fn tensor_to_gray_image<B: Backend>(tensor: &Tensor<B, 4>) -> GrayImage {
        // 1) Move tensor data to CPU (host) in a simple Vec<f32>
        let data: TensorData = tensor.clone().to_data();
        // Extract shape [1, 1, H, W]
        let [_b, _c, h, w] = data.shape[..] else {
            panic!("Tensor must be [1,1,H,W]");
        };
        // Values are stored in data.iter::<f32>()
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
}
