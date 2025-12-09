pub mod image_tools {
    use burn::Tensor;
    use burn::prelude::{Backend, TensorData};
    use burn::tensor::Device;
    use image::{GrayImage, Luma};

    /// Open image and return  Burn tensor `[B, C, H, W]`
    /// Convert data to Vec<f32> in range [0.0, 1.0]
    pub fn open_as_1d_tensor<B: Backend>(
        path: &str,
        height: usize,
        width: usize,
        is_rgb: bool,
        device: &Device<B>,
    ) -> Tensor<B, 4> {
        let img = image::open(path).expect("Should be able to load image");

        let resized_img = img.resize_exact(
            width as u32,
            height as u32,
            image::imageops::FilterType::Nearest, // we don't want any preprocessing by this lib
        );

        let (data, channel) = match is_rgb {
            true => (resized_img.into_rgb8().into_raw(), 3),
            false => (resized_img.into_luma8().into_raw(), 1),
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
}
