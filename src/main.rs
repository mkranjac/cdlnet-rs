#![recursion_limit = "256"]
mod algorithms;
mod cdlnet;
mod utils;

use crate::cdlnet::{CDLNet, CDLNetConfig, CDLNetRecord};
use crate::utils::image_tools::image_tools::{open_as_grayscale_tensor, tensor_to_gray_image};
use crate::utils::noise_estimation::wavelet_mad;
use burn::Tensor;
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, Recorder};
use burn_import::safetensors::SafetensorsFileRecorder;

const MODEL_PATH: &str = "trained_nets/cdlnet-s2030.safetensors";

type Backend = Wgpu;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device: WgpuDevice = Default::default();

    println!("Loading Safetensors model weights from file: {MODEL_PATH}");
    let record: CDLNetRecord<Backend> = SafetensorsFileRecorder::<FullPrecisionSettings>::default()
        .load(MODEL_PATH.into(), &device)
        .expect("Should decode state successfully");

    let model: CDLNet<Backend> = CDLNetConfig::init(&device).load_record(record);

    let image_path = "assets/MRI.png";
    let input_tensor: Tensor<Backend, 4> = open_as_grayscale_tensor(image_path, &device);
    println!(
        "Ready for inference! Input tensor shape: {:?}",
        input_tensor.clone().dims()
    );

    let sigma_hat: Tensor<Backend, 4> = wavelet_mad(&input_tensor);
    let mask: Tensor<Backend, 4> = Tensor::ones_like(&input_tensor);
    let (x_hat, _) = model.forward(input_tensor, sigma_hat, mask);
    let output_image = tensor_to_gray_image(&x_hat);
    output_image.save("assets/MRI_enhanced.png")?;

    Ok(())
}
