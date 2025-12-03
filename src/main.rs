#![recursion_limit = "256"]
mod algorithms;
mod cdlnet;
mod utils;

use crate::cdlnet::{CDLNet, CDLNetConfig, CDLNetRecord};
use burn::Tensor;
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, Recorder};
use burn_import::safetensors::SafetensorsFileRecorder;
use crate::utils::image_tools::image_tools::{open_as_grayscale_tensor, tensor_to_gray_image};

const ASSETS_DIR: &str = "assets";
const MODEL_PATH: &str = "trained_nets/cdlnet-s2030.safetensors";

type Backend = Wgpu;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device: WgpuDevice = Default::default();

    println!("Loading Safetensors model weights from file: {MODEL_PATH}");
    let record: CDLNetRecord<Backend> = SafetensorsFileRecorder::<FullPrecisionSettings>::default()
        .load(MODEL_PATH.into(), &device)
        .expect("Should decode state successfully");

    let model: CDLNet<Backend> = CDLNetConfig::init(&device).load_record(record);
    println!("Model loaded.");

    let image_path = "assets/MRI.png";
    let input_tensor: Tensor<Backend, 4> = open_as_grayscale_tensor(image_path, &device);
    println!("Ready for inference! Shape: {:?}", input_tensor.dims());

    let (xhat, _z) = model.forward(input_tensor, None, None);
    let output_image = tensor_to_gray_image(&xhat);
    output_image.save(format!("{}/{}", ASSETS_DIR, image_path))?;

    Ok(())
}
