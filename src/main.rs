#![recursion_limit = "256"]
mod algorithms;
mod cdlnet;
mod utils;

use crate::algorithms::statistics::psnr;
use crate::cdlnet::jdd_cdlnet_config::JDDCDLNetConfig;
use crate::cdlnet::{CDLNet, CDLNetRecord};
use crate::utils::image_tools::gen_bayer_mask;
use crate::utils::image_tools::image_tools::{open_as_1d_tensor, tensor_to_image};
use crate::utils::noise_estimation::wavelet_mad;
use burn::Tensor;
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, Recorder};
use burn_import::safetensors::SafetensorsFileRecorder;

const MODEL_PATH: &str = "trained_nets/cdlnet-s2030.safetensors";
const COLOR_MODEL_PATH: &str = "trained_nets/JDD_CDLNet-s0120.safetensors";

type Backend = Wgpu;
//
// fn main() -> Result<(), Box<dyn std::error::Error>> {
//     let device: WgpuDevice = Default::default();
//
//     println!("Loading Safetensors from file: {MODEL_PATH}");
//     let record: CDLNetRecord<Backend> = SafetensorsFileRecorder::<FullPrecisionSettings>::default()
//         .load(MODEL_PATH.into(), &device)
//         .expect("Failed to read weights from safetensors");
//
//     let model: CDLNet<Backend> = CDLNetConfig::new().init(&device).load_record(record);
//     println!("Ready for inference!");
//
//     let image_path = "assets/MRI.png";
//     let input_tensor: Tensor<Backend, 4> = open_as_1d_tensor(image_path, false, &device);
//     println!("Input tensor shape: {:?}", input_tensor.clone().dims());
//
//     let sigma_hat: Tensor<Backend, 4> = wavelet_mad(&input_tensor);
//     let mask: Tensor<Backend, 4> = Tensor::ones_like(&input_tensor);
//     let (x_hat, _) = model.forward(input_tensor.clone(), sigma_hat, mask);
//     let output_image = tensor_to_gray_image(&x_hat);
//     output_image.save("assets/MRI_enhanced.png")?;
//
//     let psnr = psnr(&input_tensor, &x_hat);
//     println!("Psnr: {:.2} dB", psnr);
//
//     Ok(())
// }

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device: WgpuDevice = Default::default();

    println!("Loading Safetensors from file: {MODEL_PATH}");
    let record: CDLNetRecord<Backend> = SafetensorsFileRecorder::<FullPrecisionSettings>::default()
        .load(COLOR_MODEL_PATH.into(), &device)
        .expect("Failed to read weights from safetensors");

    let model: CDLNet<Backend> = JDDCDLNetConfig::new().init(&device).load_record(record);
    println!("Ready for inference!");

    let image_path = "assets/parrots.jpeg";
    let input_tensor: Tensor<Backend, 4> = open_as_1d_tensor(image_path, true, &device);
    println!("Input tensor shape: {:?}", input_tensor.clone().dims());

    let sigma_hat: Tensor<Backend, 4> = wavelet_mad(&input_tensor);
    let mask = gen_bayer_mask(&input_tensor);
    let (x_hat, _) = model.forward(input_tensor.clone(), sigma_hat, mask);

    let output_image = tensor_to_image(&x_hat);
    output_image.save("assets/parrots_enhanced.png")?;

    let psnr = psnr(&input_tensor, &x_hat);
    println!("Psnr: {:.2} dB", psnr);

    Ok(())
}
