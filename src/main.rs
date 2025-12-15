#![recursion_limit = "256"]
mod algorithms;
mod cdlnet;
mod utils;

use crate::algorithms::statistics::psnr;
use crate::cdlnet::cdlnet_config::CDLNetConfig;
use crate::cdlnet::{CDLNet, CDLNetRecord};
use crate::utils::image_tools::{gen_bayer_mask, tensor_to_gray_image};
use crate::utils::image_tools::{open_as_1d_tensor, tensor_to_image};
use crate::utils::noise_estimation::wavelet_mad;
use burn::Tensor;
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, Recorder};
use burn_import::safetensors::SafetensorsFileRecorder;
use clap::Parser;

type Backend = Wgpu;

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    /// Path to the image to process
    #[arg(short, long)]
    image: String,

    /// DNN to use: "cdlnet" or "jdd-cdlnet"
    #[arg(short, long)]
    network: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let (model_path, is_color, config_fn): (&str, bool, fn() -> CDLNetConfig) =
        match args.network.as_str() {
            "cdlnet" => (
                "trained_nets/cdlnet-s2030.safetensors",
                false,
                CDLNetConfig::cdlnet,
            ),
            "jdd-cdlnet" => (
                "trained_nets/JDD_CDLNet-s0120.safetensors",
                true,
                CDLNetConfig::jdd,
            ),
            other => {
                eprintln!("Unknown network '{}'. Use 'cdlnet' or 'jdd-cdlnet'.", other);
                std::process::exit(1);
            }
        };

    let device: WgpuDevice = Default::default();

    println!("Loading Safetensors from file: {}", model_path);
    let record: CDLNetRecord<Backend> = SafetensorsFileRecorder::<FullPrecisionSettings>::default()
        .load(model_path.into(), &device)
        .expect("Failed to read weights from safetensors");

    let model: CDLNet<Backend> = config_fn().init(&device).load_record(record);
    println!("Ready for inference!");

    // Load image once
    let input_tensor: Tensor<Backend, 4> = open_as_1d_tensor(&args.image, is_color, &device);
    println!("Input tensor shape: {:?}", input_tensor.dims());

    // Prepare sigma and mask
    let sigma_hat: Tensor<Backend, 4> = wavelet_mad(&input_tensor);
    let mask: Tensor<Backend, 4> = if is_color {
        gen_bayer_mask(&input_tensor)
    } else {
        Tensor::ones_like(&input_tensor)
    };

    // Raw input for computing PSNR
    let input_for_psnr: Tensor<Backend, 4> = input_tensor.clone();

    // Inference
    let (x_hat, _z) = model.forward(input_tensor, sigma_hat, mask);

    // Save output image
    if is_color {
        let output_image = tensor_to_image(&x_hat);
        output_image.save("assets/output_color.png")?;
    } else {
        let output_image = tensor_to_gray_image(&x_hat);
        output_image.save("assets/output_gray.png")?;
    }

    let psnr_val = psnr(&input_for_psnr, &x_hat);
    println!("Psnr: {:.2} dB", psnr_val);

    Ok(())
}
