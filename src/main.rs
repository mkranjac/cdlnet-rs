#![recursion_limit = "256"]
mod algorithms;
mod cdlnet;

use crate::cdlnet::{CDLNet, CDLNetConfig, CDLNetRecord};
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, Recorder};
use burn_import::safetensors::SafetensorsFileRecorder;

const INPUT_DIR: &str = "assets";
const OUTPUT_DIR: &str = "assets_denoised";
const MODEL_PATH: &str = "trained_nets/cdlnet-s2030.safetensors";

type Backend = Wgpu;

fn main() {
    println!("Loading Safetensors model weights from file: {MODEL_PATH}");

    let device: WgpuDevice = Default::default();

    // Load weights from Safetensors file
    let record: CDLNetRecord<Backend> = SafetensorsFileRecorder::<FullPrecisionSettings>::default()
        .load(MODEL_PATH.into(), &device)
        .expect("Should decode state successfully");

    let model: CDLNet<Backend> = CDLNetConfig::init(&device).load_record(record);

    println!("Model loaded.");
}
