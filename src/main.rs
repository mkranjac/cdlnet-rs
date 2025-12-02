mod cdlnet;

use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::record::{FullPrecisionSettings, Recorder};
use burn::tensor::Tensor;
use burn_import::safetensors::SafetensorsFileRecorder;

const INPUT_DIR: &str = "assets";
const OUTPUT_DIR: &str = "assets_denoised";
const MODEL_PATH: &str = "trained_nets/cdlnet-s2030.safetensors";

// Type alias for the backend to use.
type Backend = Wgpu;

fn main() {
    println!("Loading Safetensors model weights from file: {MODEL_PATH}");

    let device: WgpuDevice = Default::default();

    // let record: ModelRecord<B>  = SafetensorsFileRecorder::<FullPrecisionSettings>::default()
    //     .load(MODEL_PATH.into(), &device).expect("Failed to load Safetensors model weights");

    // Creation of two tensors, the first with explicit values and the second one with ones, with the same shape as the first
    let tensor_1: Tensor<Backend, 2> =
        Tensor::<Backend, 2>::from_data([[2., 3.], [4., 5.]], &device);
    let tensor_2: Tensor<Backend, 2> = Tensor::<Backend, 2>::ones_like(&tensor_1);

    // Print the element-wise addition (done with the WGPU backend) of the two tensors.
    println!("{}", tensor_1 + tensor_2);
}
