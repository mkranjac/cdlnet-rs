use burn::nn::conv::{Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::{nn::conv::Conv2d, prelude::*};

use burn::module::{Module, Param};
use burn::nn::PaddingConfig2d;

#[derive(Module, Debug)]
#[allow(non_snake_case)]
pub struct CDLNet<B: Backend> {
    pub A: [Conv2d<B>; 30],          // K=30 in trained model
    pub B: [ConvTranspose2d<B>; 30], // K=30 in trained model
    pub D: ConvTranspose2d<B>,       // alias to B[0]
    pub t: Param<Tensor<B, 5>>,      // shape: [K, 2, M, 1, 1] -> [30, 2, 169, 1, 1]
}

#[derive(Config, Debug)]
pub struct CDLNetConfig {}

impl CDLNetConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> CDLNet<B> {
        let K: usize = 30;
        let M: usize = 169;
        let P: usize = 7;
        let s: usize = 2;
        let C: usize = 1;
        let t0: i32 = 0;

        let padding = (P - 1) / 2;

        let A: [Conv2d<B>; 30] = std::array::from_fn(|_| {
            Conv2dConfig::new([C, M], [P, P])
                .with_stride([s, s])
                .with_bias(false)
                .with_padding(PaddingConfig2d::Explicit(padding, padding))
                .init(device)
        });

        let B: [ConvTranspose2d<B>; 30] = std::array::from_fn(|_| {
            ConvTranspose2dConfig::new([M, C], [P, P])
                .with_stride([s, s])
                .with_bias(false)
                .with_padding([padding, padding])
                .with_padding_out([s - 1, s - 1])
                .init(device)
        });

        let D = B[0].clone(); // alias to first transpose conv
        let thresholds: Tensor<B, 5> = Tensor::<B, 5>::ones([K, 2, M, 1, 1], device) * t0;
        let t: Param<Tensor<B, 5>> = Param::from_tensor(thresholds);
        CDLNet { A, B, D, t }
    }
}
