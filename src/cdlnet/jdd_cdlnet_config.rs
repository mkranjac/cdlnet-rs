use crate::cdlnet::CDLNet;
use burn::Tensor;
use burn::config::Config;
use burn::module::Param;
use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::prelude::Backend;

#[derive(Config, Debug)]
pub struct JDDCDLNetConfig {
    #[config(default = "42")]
    K: usize,
    #[config(default = "64")]
    M: usize,
    #[config(default = "7")]
    P: usize,
    #[config(default = "1")]
    S: usize,
    #[config(default = "3")]
    C: usize,
    #[config(default = "0")]
    t0: i32,
}

impl JDDCDLNetConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> CDLNet<B> {
        let padding = (self.P - 1) / 2;
        let kernel_size = [self.P, self.P];
        let stride = [self.S, self.S];

        let A: Vec<Conv2d<B>> = (0..self.K)
            .map(|_| {
                Conv2dConfig::new([self.C, self.M], kernel_size)
                    .with_stride(stride)
                    .with_bias(false)
                    .with_padding(PaddingConfig2d::Explicit(padding, padding))
                    .init(device)
            })
            .collect();

        let B: Vec<ConvTranspose2d<B>> = (0..self.K)
            .map(|_| {
                ConvTranspose2dConfig::new([self.M, self.C], kernel_size)
                    .with_stride(stride)
                    .with_bias(false)
                    .with_padding([padding, padding])
                    .with_padding_out([self.S - 1, self.S - 1])
                    .init(device)
            })
            .collect();

        let thresholds: Tensor<B, 5> =
            Tensor::<B, 5>::ones([self.K, 2, self.M, 1, 1], device) * self.t0;
        let t: Param<Tensor<B, 5>> = Param::from_tensor(thresholds);

        CDLNet {
            A,
            B,
            t,
            stride: self.S,
        }
    }
}
