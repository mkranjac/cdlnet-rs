# CDLNet

#### This is a Rust (Burn + WGPU) port of [nikopj/CDLNet-OJSP](https://github.com/nikopj/CDLNet-OJSP), an interpretable deep denoising network, originally proposed by Janjušević et al. (2022).

## Features
- Interpretable convolutional dictionary learning
- No hallucinations — faithful denoising
- Fast inference with WGPU backend
- Supports blind denoising
  
<img src="assets/hero.png" alt="CDLNet" width="1000"/>

The architecture and ideas are from the original PyTorch implementation and papers:

```bibtex
@article{janjusevicCDLNet2022,
  author    = {Janjušević, Nikola and Khalilian-Gourtani, Amirhossein and Wang, Yao},
  journal   = {IEEE Open Journal of Signal Processing}, 
  title     = {{CDLNet}: Noise-Adaptive Convolutional Dictionary Learning Network for Blind Denoising and Demosaicing}, 
  year      = {2022},
  volume    = {3},
  pages     = {196-211},
  doi       = {10.1109/OJSP.2022.3172842}
}

@INPROCEEDINGS{janjusevicGDLNet2022,
  author    = {Janjušević, Nikola and Khalilian-Gourtani, Amirhossein and Wang, Yao},
  booktitle = {2022 IEEE 14th Image, Video, and Multidimensional Signal Processing Workshop (IVMSP)}, 
  title     = {Gabor is Enough: Interpretable Deep Denoising with a Gabor Synthesis Dictionary Prior}, 
  year      = {2022},
  pages     = {1-5},
  doi       = {10.1109/IVMSP54334.2022.9816313}
}
```

Model weights are converted from `ckpt` into `safetensors` to load into Burn framework.

All credits goes to the original author [Nikola Janjušević](https://github.com/nikopj)

### Note: 
**Currently only inference works, training is not yet implemented.**

### Usage:

Prerequisite is to have Rust [installed](https://rust-lang.org/tools/install/) on your machine with GPU.

```
cargo build --release
./target/release/cdlnet-rs --help

Rust port of CDLNet

Usage: cdlnet-rs --image <IMAGE> --network <NETWORK>

Options:
  -i, --image <IMAGE>      Path to the image to process
  -n, --network <NETWORK>  DNN to use: "cdlnet" or "jdd-cdlnet"
  -h, --help               Print help
  -V, --version            Print version
```

### Converting grayscale image with CDLNet:
```
./target/release/cdlnet-rs -i assets/MRI.png -n cdlnet
```


### Converting color image with JDD-CDLNet:
```
./target/release/cdlnet-rs -i assets/parrots.jpeg -n jdd-cdlnet
```

### CDLNet and JDD CDLNet:
The core difference between CDLNet and JDD CDLNet lies in the task they are designed for and the architecture modifications required to accommodate that task
- CDLNet is primarily an unrolled convolutional dictionary learning network proposed for blind image denoising
- JDD CDLNet is an adaptation of CDLNet specifically trained for the joint denoising and demosaicing (JDD) task of natural images

Key Differences and Architectural Adaptations
1. Task and Observation Operator:
   - CDLNet addresses the denoising problem, typically modeled with an observation y=x+ν, where x is the clean image and ν is the noise.
   - JDD CDLNet addresses the joint denoising and demosaicing problem, which involves recovering a colored image x from a measured signal y that has been passed through a color filter array (CFA), such as a Bayer mask, in addition to being corrupted by noise.
2. Network Architecture Modification:
   - To adapt CDLNet for JDD, the observation operator associated with the demosaicing problem must be incorporated into the network architecture.
   - For the demosaicing problem, the measured signal y is modeled as y=m ⊙ (x+ν), where m is a mask signal that is 1 for measured color pixels and 0 otherwise.
   - This masking operator (m ⊙ ⋅) is added to each layer of the CDLNet architecture for the JDD task.
3. Specifically, the Iterative Shrinkage Thresholding Algorithm (ISTA) iteration for CDLNet (denoising) is defined as: <br>
   $$\mathbf{z}^{(k+1)} = \text{ST}\left( \mathbf{z}^{(k)} - \mathbf{A}^{(k)\top} \left( \mathbf{B}^{(k)} \mathbf{z}^{(k)} - \mathbf{y} \right), \tau^{(k)} \right)$$
4. The corresponding iteration for JDD CDLNet (which includes the masking operator m⊙⋅) becomes: <br>
   $$\mathbf{z}^{(k+1)} = \text{ST}\left( \mathbf{z}^{(k)} - \mathbf{A}^{(k)\top} \left( \mathbf{m} \odot \mathbf{B}^{(k)} \mathbf{z}^{(k)} - \mathbf{y} \right), \tau^{(k)} \right)$$
   and the adaptive threshold is $$\tau^{(k)} = \tau_0^{(k)} + \tau_1^{(k)} \sigma$$
5. Generalization Capabilities:
   - The JDD CDLNet inherits the excellent noise generalization capabilities of the pure denoising CDLNet model, which is achieved through a noise-adaptive parameterization of the network's thresholds. 
   This allows a single trained JDD CDLNet to process images from a continuous range of noise levels, even those unseen during training.
