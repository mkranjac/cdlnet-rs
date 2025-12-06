use burn::prelude::*;
pub struct WaveletFilters<B: Backend> {
    pub dec_lo: Tensor<B, 1>,
    pub dec_hi: Tensor<B, 1>,
    pub rec_lo: Tensor<B, 1>,
    pub rec_hi: Tensor<B, 1>,
}

impl<B: Backend> WaveletFilters<B> {
    /// Compute Y[n] = (-1)^n * X[N-1-n] for a 1D tensor.
    /// This method uses the backend-optimized `flip` operation for reversal.
    pub fn flip_sign_reverse(x: &Tensor<B, 1>) -> Tensor<B, 1> {
        let n = x.shape().dims[0];
        let x_rev = x.clone().flip([0]);
        let sign_data = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect::<Vec<f64>>();
        let signs = Tensor::from_data(sign_data.as_slice(), &x.device());
        x_rev.mul(signs)
    }

    pub fn bior4_4() -> Self {
        // Values taken from:
        // https://github.com/PyWavelets/pywt/blob/main/pywt/_extensions/c/wavelets_coeffs.template.h
        let dec_lo: [f64; 10] = [
            0.0,
            -0.064538882628697058,
            -0.040689417609164058,
            0.41809227322161724,
            0.7884856164055829,
            0.41809227322161724,
            -0.040689417609164058,
            -0.064538882628697058,
            0.0,
            0.0,
        ];

        let rec_lo: [f64; 10] = [
            0.0,
            0.03782845550726404,
            0.023849465019556843,
            -0.11062440441843718,
            0.37740285561283066,
            0.85269867900889385,
            0.37740285561283066,
            -0.11062440441843718,
            -0.023849465019556843,
            0.03782845550726404,
        ];

        let dec_lo = Tensor::<B, 1>::from(dec_lo);
        let rec_lo = Tensor::<B, 1>::from(rec_lo);
        let dec_hi = WaveletFilters::flip_sign_reverse(&dec_lo);
        let rec_hi = WaveletFilters::flip_sign_reverse(&rec_lo);

        Self {
            dec_lo,
            dec_hi,
            rec_lo,
            rec_hi,
        }
    }
}
