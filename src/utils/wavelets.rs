#![allow(unused)]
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
        #[allow(clippy::excessive_precision)]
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

        #[allow(clippy::excessive_precision)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::ndarray::NdArrayDevice;

    type B = burn::backend::NdArray;

    #[test]
    fn test_flip_sign_reverse() {
        let device: NdArrayDevice = Default::default();

        let x_data = TensorData::from([1.0, 2.0, 3.0, 4.0, 5.0]);
        let x = Tensor::<B, 1>::from_data(x_data, &device);

        // Expected Calculation (Y[n] = (-1)^n * X[N-1-n]):
        // N=5
        // n=0: (-1)^0 * X[4] = 1.0 * 5.0 = 5.0
        // n=1: (-1)^1 * X[3] = -1.0 * 4.0 = -4.0
        // n=2: (-1)^2 * X[2] = 1.0 * 3.0 = 3.0
        // n=3: (-1)^3 * X[1] = -1.0 * 2.0 = -2.0
        // n=4: (-1)^4 * X[0] = 1.0 * 1.0 = 1.0
        // Expected Y = [5.0, -4.0, 3.0, -2.0, 1.0]
        let expected_data = TensorData::from([5.0, -4.0, 3.0, -2.0, 1.0]);
        let expected_y = Tensor::from_data(expected_data, &device);

        let actual_y = WaveletFilters::<B>::flip_sign_reverse(&x);
        assert!(expected_y.all_close(actual_y, None, None))
    }

    // The coefficients for dec_hi and rec_hi are derived using flip_sign_reverse.
    // We check that dec_hi is correctly derived from dec_lo.
    #[test]
    fn test_bior4_4_dec_hi_derivation() {
        let filters = WaveletFilters::<B>::bior4_4();
        // Re-calculate the expected dec_hi based on the known dec_lo
        let expected_dec_hi = WaveletFilters::<B>::flip_sign_reverse(&filters.dec_lo);
        // Assert the derived dec_hi matches the expected derivation
        assert!(expected_dec_hi.all_close(filters.dec_hi, None, None))
    }

    #[test]
    fn test_bior4_4_rec_hi_derivation() {
        let filters = WaveletFilters::<B>::bior4_4();
        // Re-calculate the expected dec_hi based on the known dec_lo
        let expected_rec_hi = WaveletFilters::<B>::flip_sign_reverse(&filters.rec_lo);
        // Assert the derived dec_hi matches the expected derivation
        assert!(expected_rec_hi.all_close(filters.rec_hi, None, None))
    }
}
