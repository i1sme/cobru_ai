use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Matrix { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols);
        Matrix { rows, cols, data }
    }

    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }

    pub fn dot(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.cols, other.rows, "dot: shape mismatch {}x{} · {}x{}", self.rows, self.cols, other.rows, other.cols);
        let rows = self.rows;
        let cols = other.cols;
        let inner = self.cols;
        let mut result = vec![0.0f64; rows * cols];
        result.par_chunks_mut(cols).enumerate().for_each(|(r, row_out)| {
            for c in 0..cols {
                let mut sum = 0.0;
                for k in 0..inner {
                    sum += self.data[r * inner + k] * other.data[k * cols + c];
                }
                row_out[c] = sum;
            }
        });
        Matrix::from_vec(rows, cols, result)
    }

    /// Compute `self · other^T` without materialising the transpose.
    /// Shapes: self `[m × k]`, other `[n × k]`, result `[m × n]`.
    ///
    /// Each output cell is a dot product over `k` *contiguous* elements of
    /// both matrices' rows — friendly to LLVM auto-vectorisation. This is
    /// the hot path for forward propagation, where weights are stored as
    /// `[n_out × n_in]` and we need `a · W^T`.
    pub fn dot_xt(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.cols,
            "dot_xt: inner mismatch {}x{} · ({}x{})^T",
            self.rows, self.cols, other.rows, other.cols
        );
        let m = self.rows;
        let n = other.rows;
        let k = self.cols;
        let mut result = vec![0.0f64; m * n];

        let self_data  = &self.data;
        let other_data = &other.data;

        result.par_chunks_mut(n).enumerate().for_each(|(i, row_out)| {
            let a_row = &self_data[i * k..(i + 1) * k];
            for j in 0..n {
                let b_row = &other_data[j * k..(j + 1) * k];
                let mut sum = 0.0f64;
                for t in 0..k {
                    sum += a_row[t] * b_row[t];
                }
                row_out[j] = sum;
            }
        });

        Matrix::from_vec(m, n, result)
    }

    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::new(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c));
            }
        }
        out
    }

    pub fn sub(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let data: Vec<f64> = self.data.iter().zip(other.data.iter()).map(|(a, b)| a - b).collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }

    pub fn mul_elem(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let data: Vec<f64> = self.data.iter().zip(other.data.iter()).map(|(a, b)| a * b).collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }

    pub fn scale(&self, s: f64) -> Matrix {
        Matrix::from_vec(self.rows, self.cols, self.data.iter().map(|x| x * s).collect())
    }

    pub fn map<F: Fn(f64) -> f64 + Sync>(&self, f: F) -> Matrix {
        Matrix::from_vec(self.rows, self.cols, self.data.par_iter().map(|&x| f(x)).collect())
    }

    /// Add a bias vector (cols==1) to every row of self
    pub fn add_bias(&self, bias: &Matrix) -> Matrix {
        assert_eq!(bias.cols, 1);
        assert_eq!(bias.rows, self.cols, "add_bias: bias rows {} != self cols {}", bias.rows, self.cols);
        let mut out = self.clone();
        for r in 0..self.rows {
            for c in 0..self.cols {
                *out.data.get_mut(r * self.cols + c).unwrap() += bias.data[c];
            }
        }
        out
    }

    pub fn sum_rows(&self) -> Matrix {
        let mut out = Matrix::new(self.cols, 1);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c] += self.data[r * self.cols + c];
            }
        }
        out
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: &Matrix, b: &Matrix, eps: f64) -> bool {
        a.rows == b.rows
            && a.cols == b.cols
            && a.data.iter().zip(&b.data).all(|(x, y)| (x - y).abs() < eps)
    }

    #[test]
    fn dot_with_identity_is_identity() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0,
                                            4.0, 5.0, 6.0]);
        let i = Matrix::from_vec(3, 3, vec![1.0, 0.0, 0.0,
                                            0.0, 1.0, 0.0,
                                            0.0, 0.0, 1.0]);
        let result = a.dot(&i);
        assert!(approx_eq(&result, &a, 1e-12));
    }

    #[test]
    fn dot_known_values() {
        // [1 2] [5 6]   [19 22]
        // [3 4] [7 8] = [43 50]
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        let expected = Matrix::from_vec(2, 2, vec![19.0, 22.0, 43.0, 50.0]);
        assert!(approx_eq(&a.dot(&b), &expected, 1e-12));
    }

    #[test]
    fn transpose_is_involutive() {
        let a = Matrix::from_vec(3, 2, vec![1.0, 2.0,
                                            3.0, 4.0,
                                            5.0, 6.0]);
        let twice = a.transpose().transpose();
        assert!(approx_eq(&a, &twice, 1e-12));
    }

    #[test]
    fn add_bias_per_column() {
        // self [2x3], bias [3x1] adds bias[c] to every (r,c).
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0,
                                            4.0, 5.0, 6.0]);
        let bias = Matrix::from_vec(3, 1, vec![10.0, 20.0, 30.0]);
        let expected = Matrix::from_vec(2, 3, vec![11.0, 22.0, 33.0,
                                                   14.0, 25.0, 36.0]);
        assert!(approx_eq(&a.add_bias(&bias), &expected, 1e-12));
    }

    #[test]
    fn sum_rows_collapses_to_column() {
        let a = Matrix::from_vec(3, 2, vec![1.0, 2.0,
                                            3.0, 4.0,
                                            5.0, 6.0]);
        let expected = Matrix::from_vec(2, 1, vec![9.0, 12.0]);
        assert!(approx_eq(&a.sum_rows(), &expected, 1e-12));
    }

    #[test]
    fn mul_elem_is_commutative() {
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        assert!(approx_eq(&a.mul_elem(&b), &b.mul_elem(&a), 1e-12));
    }

    #[test]
    fn sub_self_is_zero() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let zero = a.sub(&a);
        assert!(zero.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn dot_xt_known_values() {
        // A · B^T where A=[[1,2],[3,4]], B=[[5,7],[6,8]] (so B^T=[[5,6],[7,8]])
        // expected = [[19,22],[43,50]]
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::from_vec(2, 2, vec![5.0, 7.0, 6.0, 8.0]);
        let expected = Matrix::from_vec(2, 2, vec![19.0, 22.0, 43.0, 50.0]);
        assert!(approx_eq(&a.dot_xt(&b), &expected, 1e-12));
    }

    #[test]
    fn dot_xt_matches_dot_with_transpose() {
        // For arbitrary shapes, dot_xt(b) must equal dot(b.transpose()).
        let a = Matrix::from_vec(3, 4, vec![
             1.0,  2.0,  3.0,  4.0,
            -1.0,  0.5, -0.5,  2.0,
             0.1,  0.2,  0.3,  0.4,
        ]);
        let b = Matrix::from_vec(2, 4, vec![
            1.0, -1.0, 1.0, -1.0,
            0.5,  0.5, 0.5,  0.5,
        ]);
        assert!(approx_eq(&a.dot_xt(&b), &a.dot(&b.transpose()), 1e-12));
    }

    #[test]
    fn dot_xt_non_square_shapes() {
        // self [4×3], other [2×3] → result [4×2]
        let a = Matrix::from_vec(4, 3, vec![
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            1.0, 1.0, 1.0,
        ]);
        let b = Matrix::from_vec(2, 3, vec![
            2.0, 3.0, 4.0,
            5.0, 6.0, 7.0,
        ]);
        // expected rows are b's rows themselves (since first three rows of a
        // are unit vectors); last row sums components of b's rows.
        let expected = Matrix::from_vec(4, 2, vec![
            2.0, 5.0,
            3.0, 6.0,
            4.0, 7.0,
            9.0, 18.0,
        ]);
        assert!(approx_eq(&a.dot_xt(&b), &expected, 1e-12));
    }
}

