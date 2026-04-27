use std::fs::File;
use std::io::{Read, Write, BufWriter, BufReader};
use crate::matrix::Matrix;
use crate::network::Network;

/// 4-byte ASCII magic + 4-byte u32 version (LE).
/// Layout chosen to fit one 8-byte COBOL record exactly.
const MAGIC: &[u8; 4] = b"CRAI";
const FORMAT_VERSION: u32 = 1;

fn write_header<W: Write>(f: &mut W) {
    f.write_all(MAGIC).unwrap();
    f.write_all(&FORMAT_VERSION.to_le_bytes()).unwrap();
}

fn check_header<R: Read>(f: &mut R, path: &str) {
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)
        .unwrap_or_else(|_| panic!("{path}: file too short, missing magic"));
    if &magic != MAGIC {
        panic!(
            "{path}: bad magic — expected {:?}, got {:?} (wrong file or corrupted?)",
            std::str::from_utf8(MAGIC).unwrap(),
            String::from_utf8_lossy(&magic),
        );
    }
    let mut ver = [0u8; 4];
    f.read_exact(&mut ver)
        .unwrap_or_else(|_| panic!("{path}: file too short, missing version"));
    let version = u32::from_le_bytes(ver);
    if version != FORMAT_VERSION {
        panic!("{path}: unsupported format version {version} (expected {FORMAT_VERSION})");
    }
}

/// Write processed_data.bin
/// Header: 4B "CRAI" + 4B u32 version + f64 n_inputs + f64 n_outputs
/// Each record: [f64 * n_inputs][f64 * n_outputs]
pub fn write_processed_data(path: &str, inputs: &Matrix, targets: &Matrix) {
    let mut f = BufWriter::new(File::create(path).expect("Cannot create processed_data.bin"));
    write_header(&mut f);
    let wf64 = |f: &mut BufWriter<File>, v: f64| f.write_all(&v.to_le_bytes()).unwrap();
    wf64(&mut f, inputs.cols as f64);
    wf64(&mut f, targets.cols as f64);
    for i in 0..inputs.rows {
        for c in 0..inputs.cols  { wf64(&mut f, inputs.get(i, c)); }
        for c in 0..targets.cols { wf64(&mut f, targets.get(i, c)); }
    }
}

pub fn read_processed_data(path: &str) -> (Matrix, Matrix) {
    let mut f = BufReader::new(File::open(path).expect("Cannot open processed_data.bin"));
    check_header(&mut f, path);
    let mut buf8 = [0u8; 8];
    let mut read_one = |f: &mut BufReader<File>| -> Option<f64> {
        match f.read_exact(&mut buf8) {
            Ok(_) => Some(f64::from_le_bytes(buf8)),
            Err(_) => None,
        }
    };
    let n_in  = read_one(&mut f).expect("processed_data.bin: missing n_inputs header") as usize;
    let n_out = read_one(&mut f).expect("processed_data.bin: missing n_outputs header") as usize;

    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    loop {
        let mut row_in = Vec::with_capacity(n_in);
        for _ in 0..n_in {
            match read_one(&mut f) {
                Some(v) => row_in.push(v),
                None => {
                    assert!(row_in.is_empty(), "processed_data.bin: truncated record");
                    let n = inputs.len() / n_in;
                    return (Matrix::from_vec(n, n_in, inputs), Matrix::from_vec(n, n_out, targets));
                }
            }
        }
        for _ in 0..n_out {
            targets.push(read_one(&mut f).expect("processed_data.bin: truncated targets"));
        }
        inputs.extend(row_in);
    }
}

/// Write weights.bin — all fields as f64 (8 bytes LE) so COBOL reads uniformly.
/// Layout:
///   4B "CRAI" + 4B u32 version
///   f64: n_layers
///   per layer: f64:rows  f64:cols  f64[rows*cols]:weights  f64[rows]:biases
pub fn write_weights(path: &str, net: &Network) {
    let mut f = BufWriter::new(File::create(path).expect("Cannot create weights.bin"));
    write_header(&mut f);
    let wf64 = |f: &mut BufWriter<File>, v: f64| f.write_all(&v.to_le_bytes()).unwrap();
    wf64(&mut f, net.layers.len() as f64);
    for layer in &net.layers {
        wf64(&mut f, layer.weights.rows as f64);
        wf64(&mut f, layer.weights.cols as f64);
        for &w in &layer.weights.data { wf64(&mut f, w); }
        for &b in &layer.biases.data  { wf64(&mut f, b); }
    }
}

pub fn write_training_log(path: &str, losses: &[f64]) {
    let mut f = BufWriter::new(File::create(path).expect("Cannot create training_log.txt"));
    for (i, &loss) in losses.iter().enumerate() {
        writeln!(f, "EPOCH {:>08} LOSS {:>12.6}", i + 1, loss).unwrap();
    }
}

/// Read MNIST idx3 image file (big-endian magic 0x00000803).
/// Returns a Matrix of shape [N, 784] with pixels in [0.0, 1.0].
fn read_mnist_images(path: &str, limit: usize) -> Matrix {
    let mut f = BufReader::new(File::open(path).unwrap_or_else(|e| {
        panic!("Cannot open {path}: {e} — did you run scripts/download_mnist.sh?");
    }));
    let mut buf4 = [0u8; 4];
    f.read_exact(&mut buf4).unwrap();
    let magic = u32::from_be_bytes(buf4);
    assert_eq!(magic, 0x0803, "{path}: expected idx3 magic 0x0803, got {magic:#x}");

    f.read_exact(&mut buf4).unwrap();
    let n_total = u32::from_be_bytes(buf4) as usize;
    f.read_exact(&mut buf4).unwrap();
    let rows = u32::from_be_bytes(buf4) as usize;
    f.read_exact(&mut buf4).unwrap();
    let cols = u32::from_be_bytes(buf4) as usize;
    assert_eq!(rows * cols, 784, "{path}: expected 28x28 images");

    let n = if limit == 0 { n_total } else { limit.min(n_total) };
    let pixels_per_image = rows * cols;

    let mut data = Vec::with_capacity(n * pixels_per_image);
    let mut img_buf = vec![0u8; pixels_per_image];
    for _ in 0..n {
        f.read_exact(&mut img_buf).unwrap();
        for &b in &img_buf {
            data.push(b as f64 / 255.0);
        }
    }
    Matrix::from_vec(n, pixels_per_image, data)
}

/// Read MNIST idx1 label file (big-endian magic 0x00000801).
/// Returns a one-hot matrix [N, 10].
fn read_mnist_labels(path: &str, limit: usize) -> Matrix {
    let mut f = BufReader::new(File::open(path).unwrap_or_else(|e| {
        panic!("Cannot open {path}: {e} — did you run scripts/download_mnist.sh?");
    }));
    let mut buf4 = [0u8; 4];
    f.read_exact(&mut buf4).unwrap();
    let magic = u32::from_be_bytes(buf4);
    assert_eq!(magic, 0x0801, "{path}: expected idx1 magic 0x0801, got {magic:#x}");

    f.read_exact(&mut buf4).unwrap();
    let n_total = u32::from_be_bytes(buf4) as usize;
    let n = if limit == 0 { n_total } else { limit.min(n_total) };

    let mut labels = vec![0u8; n];
    f.read_exact(&mut labels).unwrap();

    let mut data = vec![0.0f64; n * 10];
    for (i, &lbl) in labels.iter().enumerate() {
        assert!(lbl < 10, "{path}: label {lbl} out of range at index {i}");
        data[i * 10 + lbl as usize] = 1.0;
    }
    Matrix::from_vec(n, 10, data)
}

/// Load MNIST split (train or test) and return (inputs, one-hot targets).
/// `limit = 0` means load everything; otherwise truncates to first `limit` records.
pub fn load_mnist(images_path: &str, labels_path: &str, limit: usize) -> (Matrix, Matrix) {
    let inputs  = read_mnist_images(images_path, limit);
    let targets = read_mnist_labels(labels_path, limit);
    assert_eq!(inputs.rows, targets.rows, "image/label count mismatch");
    (inputs, targets)
}
