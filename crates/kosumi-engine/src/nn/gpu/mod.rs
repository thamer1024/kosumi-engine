//! The wgpu backend (Vulkan, DirectX 12, Metal; in the part of KataGo 1.18.1's OpenCL
//! backend). One net ([`net::GpuNet`]) runs layer for layer as the CPU does, on a [`Device`]
//! that holds the buffers and runs the matrix products and the other kernels. The [`Device`]
//! trait once had a CUDA device too, removed once the port of KataGo's CUDA backend
//! (`nn::cuda`) ran faster (DIFFERENCES.md).

use super::backend::BackendError;

pub(crate) mod net;

pub(crate) mod wgpu_dev;

/// Floats on a device. A clone shares the memory.
#[derive(Clone)]
pub(crate) enum Buffer {
    /// A wgpu storage buffer.
    Wgpu(std::sync::Arc<wgpu::Buffer>),
}

impl Buffer {
    /// Whether this is the only holder of the memory.
    fn is_sole(&self) -> bool {
        match self {
            Buffer::Wgpu(b) => std::sync::Arc::strong_count(b) == 1,
        }
    }
}

/// Scratch buffers by pool, and the pool in use, for [`Device::use_pool`].
#[derive(Default)]
pub(crate) struct Pools {
    /// Each pool's buffers with their lengths.
    pools: std::collections::HashMap<u64, Vec<(usize, Buffer)>>,
    active: Option<u64>,
}

impl Pools {
    /// Sets the pool in use.
    pub(crate) fn use_pool(&mut self, pool: Option<u64>) {
        self.active = pool;
    }

    /// A buffer of `n` items from the pool in use that no one else holds, or a new one from
    /// `make` (kept by the pool in use, if any).
    ///
    /// # Errors
    ///
    /// As `make`.
    pub(crate) fn scratch(
        &mut self,
        n: usize,
        make: impl FnOnce() -> Result<Buffer, BackendError>,
    ) -> Result<Buffer, BackendError> {
        let Some(active) = self.active else {
            return make();
        };
        let pool = self.pools.entry(active).or_default();
        if let Some((_, free)) = pool.iter().find(|(len, b)| *len == n && b.is_sole()) {
            return Ok(free.clone());
        }
        let buffer = make()?;
        pool.push((n, buffer.clone()));
        Ok(buffer)
    }
}

/// The kernels other than the matrix product. Each runs one thread per item; what an item
/// is, and the parameters, are written at each kernel (`*.wgsl`, `kernels.cu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// Image patches for a convolution.
    Im2col,
    /// A merged batch norm, an activation and the mask.
    BnAct,
    /// One bias per batch row and channel, at every position.
    AddNcBias,
    /// A bias per channel and an activation.
    BiasAct,
    /// Pooling over the board.
    Pool,
    /// RMSNorm.
    RmsNorm,
    /// Rotary position embedding.
    Rope,
    /// Masked softmax of attention scores.
    Softmax,
    /// SiLU times the gate.
    Swiglu,
    /// `trunk += out × mask`.
    AddMasked,
}

impl Kernel {
    /// Every kernel.
    pub(crate) const ALL: [Self; 10] = [
        Self::Im2col,
        Self::BnAct,
        Self::AddNcBias,
        Self::BiasAct,
        Self::Pool,
        Self::RmsNorm,
        Self::Rope,
        Self::Softmax,
        Self::Swiglu,
        Self::AddMasked,
    ];

    /// The kernel's name in the sources.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Im2col => "im2col",
            Self::BnAct => "bn_act",
            Self::AddNcBias => "add_nc_bias",
            Self::BiasAct => "bias_act",
            Self::Pool => "pool",
            Self::RmsNorm => "rmsnorm",
            Self::Rope => "rope",
            Self::Softmax => "softmax",
            Self::Swiglu => "swiglu",
            Self::AddMasked => "add_masked",
        }
    }
}

/// A matrix of `rows × cols` inside a buffer: element `(i, j)` of matrix `z` is at
/// `offset + z * batch_stride + i * row_stride + j * col_stride`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Strided {
    pub(crate) offset: u32,
    pub(crate) row_stride: u32,
    pub(crate) col_stride: u32,
    pub(crate) batch_stride: u32,
}

impl Strided {
    /// A row-major matrix with `cols` columns, starting at the buffer's start.
    pub(crate) fn rows(cols: u32) -> Self {
        Self {
            offset: 0,
            row_stride: cols,
            col_stride: 1,
            batch_stride: 0,
        }
    }
}

/// A batch norm and activation, as [`Kernel::BnAct`] takes them: `scale` and `bias` per
/// channel, `act` as `activate` in compute.rs, zero where `mask` is not 1.
#[derive(Clone, Copy)]
pub(crate) struct BnAct<'a> {
    pub(crate) scale: &'a Buffer,
    pub(crate) bias: &'a Buffer,
    pub(crate) mask: &'a Buffer,
    pub(crate) act: u32,
}

/// The shape of one convolution with zero padding, stride 1 and no dilation, on rows of
/// `ic` channels of `batch × y_len × x_len` positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ConvShape {
    pub(crate) batch: u32,
    pub(crate) y_len: u32,
    pub(crate) x_len: u32,
    pub(crate) ic: u32,
    pub(crate) oc: u32,
    pub(crate) ky: u32,
    pub(crate) kx: u32,
}

/// A convolution as image patches (unless the kernel is 1 × 1) and a matrix product, with
/// the weights as a `(y x ic) × oc` matrix: [`Strided::rows`] for the layout the default
/// [`Device::conv_weights`] uploads.
///
/// # Errors
///
/// As [`Device::upload`].
pub(crate) fn im2col_conv<D: Device + ?Sized>(
    dev: &D,
    s: ConvShape,
    input: &Buffer,
    weights: (&Buffer, Strided),
    out: &Buffer,
    accumulate: bool,
) -> Result<(), BackendError> {
    let rows = s.batch * s.y_len * s.x_len;
    let k = s.ky * s.kx * s.ic;
    let patches;
    let a = if s.ky == 1 && s.kx == 1 {
        input
    } else {
        let total = rows * k;
        patches = dev.scratch(total as usize)?;
        dev.kernel(
            Kernel::Im2col,
            &[s.batch, s.y_len, s.x_len, s.ic, s.ky, s.kx, total, 0],
            &[input, &patches],
            total,
        )?;
        &patches
    };
    dev.matmul(
        (rows, s.oc, k, 1),
        (a, Strided::rows(k)),
        weights,
        (out, Strided::rows(s.oc)),
        accumulate,
    )
}

/// A GPU, as the net uses it. Work is queued in order and runs at the latest when a result
/// is read back.
pub(crate) trait Device: Send + Sync {
    /// The backend's name, such as `"wgpu"`.
    fn backend_name(&self) -> &'static str;

    /// The GPU's name and API, for logs.
    fn device_name(&self) -> String;

    /// A buffer holding `values`.
    ///
    /// # Errors
    ///
    /// Out of device memory, or the device was lost.
    fn upload(&self, values: &[f32]) -> Result<Buffer, BackendError>;

    /// A buffer of `n` zeros.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn zeros(&self, n: usize) -> Result<Buffer, BackendError>;

    /// A buffer of `n` floats that the caller overwrites before it reads any; zeros unless
    /// the device can skip clearing it.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn scratch(&self, n: usize) -> Result<Buffer, BackendError> {
        self.zeros(n)
    }

    /// A convolution's weights, given as `(y x ic) × oc`, in the layout [`Self::conv`] takes.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn conv_weights(&self, _shape: ConvShape, yxio: &[f32]) -> Result<Buffer, BackendError> {
        self.upload(yxio)
    }

    /// Queues `out = conv(input)` (or `+=` when `accumulate`), with weights from
    /// [`Self::conv_weights`] for a shape of the same kernel and channels.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn conv(
        &self,
        shape: ConvShape,
        input: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        accumulate: bool,
    ) -> Result<(), BackendError> {
        im2col_conv(
            self,
            shape,
            input,
            (weights, Strided::rows(shape.oc)),
            out,
            accumulate,
        )
    }

    /// Queues `out = conv(bn_act(input))` (or `+=` when `accumulate`): [`Kernel::BnAct`]
    /// with `bn`, then [`Self::conv`]. A device may do both in one pass.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn bn_conv(
        &self,
        shape: ConvShape,
        bn: BnAct<'_>,
        input: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        accumulate: bool,
    ) -> Result<(), BackendError> {
        let total = shape.batch * shape.y_len * shape.x_len * shape.ic;
        let normed = self.scratch(total as usize)?;
        self.kernel(
            Kernel::BnAct,
            &[shape.ic, total, bn.act, 0],
            &[input, bn.scale, bn.bias, bn.mask, &normed],
            total,
        )?;
        self.conv(shape, &normed, weights, out, accumulate)
    }

    /// Queues `c = a × b` (or `c += a × b` when `accumulate`) for `batch` matrices: `a` is
    /// `m × k`, `b` is `k × n` and `c` is `m × n`.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`], or strides the device does not take.
    fn matmul(
        &self,
        dims: (u32, u32, u32, u32),
        a: (&Buffer, Strided),
        b: (&Buffer, Strided),
        c: (&Buffer, Strided),
        accumulate: bool,
    ) -> Result<(), BackendError>;

    /// Queues `kernel` on `items` items with `params` and `buffers`.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn kernel(
        &self,
        kernel: Kernel,
        params: &[u32],
        buffers: &[&Buffer],
        items: u32,
    ) -> Result<(), BackendError>;

    /// Runs what is queued and reads the first `n` floats of `buffer`.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn read(&self, buffer: &Buffer, n: usize) -> Result<Vec<f32>, BackendError>;

    /// Whether another thread may queue work while one waits in [`Self::read_many`] for
    /// what it queued before; otherwise evaluations run one at a time, start to end.
    fn reads_overlap(&self) -> bool {
        false
    }

    /// Reads several buffers at once: `reads` are `(buffer, n)`, as for [`Self::read`]. A
    /// device that waits for each read may wait once for all.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    fn read_many(&self, reads: &[(&Buffer, usize)]) -> Result<Vec<Vec<f32>>, BackendError> {
        reads.iter().map(|&(b, n)| self.read(b, n)).collect()
    }

    /// Queues copying `values` into the start of `buffer`, after the work queued before.
    ///
    /// # Errors
    ///
    /// As [`Self::upload`].
    fn write(&self, buffer: &Buffer, values: &[f32]) -> Result<(), BackendError>;

    /// From now on, serves [`Self::scratch`] from the pool `pool` (none for `None`): a buffer
    /// that all its holders have dropped goes again to a request of the same size, so that
    /// running the same work again takes the same memory. The pool lives as long as the
    /// device. Without pools, a no-op.
    fn use_pool(&self, _pool: Option<u64>) {}

    /// Records the work that `run` queues as the graph `graph`, for [`Self::replay`],
    /// without running it; `false` (and `run` not called) where the device has no graphs.
    /// `run` must take its scratch from a pool that has served the same work before, and
    /// must not upload or read.
    ///
    /// # Errors
    ///
    /// `run` failed, or the device could not record it; nothing is recorded then.
    fn capture(
        &self,
        _graph: u64,
        _run: &mut dyn FnMut() -> Result<(), BackendError>,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Queues the graph recorded as `graph` by [`Self::capture`].
    ///
    /// # Errors
    ///
    /// No such graph, or the device failed.
    fn replay(&self, graph: u64) -> Result<(), BackendError> {
        Err(err(format!("no graph {graph}")))
    }
}

pub(crate) use super::backend::err;

/// Checks any device's matrix product against the CPU.
#[cfg(test)]
pub(crate) mod device_tests {
    use super::{BackendError, Buffer, ConvShape, Device, Kernel, Strided};

    fn values(seed: u32, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from(u16::try_from(s >> 20).unwrap()) / 2048.0 - 1.0
            })
            .collect()
    }

    /// Row-major matrices over several tiles, added to what `c` held.
    pub(crate) fn matmul_matches_the_cpu(dev: &dyn Device) {
        let (m, n, k) = (137usize, 75usize, 45usize);
        let a = values(1, m * k);
        let b = values(2, k * n);
        let c0 = values(3, m * n);
        let (ba, bb, bc) = (
            dev.upload(&a).unwrap(),
            dev.upload(&b).unwrap(),
            dev.upload(&c0).unwrap(),
        );
        let dims = |v: usize| u32::try_from(v).unwrap();
        dev.matmul(
            (dims(m), dims(n), dims(k), 1),
            (&ba, Strided::rows(dims(k))),
            (&bb, Strided::rows(dims(n))),
            (&bc, Strided::rows(dims(n))),
            true,
        )
        .unwrap();
        let got = dev.read(&bc, m * n).unwrap();
        for i in 0..m {
            for j in 0..n {
                let want = c0[i * n + j] + (0..k).map(|t| a[i * k + t] * b[t * n + j]).sum::<f32>();
                let g = got[i * n + j];
                assert!((g - want).abs() < 1e-4, "({i}, {j}): {g} {want}");
            }
        }
    }

    /// Two batches of `a (3 × 4)` times `b^T` where `b` is stored as `5 × 4`, with offsets.
    pub(crate) fn matmul_with_transposed_strides_and_batches(dev: &dyn Device) {
        let (m, n, k) = (3usize, 5usize, 4usize);
        let a = values(4, 2 + 2 * m * k);
        let b = values(5, 1 + 2 * n * k);
        let ba = dev.upload(&a).unwrap();
        let bb = dev.upload(&b).unwrap();
        let bc = dev.zeros(3 + 2 * m * n).unwrap();
        let st = |offset, row_stride, col_stride, batch_stride| Strided {
            offset,
            row_stride,
            col_stride,
            batch_stride,
        };
        dev.matmul(
            (3, 5, 4, 2),
            (&ba, st(2, 4, 1, 12)),
            (&bb, st(1, 1, 4, 20)),
            (&bc, st(3, 5, 1, 15)),
            false,
        )
        .unwrap();
        let got = dev.read(&bc, 3 + 2 * m * n).unwrap();
        for z in 0..2 {
            for i in 0..m {
                for j in 0..n {
                    let want: f32 = (0..k)
                        .map(|t| a[2 + z * 12 + i * 4 + t] * b[1 + z * 20 + j * 4 + t])
                        .sum();
                    let g = got[3 + z * 15 + i * 5 + j];
                    assert!((g - want).abs() < 1e-4, "{z} ({i}, {j}): {g} {want}");
                }
            }
        }
    }

    /// A device that waits for each operation and adds up its time, to see where an evaluation
    /// spends it. For tests that profile; reading back one float is how it waits.
    pub(crate) struct Timed {
        pub(crate) inner: Box<dyn Device>,
        pub(crate) times: std::sync::Mutex<std::collections::BTreeMap<String, (u32, f64)>>,
    }

    impl Timed {
        fn time<T>(&self, label: String, wait: Option<&Buffer>, f: impl FnOnce() -> T) -> T {
            let start = std::time::Instant::now();
            let out = f();
            if let Some(b) = wait {
                self.inner.read(b, 1).unwrap();
            }
            let mut times = self.times.lock().unwrap();
            let e = times.entry(label).or_default();
            e.0 += 1;
            e.1 += start.elapsed().as_secs_f64();
            out
        }
    }

    impl Device for Timed {
        fn backend_name(&self) -> &'static str {
            self.inner.backend_name()
        }
        fn device_name(&self) -> String {
            self.inner.device_name()
        }
        fn upload(&self, values: &[f32]) -> Result<Buffer, BackendError> {
            self.time("upload".to_owned(), None, || self.inner.upload(values))
        }
        fn zeros(&self, n: usize) -> Result<Buffer, BackendError> {
            self.time("zeros".to_owned(), None, || self.inner.zeros(n))
        }
        fn scratch(&self, n: usize) -> Result<Buffer, BackendError> {
            self.time("scratch".to_owned(), None, || self.inner.scratch(n))
        }
        fn conv_weights(&self, s: ConvShape, yxio: &[f32]) -> Result<Buffer, BackendError> {
            self.inner.conv_weights(s, yxio)
        }
        fn conv(
            &self,
            s: ConvShape,
            input: &Buffer,
            weights: &Buffer,
            out: &Buffer,
            accumulate: bool,
        ) -> Result<(), BackendError> {
            let name = format!("conv {}x{} {}->{}", s.ky, s.kx, s.ic, s.oc);
            self.time(name, Some(out), || {
                self.inner.conv(s, input, weights, out, accumulate)
            })
        }
        fn matmul(
            &self,
            dims: (u32, u32, u32, u32),
            a: (&Buffer, Strided),
            b: (&Buffer, Strided),
            c: (&Buffer, Strided),
            accumulate: bool,
        ) -> Result<(), BackendError> {
            let label = format!("matmul {}x{}x{} batch {}", dims.0, dims.1, dims.2, dims.3);
            self.time(label, Some(c.0), || {
                self.inner.matmul(dims, a, b, c, accumulate)
            })
        }
        fn kernel(
            &self,
            kernel: Kernel,
            params: &[u32],
            buffers: &[&Buffer],
            items: u32,
        ) -> Result<(), BackendError> {
            let label = format!("{} {items}", kernel.name());
            self.time(label, buffers.last().copied(), || {
                self.inner.kernel(kernel, params, buffers, items)
            })
        }
        fn read(&self, buffer: &Buffer, n: usize) -> Result<Vec<f32>, BackendError> {
            self.time("read".to_owned(), None, || self.inner.read(buffer, n))
        }
        fn write(&self, buffer: &Buffer, values: &[f32]) -> Result<(), BackendError> {
            self.inner.write(buffer, values)
        }
    }
}
