//! The graph's operations computed on the CPU at once, as MPSGraph defines them, so the
//! building code can be checked against the CPU net where there is no Apple GPU. The
//! inputs are given before the graph is built.

use std::rc::Rc;

use super::{Binary, Input, Ops, Reduce, Unary};

/// A tensor: its shape and its values in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Nd {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Nd {
    fn new(shape: Vec<usize>, data: Vec<f32>) -> Rc<Self> {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{shape:?}");
        Rc::new(Self { shape, data })
    }
}

/// Row-major strides of `shape`.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut st = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        st[i] = st[i + 1] * shape[i + 1];
    }
    st
}

/// `shape` as `[before axis, axis, after axis]`.
fn split(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    (
        shape[..axis].iter().product(),
        shape[axis],
        shape[axis + 1..].iter().product(),
    )
}

/// The CPU's graph: the four inputs, given up front.
pub(super) struct Cpu {
    pub spatial: Rc<Nd>,
    pub global: Rc<Nd>,
    pub meta: Option<Rc<Nd>>,
    pub mask: Rc<Nd>,
}

impl Cpu {
    /// Applies `f` to the values of `xs` broadcast to one shape, as NumPy broadcasts.
    fn broadcast(xs: &[&Nd], f: impl Fn(&[f32]) -> f32) -> Rc<Nd> {
        let rank = xs.iter().map(|x| x.shape.len()).max().unwrap_or(0);
        let shapes: Vec<Vec<usize>> = xs
            .iter()
            .map(|x| {
                let mut v = vec![1; rank - x.shape.len()];
                v.extend_from_slice(&x.shape);
                v
            })
            .collect();
        let shape: Vec<usize> = (0..rank)
            .map(|d| {
                let n = shapes.iter().map(|s| s[d]).max().unwrap_or(1);
                assert!(shapes.iter().all(|s| s[d] == n || s[d] == 1), "{shapes:?}");
                n
            })
            .collect();
        let sts: Vec<Vec<usize>> = shapes.iter().map(|s| strides(s)).collect();
        let total: usize = shape.iter().product();
        let mut data = Vec::with_capacity(total);
        let mut idx = vec![0; rank];
        let mut vals = vec![0.0; xs.len()];
        for _ in 0..total {
            for (k, x) in xs.iter().enumerate() {
                let i: usize = (0..rank)
                    .filter(|&d| shapes[k][d] > 1)
                    .map(|d| idx[d] * sts[k][d])
                    .sum();
                vals[k] = x.data[i];
            }
            data.push(f(&vals));
            for d in (0..rank).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Nd::new(shape, data)
    }
}

impl Ops for Cpu {
    type T = Rc<Nd>;

    fn input(&mut self, which: Input, shape: &[isize]) -> Rc<Nd> {
        let t = match which {
            Input::Spatial => self.spatial.clone(),
            Input::Global => self.global.clone(),
            Input::Meta => self.meta.clone().expect("meta input"),
            Input::Mask => self.mask.clone(),
        };
        for (&want, &got) in shape.iter().zip(&t.shape).skip(1) {
            assert_eq!(usize::try_from(want).ok(), Some(got), "{which:?}");
        }
        t
    }

    fn constant(&mut self, data: &[f32], shape: &[usize]) -> Rc<Nd> {
        Nd::new(shape.to_vec(), data.to_vec())
    }

    fn scalar(&mut self, value: f64) -> Rc<Nd> {
        #[expect(clippy::cast_possible_truncation, reason = "an f32 graph")]
        Nd::new(vec![], vec![value as f32])
    }

    fn conv2d(&mut self, x: &Rc<Nd>, w: &Rc<Nd>) -> Rc<Nd> {
        let [b, ic, h, wd] = x.shape[..] else {
            panic!("conv input {:?}", x.shape)
        };
        let [oc, wic, ky, kx] = w.shape[..] else {
            panic!("conv weights {:?}", w.shape)
        };
        assert_eq!(ic, wic);
        // TF_SAME: the padding before is the smaller half.
        let (py, px) = ((ky - 1) / 2, (kx - 1) / 2);
        let mut out = vec![0.0f32; b * oc * h * wd];
        for bi in 0..b {
            for o in 0..oc {
                let dst = &mut out[(bi * oc + o) * h * wd..][..h * wd];
                for i in 0..ic {
                    let src = &x.data[(bi * ic + i) * h * wd..][..h * wd];
                    for dy in 0..ky {
                        for dx in 0..kx {
                            let wv = w.data[((o * ic + i) * ky + dy) * kx + dx];
                            for y in 0..h {
                                let Some(sy) = (y + dy).checked_sub(py).filter(|&v| v < h) else {
                                    continue;
                                };
                                for xx in 0..wd {
                                    if let Some(sx) = (xx + dx).checked_sub(px).filter(|&v| v < wd)
                                    {
                                        dst[y * wd + xx] += wv * src[sy * wd + sx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Nd::new(vec![b, oc, h, wd], out)
    }

    fn unary(&mut self, op: Unary, x: &Rc<Nd>) -> Rc<Nd> {
        let f = |v: f32| match op {
            Unary::Relu => v.max(0.0),
            Unary::Sigmoid => 1.0 / (1.0 + (-v).exp()),
            Unary::Square => v * v,
            Unary::Sqrt => v.sqrt(),
            Unary::Exp => v.exp(),
            Unary::Log => v.ln(),
            Unary::Tanh => v.tanh(),
        };
        Nd::new(x.shape.clone(), x.data.iter().map(|&v| f(v)).collect())
    }

    fn binary(&mut self, op: Binary, a: &Rc<Nd>, b: &Rc<Nd>) -> Rc<Nd> {
        Self::broadcast(&[a, b], |v| match op {
            Binary::Add => v[0] + v[1],
            Binary::Sub => v[0] - v[1],
            Binary::Mul => v[0] * v[1],
            Binary::Div => v[0] / v[1],
            Binary::Min => v[0].min(v[1]),
        })
    }

    fn less(&mut self, a: &Rc<Nd>, b: &Rc<Nd>) -> Rc<Nd> {
        Self::broadcast(&[a, b], |v| if v[0] < v[1] { 1.0 } else { 0.0 })
    }

    fn select(&mut self, p: &Rc<Nd>, t: &Rc<Nd>, f: &Rc<Nd>) -> Rc<Nd> {
        Self::broadcast(&[p, t, f], |v| if v[0] != 0.0 { v[1] } else { v[2] })
    }

    fn matmul(&mut self, a: &Rc<Nd>, b: &Rc<Nd>) -> Rc<Nd> {
        let (ra, rb) = (a.shape.len(), b.shape.len());
        let (m, k) = (a.shape[ra - 2], a.shape[ra - 1]);
        let (k2, nn) = (b.shape[rb - 2], b.shape[rb - 1]);
        assert_eq!(k, k2, "{:?} {:?}", a.shape, b.shape);
        let batch_a: usize = a.shape[..ra - 2].iter().product();
        let batch_b: usize = b.shape[..rb - 2].iter().product();
        assert!(
            batch_a == batch_b || batch_a == 1 || batch_b == 1,
            "{:?} {:?}",
            a.shape,
            b.shape
        );
        let batch = batch_a.max(batch_b);
        let mut shape = if batch_a >= batch_b {
            a.shape[..ra - 2].to_vec()
        } else {
            b.shape[..rb - 2].to_vec()
        };
        shape.extend([m, nn]);
        let mut out = vec![0.0f32; batch * m * nn];
        for bi in 0..batch {
            let ao = if batch_a == 1 { 0 } else { bi * m * k };
            let bo = if batch_b == 1 { 0 } else { bi * k * nn };
            let dst = &mut out[bi * m * nn..][..m * nn];
            for i in 0..m {
                for kk in 0..k {
                    let av = a.data[ao + i * k + kk];
                    let brow = &b.data[bo + kk * nn..][..nn];
                    for (d, &bv) in dst[i * nn..][..nn].iter_mut().zip(brow) {
                        *d += av * bv;
                    }
                }
            }
        }
        Nd::new(shape, out)
    }

    fn reshape(&mut self, x: &Rc<Nd>, shape: &[isize]) -> Rc<Nd> {
        let known: usize = shape
            .iter()
            .filter_map(|&d| usize::try_from(d).ok())
            .product();
        let shape = shape
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(x.data.len() / known))
            .collect();
        Nd::new(shape, x.data.clone())
    }

    fn transpose(&mut self, x: &Rc<Nd>, perm: &[usize]) -> Rc<Nd> {
        let shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
        let st = strides(&x.shape);
        let total = x.data.len();
        let mut data = Vec::with_capacity(total);
        let mut idx = vec![0; shape.len()];
        for _ in 0..total {
            let src: usize = idx.iter().zip(perm).map(|(&i, &p)| i * st[p]).sum();
            data.push(x.data[src]);
            for d in (0..shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Nd::new(shape, data)
    }

    fn reduce(&mut self, op: Reduce, x: &Rc<Nd>, axes: &[usize]) -> Rc<Nd> {
        let mut shape = x.shape.clone();
        for &a in axes {
            shape[a] = 1;
        }
        let ost = strides(&shape);
        let init = match op {
            Reduce::Sum => 0.0,
            Reduce::Max => f32::NEG_INFINITY,
        };
        let mut out = vec![init; shape.iter().product()];
        let rank = x.shape.len();
        let mut idx = vec![0; rank];
        for &v in &x.data {
            let o: usize = (0..rank)
                .filter(|d| shape[*d] > 1)
                .map(|d| idx[d] * ost[d])
                .sum();
            match op {
                Reduce::Sum => out[o] += v,
                Reduce::Max => out[o] = out[o].max(v),
            }
            for d in (0..rank).rev() {
                idx[d] += 1;
                if idx[d] < x.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Nd::new(shape, out)
    }

    fn concat(&mut self, xs: &[Rc<Nd>], axis: usize) -> Rc<Nd> {
        let (outer, _, inner) = split(&xs[0].shape, axis);
        let mut shape = xs[0].shape.clone();
        shape[axis] = xs.iter().map(|x| x.shape[axis]).sum();
        let mut data = Vec::with_capacity(shape.iter().product());
        for o in 0..outer {
            for x in xs {
                let len = x.shape[axis] * inner;
                data.extend_from_slice(&x.data[o * len..][..len]);
            }
        }
        Nd::new(shape, data)
    }

    fn slice(&mut self, x: &Rc<Nd>, axis: usize, start: usize, len: usize) -> Rc<Nd> {
        let (outer, n, inner) = split(&x.shape, axis);
        let mut shape = x.shape.clone();
        shape[axis] = len;
        let mut data = Vec::with_capacity(outer * len * inner);
        for o in 0..outer {
            data.extend_from_slice(&x.data[(o * n + start) * inner..][..len * inner]);
        }
        Nd::new(shape, data)
    }

    fn softmax(&mut self, x: &Rc<Nd>, axis: usize) -> Rc<Nd> {
        let (outer, n, inner) = split(&x.shape, axis);
        let mut data = x.data.clone();
        for o in 0..outer {
            for i in 0..inner {
                let at = |j: usize| (o * n + j) * inner + i;
                let max = (0..n)
                    .map(|j| data[at(j)])
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for j in 0..n {
                    let e = (data[at(j)] - max).exp();
                    data[at(j)] = e;
                    sum += e;
                }
                for j in 0..n {
                    data[at(j)] /= sum;
                }
            }
        }
        Nd::new(x.shape.clone(), data)
    }
}
