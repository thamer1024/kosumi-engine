//! The kernels of `shaders/` written again on the CPU, to run a plan's commands where there
//! is no Apple GPU: the tests check the plan, the layouts and the arguments against the CPU
//! net with them. Each kernel reads its arguments as the shader does and runs over the grid it
//! is dispatched with, so a wrong argument or grid gives wrong values. fp16 buffers round
//! what is stored in them, as on the GPU; sums are in f32, as the shaders accumulate.

use std::collections::HashMap;

use half::f16;

use super::Exec;
use super::encode::{Arg, Buf, Cmd, Dispatch, Grid};
use super::params::{
    AttnParams, BnActParams, ConvParams, EpiParams, MatVecParams, PadLayout, Params, PoolParams,
    RmsNormParams, RopeParams, SwiGluParams, UnpackParams, WinoParams, epi,
};
use super::plan::{HostBuf, Program, activate};
use crate::nn::backend::BackendError;

/// A buffer: its values, and whether stores round to fp16.
struct Mem {
    v: Vec<f32>,
    half: bool,
}

/// The emulated device's memory for one program.
pub(crate) struct Emu {
    mem: HashMap<Buf, Mem>,
}

fn u(v: i32) -> usize {
    usize::try_from(v).expect("kernel arguments are not negative")
}

fn r16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

impl Emu {
    /// The weights of `prog` and its buffers for batches of up to `max_b`, zeroed.
    pub(crate) fn new(prog: &Program, max_b: usize) -> Self {
        let mut mem = HashMap::new();
        for (i, w) in prog.weights.iter().enumerate() {
            let (v, half) = match w {
                HostBuf::Half(v) => (v.iter().map(|x| x.to_f32()).collect(), true),
                HostBuf::Float(v) => (v.clone(), false),
            };
            mem.insert(Buf::Weight(i), Mem { v, half });
        }
        for (b, n, half) in prog.scratch_buffers(max_b) {
            mem.insert(
                b,
                Mem {
                    v: vec![0.0; n],
                    half,
                },
            );
        }
        Self { mem }
    }

    fn run_one(&mut self, d: &Dispatch) {
        let mut bufs = HashMap::new();
        let mut params = HashMap::new();
        for (n, a) in &d.args {
            match a {
                Arg::Buf(b) => {
                    bufs.insert(*n, *b);
                }
                Arg::Bytes(p) => {
                    params.insert(*n, *p);
                }
            }
        }
        let k = Kernel {
            emu: self,
            bufs,
            params,
        };
        let name = d.kernel;
        match name {
            "mf_pack_input" => k.pack(d.grid),
            "mf_bn_act_mask" => k.bn_act(d.grid),
            "mf_gpool" => k.gpool(d.grid),
            "mf_matvec" => k.matvec(d.grid),
            "mf_unpack_spatial" => k.unpack(d.grid),
            "mf_rmsnorm" => k.rmsnorm(d.grid, false),
            "mf_rms_rowscale" => k.rmsnorm(d.grid, true),
            "mf_rope" => k.rope(d.grid),
            "mf_attention" => k.attention_ref(d.grid),
            "mf_attention_tensorops" => k.attention_fused(d.grid, d.tile),
            "mf_swiglu" => k.swiglu(d.grid),
            "mf_wino_input" => k.wino_input(d.grid),
            "mf_wino_output" => k.wino_output(d.grid),
            "mf_wino_gemm_simdgroup" | "mf_wino_gemm_tensorops" => k.wino_gemm(d.grid, d.tile),
            "mf_linear_swiglu_tensorops" => k.linear_swiglu(d.grid),
            _ if name.starts_with("mf_conv_") => {
                // The 64 × 64 TensorOps tile is staged in fp16 for the fused epilogues.
                k.conv(d.grid, d.tile, name == "mf_conv_tensorops_64x64");
            }
            _ => panic!("no emulation of {name}"),
        }
    }
}

impl Exec for Emu {
    fn write(&mut self, buf: Buf, data: &[f32]) {
        let m = self.mem.get_mut(&buf).expect("buffer exists");
        m.v[..data.len()].copy_from_slice(data);
    }

    fn read(&mut self, buf: Buf, n: usize) -> Vec<f32> {
        self.mem[&buf].v[..n].to_vec()
    }

    fn run(&mut self, cmds: &[Cmd]) -> Result<(), BackendError> {
        for c in cmds {
            if let Cmd::Dispatch(d) = c {
                self.run_one(d);
            }
        }
        Ok(())
    }
}

/// One dispatch's view of the memory.
struct Kernel<'a> {
    emu: &'a mut Emu,
    bufs: HashMap<u32, Buf>,
    params: HashMap<u32, Params>,
}

/// The threads of a `Threads` grid.
fn threads(g: Grid) -> [usize; 3] {
    match g {
        Grid::Threads { size, .. } => size,
        _ => panic!("expected dispatchThreads"),
    }
}

/// The threadgroups of a `Simd` or `Groups` grid.
fn groups(g: Grid) -> [usize; 3] {
    match g {
        Grid::Simd { count, .. } | Grid::Groups { count, .. } => count,
        Grid::Threads { .. } => panic!("expected dispatchThreadgroups"),
    }
}

impl Kernel<'_> {
    fn buf(&self, n: u32) -> &[f32] {
        &self.emu.mem[&self.bufs[&n]].v
    }

    /// A copy of buffer `n`, for kernels that read and write the same memory.
    fn copy(&self, n: u32) -> Vec<f32> {
        self.buf(n).to_vec()
    }

    fn store(&mut self, n: u32, i: usize, v: f32) {
        let m = self.emu.mem.get_mut(&self.bufs[&n]).expect("bound buffer");
        m.v[i] = if m.half { r16(v) } else { v };
    }

    fn get(&self, n: u32) -> Params {
        self.params[&n]
    }

    fn pack(mut self, g: Grid) {
        let (Params::Pad(l), Params::Int2([c_in, ld])) = (self.get(3), self.get(4)) else {
            panic!("pack arguments")
        };
        let input = self.copy(0);
        let [nx, ny, _] = threads(g);
        let l: PadLayout = l;
        let (ch, ld) = (u(c_in), u(ld));
        for r in 0..ny {
            for c in 0..nx {
                if c >= ld || r >= u(l.rows) {
                    continue;
                }
                let br = u(l.ph * l.pw);
                let (b, rem) = (r / br, r % br);
                let y = (rem / u(l.pw)) as i32 - l.p;
                let x = (rem % u(l.pw)) as i32 - l.p;
                let inside = y >= 0 && y < l.h && x >= 0 && x < l.w;
                let at = |c: usize| input[((b * ch + c) * u(l.h) + u(y)) * u(l.w) + u(x)];
                let v = if inside && c < ch { at(c) } else { 0.0 };
                self.store(1, (u(l.guard) + r) * ld + c, v);
                if c == 0 {
                    self.store(2, r, if inside { at(0) } else { 0.0 });
                }
            }
        }
    }

    fn conv(mut self, g: Grid, (bm, bn): (usize, usize), half_stage: bool) {
        let (Params::Conv(p), Params::Epi(e)) = (self.get(3), self.get(6)) else {
            panic!("conv arguments")
        };
        let [gx, gy, _] = groups(g);
        let x = self.copy(0);
        let w = self.copy(1);
        let (rows, cin, cout, guard) = (u(p.rows), u(p.cin), u(p.cout), u(p.guard));
        let rad = (p.ksize / 2) as isize;
        let taps = u(p.ksize * p.ksize);
        let mut tile = vec![0.0f32; bm * bn];
        for ty in 0..gy {
            for tx in 0..gx {
                let (row0, col0) = (ty * bm, tx * bn);
                tile.fill(0.0);
                for r in 0..bm {
                    let row = row0 + r;
                    if row >= rows {
                        continue;
                    }
                    let acc = &mut tile[r * bn..(r + 1) * bn];
                    for t in 0..taps {
                        let off = ((t / u(p.ksize)) as isize - rad) * p.pw as isize
                            + (t % u(p.ksize)) as isize
                            - rad;
                        let xr = ((guard + row) as isize + off) as usize * cin;
                        for ci in 0..cin {
                            let xv = x[xr + ci];
                            if xv == 0.0 {
                                continue;
                            }
                            let wr = (t * cin + ci) * cout;
                            for (c, a) in acc.iter_mut().enumerate() {
                                if col0 + c < cout {
                                    *a += xv * w[wr + col0 + c];
                                }
                            }
                        }
                    }
                }
                if p.flags & epi::STAGED != 0 {
                    if half_stage {
                        tile.iter_mut().for_each(|v| *v = r16(*v));
                    }
                    self.epilogue_staged(&tile, (bm, bn), (row0, col0), &p, &e);
                } else {
                    self.epilogue(&tile, (bm, bn), (row0, col0), &p, &e);
                }
            }
        }
    }

    /// The epilogue of `mf_conv_*` without the staged steps.
    fn epilogue(
        &mut self,
        tile: &[f32],
        (bm, bn): (usize, usize),
        (row0, col0): (usize, usize),
        p: &ConvParams,
        e: &EpiParams,
    ) {
        let mask = self.copy(5);
        let bias = self.copy(4);
        let (scale, shift) = (self.copy(8), self.copy(9));
        for r in 0..bm {
            for c in 0..bn {
                let (row, col) = (row0 + r, col0 + c);
                if row >= u(p.rows) || col >= u(p.cout) {
                    continue;
                }
                let mut v = tile[r * bn + c];
                if p.flags & epi::BOARD_BIAS != 0 {
                    v += bias[row / u(p.board_rows) * u(p.cout) + col];
                }
                let yi = (u(p.guard) + row) * u(p.cout) + col;
                if p.flags & epi::RESIDUAL != 0 {
                    v += self.buf(2)[yi];
                }
                if p.flags & epi::BNACT != 0 {
                    v = activate(v * scale[col] + shift[col], e.bn_act);
                }
                self.store(2, yi, if mask[row] != 0.0 { v } else { 0.0 });
            }
        }
    }

    /// `mf_epilogue_staged`.
    fn epilogue_staged(
        &mut self,
        t: &[f32],
        (bm, bn): (usize, usize),
        (row0, col0): (usize, usize),
        p: &ConvParams,
        e: &EpiParams,
    ) {
        let mask = self.copy(5);
        let row_scale = self.copy(7);
        let (cos, sin) = (self.copy(8), self.copy(9));
        let hw = u(e.h * e.w);
        for r in 0..bm {
            for cp in 0..bn / 2 {
                let (row, col) = (row0 + r, col0 + 2 * cp);
                if row >= u(p.rows) || col >= u(p.cout) {
                    continue;
                }
                let mut orow = row;
                if p.flags & epi::TO_COMPACT != 0 {
                    let (b, rem) = (row / u(p.board_rows), row % u(p.board_rows));
                    let y = (rem / u(e.pw)) as i32 - e.p;
                    let x = (rem % u(e.pw)) as i32 - e.p;
                    if y < 0 || y >= e.h || x < 0 || x >= e.w {
                        continue;
                    }
                    orow = b * hw + u(y * e.w + x);
                } else if p.flags & epi::TO_PADDED != 0 {
                    let (b, pos) = (row / hw, row % hw);
                    orow = b * u(e.pad_board_rows)
                        + (pos / u(e.w) + u(e.p)) * u(e.pw)
                        + (pos % u(e.w) + u(e.p));
                }
                let on = mask[row] != 0.0;
                let rs = if p.flags & epi::ROWSCALE != 0 {
                    row_scale[row]
                } else {
                    1.0
                };
                let mut a = t[r * bn + 2 * cp] * rs;
                let mut b = if col + 1 < u(p.cout) {
                    t[r * bn + 2 * cp + 1] * rs
                } else {
                    0.0
                };
                let yrow = (u(p.guard) + orow) * u(e.out_ld);
                if p.flags & epi::SWIGLU != 0 {
                    let v = if on { a / (1.0 + (-a).exp()) * b } else { 0.0 };
                    self.store(2, yrow + col / 2, v);
                    continue;
                }
                if p.flags & epi::ROPE != 0 && on && col < u(e.rope_cols) {
                    let rem = row % u(p.board_rows);
                    let y = (rem / u(e.pw)) as i32 - e.p;
                    let x = (rem % u(e.pw)) as i32 - e.p;
                    if y >= 0 && y < e.h && x >= 0 && x < e.w {
                        let is_k = col >= u(e.k_offset);
                        let h = (if is_k { col - u(e.k_offset) } else { col }) / u(e.head_dim);
                        let pr = (col % u(e.head_dim)) / 2;
                        let th = if e.table_heads == 1 {
                            0
                        } else if is_k {
                            h
                        } else {
                            h * u(e.num_k_heads) / u(e.num_q_heads)
                        };
                        let ti = (th * u(e.num_pairs) + pr) * hw + u(y * e.w + x);
                        let (cs, sn) = (cos[ti], sin[ti]);
                        (a, b) = (a * cs - b * sn, a * sn + b * cs);
                    }
                }
                if p.flags & epi::RESIDUAL != 0 {
                    a += self.buf(2)[yrow + col];
                    if col + 1 < u(p.cout) {
                        b += self.buf(2)[yrow + col + 1];
                    }
                }
                self.store(2, yrow + col, if on { a } else { 0.0 });
                if col + 1 < u(p.cout) {
                    self.store(2, yrow + col + 1, if on { b } else { 0.0 });
                }
            }
        }
    }

    fn linear_swiglu(mut self, g: Grid) {
        let Params::Conv(p) = self.get(3) else {
            panic!("swiglu2 arguments")
        };
        let [gx, gy, _] = groups(g);
        let (x, w, mask, rsb) = (self.copy(0), self.copy(1), self.copy(5), self.copy(7));
        let (cin, cout, guard) = (u(p.cin), u(p.cout), u(p.guard));
        let f = cout / 2;
        for ty in 0..gy {
            for tx in 0..gx {
                for r in 0..64 {
                    let row = ty * 64 + r;
                    if row >= u(p.rows) {
                        continue;
                    }
                    for c in 0..64 {
                        let col = tx * 64 + c;
                        if col >= f {
                            continue;
                        }
                        let mut v = 0.0;
                        if mask[row] != 0.0 {
                            let (mut a, mut gt) = (0.0f32, 0.0f32);
                            for ci in 0..cin {
                                let xv = x[(guard + row) * cin + ci];
                                a += xv * w[ci * cout + col];
                                gt += xv * w[ci * cout + f + col];
                            }
                            let rs = if p.flags & epi::ROWSCALE != 0 {
                                rsb[row]
                            } else {
                                1.0
                            };
                            let (a, gt) = (a * rs, gt * rs);
                            v = a / (1.0 + (-a).exp()) * gt;
                        }
                        self.store(2, (guard + row) * f + col, v);
                    }
                }
            }
        }
    }

    fn bn_act(mut self, g: Grid) {
        let Params::BnAct(p) = self.get(5) else {
            panic!("bn arguments")
        };
        let p: BnActParams = p;
        let [nx, ny, _] = threads(g);
        let (x, scale, bias, mask, board) = (
            self.copy(0),
            self.copy(2),
            self.copy(3),
            self.copy(4),
            self.copy(6),
        );
        for r in 0..ny.min(u(p.rows)) {
            for c in 0..nx.min(u(p.ch)) {
                let i = (u(p.guard) + r) * u(p.ch) + c;
                let mut v = 0.0;
                if mask[r] != 0.0 {
                    let mut xv = x[i];
                    if p.has_board_bias != 0 {
                        xv += board[r / u(p.board_rows) * u(p.ch) + c];
                    }
                    v = activate(xv * scale[c] + bias[c], p.act);
                }
                self.store(1, i, v);
            }
        }
    }

    fn gpool(mut self, g: Grid) {
        let Params::Pool(p) = self.get(3) else {
            panic!("pool arguments")
        };
        let p: PoolParams = p;
        let [nx, ny, _] = threads(g);
        let (x, mask) = (self.copy(0), self.copy(1));
        for b in 0..ny.min(u(p.b)) {
            for c in 0..nx.min(u(p.ch)) {
                let (mut s, mut m, mut msum) = (0.0f32, -1.0f32, 0.0f32);
                let base = u(p.guard) + b * u(p.board_rows);
                for r in 0..u(p.board_rows) {
                    let xv = x[(base + r) * u(p.ch) + c];
                    let mk = mask[b * u(p.board_rows) + r];
                    s += xv;
                    msum += mk;
                    m = m.max(xv + (mk - 1.0));
                }
                let mean = s / msum;
                let sq = msum.sqrt() - 14.0;
                let o = b * 3 * u(p.ch);
                self.store(2, o + c, mean);
                self.store(2, o + u(p.ch) + c, mean * sq * 0.1);
                let third = if p.mode == 0 {
                    m
                } else {
                    mean * (sq * sq * 0.01 - 0.1)
                };
                self.store(2, o + 2 * u(p.ch) + c, third);
            }
        }
    }

    fn matvec(mut self, g: Grid) {
        let Params::MatVec(p) = self.get(3) else {
            panic!("matvec arguments")
        };
        let p: MatVecParams = p;
        let [nx, ny, _] = threads(g);
        let (x, w, bias) = (self.copy(0), self.copy(1), self.copy(4));
        for b in 0..ny.min(u(p.b)) {
            for o in 0..nx.min(u(p.out_c)) {
                let mut acc = 0.0f32;
                for i in 0..u(p.in_c) {
                    acc += x[b * u(p.in_c) + i] * w[i * u(p.out_c) + o];
                }
                if p.has_bias != 0 {
                    acc += bias[o];
                }
                self.store(2, b * u(p.out_c) + o, activate(acc, p.act));
            }
        }
    }

    fn unpack(mut self, g: Grid) {
        let Params::Unpack(p) = self.get(2) else {
            panic!("unpack arguments")
        };
        let p: UnpackParams = p;
        let [nx, ny, nz] = threads(g);
        let x = self.copy(0);
        let hw = u(p.h * p.w);
        for b in 0..nz.min(u(p.b)) {
            for c in 0..ny.min(u(p.ch)) {
                for pos in 0..nx.min(hw) {
                    let (y, xx) = (pos / u(p.w), pos % u(p.w));
                    let r = b * u(p.board_rows) + (y + u(p.p)) * u(p.pw) + xx + u(p.p);
                    let v = x[(u(p.guard) + r) * u(p.ch) + c];
                    self.store(1, (b * u(p.ch) + c) * hw + pos, v);
                }
            }
        }
    }

    fn rmsnorm(mut self, g: Grid, row_scale_only: bool) {
        let n = if row_scale_only { 3 } else { 4 };
        let Params::RmsNorm(p) = self.get(n) else {
            panic!("rmsnorm arguments")
        };
        let p: RmsNormParams = p;
        let rows = groups(g)[0] * 4;
        let x = self.copy(0);
        let mask = self.copy(if row_scale_only { 2 } else { 3 });
        let w = if row_scale_only {
            Vec::new()
        } else {
            self.copy(2)
        };
        #[expect(clippy::cast_precision_loss, reason = "channel counts are small")]
        let chf = p.ch as f32;
        for (row, &m) in mask.iter().enumerate().take(rows.min(u(p.rows))) {
            let base = (u(p.guard) + row) * u(p.ch);
            let on = m != 0.0;
            let ss: f32 = x[base..base + u(p.ch)].iter().map(|v| v * v).sum();
            let r = 1.0 / (ss / chf + p.eps).sqrt();
            if row_scale_only {
                self.store(1, row, if on { r } else { 0.0 });
            } else {
                for c in 0..u(p.ch) {
                    self.store(1, base + c, if on { x[base + c] * r * w[c] } else { 0.0 });
                }
            }
        }
    }

    fn rope(mut self, g: Grid) {
        let Params::Rope(p) = self.get(4) else {
            panic!("rope arguments")
        };
        let p: RopeParams = p;
        let [nx, ny, nz] = threads(g);
        let (cos, sin, mask) = (self.copy(1), self.copy(2), self.copy(3));
        for (r, &m) in mask.iter().enumerate().take(nz.min(u(p.rows))) {
            if m == 0.0 {
                continue;
            }
            let rem = r % u(p.board_rows);
            let y = (rem / u(p.pw)) as i32 - p.p;
            let x = (rem % u(p.pw)) as i32 - p.p;
            if y < 0 || y >= p.h || x < 0 || x >= p.w {
                continue;
            }
            for hh in 0..ny.min(u(p.num_q_heads + p.num_k_heads)) {
                for pr in 0..nx.min(u(p.num_pairs)) {
                    let is_k = hh >= u(p.num_q_heads);
                    let h = if is_k { hh - u(p.num_q_heads) } else { hh };
                    let col = if is_k { u(p.k_offset) } else { 0 } + h * u(p.head_dim) + 2 * pr;
                    let th = if p.table_heads == 1 {
                        0
                    } else if is_k {
                        h
                    } else {
                        h * u(p.num_k_heads) / u(p.num_q_heads)
                    };
                    let ti = (th * u(p.num_pairs) + pr) * u(p.h * p.w) + u(y * p.w + x);
                    let i = (u(p.guard) + r) * u(p.ld) + col;
                    let (x0, x1) = (self.buf(0)[i], self.buf(0)[i + 1]);
                    self.store(0, i, x0 * cos[ti] - x1 * sin[ti]);
                    self.store(0, i + 1, x0 * sin[ti] + x1 * cos[ti]);
                }
            }
        }
    }

    /// Softmax attention of one query row over the keys of its board that `mask` keeps, with
    /// probabilities rounded to fp16 when `half_p` (as `mf_attention_tensorops` stores them).
    fn attend(
        qkv: &[f32],
        p: &AttnParams,
        mask: &[f32],
        (qr, h, b0): (usize, usize, usize),
        half_p: bool,
    ) -> Vec<f32> {
        let kvh = h / u(p.num_heads / p.num_kv_heads);
        let (ld, guard) = (u(p.ld), u(p.guard));
        let q: Vec<f32> = (0..u(p.qhd))
            .map(|d| qkv[(guard + qr) * ld + h * u(p.qhd) + d] * p.scale)
            .collect();
        let mut scores = Vec::new();
        for kr in 0..u(p.board_rows) {
            let row = b0 + kr;
            if mask[row] == 0.0 {
                continue;
            }
            let kp = (guard + row) * ld + u(p.k_offset) + kvh * u(p.qhd);
            let s: f32 = q.iter().enumerate().map(|(d, qv)| qv * qkv[kp + d]).sum();
            scores.push((row, s));
        }
        let m = scores.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = scores.iter().map(|s| (s.1 - m).exp()).sum();
        let mut out = vec![0.0; u(p.vhd)];
        for (row, s) in scores {
            let mut pr = (s - m).exp() / sum;
            if half_p {
                pr = r16(pr);
            }
            let vp = (guard + row) * ld + u(p.v_offset) + kvh * u(p.vhd);
            for (d, o) in out.iter_mut().enumerate() {
                *o += pr * qkv[vp + d];
            }
        }
        out
    }

    fn attention_ref(mut self, g: Grid) {
        let Params::Attn(p) = self.get(3) else {
            panic!("attention arguments")
        };
        let [gx, gy, _] = groups(g);
        let (qkv, mask) = (self.copy(0), self.copy(2));
        let rows = u(p.b * p.board_rows);
        for h in 0..gy.min(u(p.num_heads)) {
            for qr in 0..(gx * 4).min(rows) {
                let o = (u(p.guard) + qr) * u(p.out_ld) + h * u(p.vhd);
                let v = if mask[qr] == 0.0 {
                    vec![0.0; u(p.vhd)]
                } else {
                    let b0 = qr / u(p.board_rows) * u(p.board_rows);
                    Self::attend(&qkv, &p, &mask, (qr, h, b0), false)
                };
                for (d, x) in v.into_iter().enumerate() {
                    self.store(1, o + d, x);
                }
            }
        }
    }

    fn attention_fused(mut self, g: Grid, (bq, _): (usize, usize)) {
        let Params::Attn(p) = self.get(3) else {
            panic!("attention arguments")
        };
        let [gx, gy, gz] = groups(g);
        let (qkv, mask) = (self.copy(0), self.copy(2));
        let l = u(p.board_rows);
        for b in 0..gz {
            for h in 0..gy {
                for q in 0..(gx * bq).min(l) {
                    let qr = b * l + q;
                    let v = Self::attend(&qkv, &p, &mask, (qr, h, b * l), true);
                    let o = (u(p.guard) + qr) * u(p.out_ld) + h * u(p.vhd);
                    for (d, x) in v.into_iter().enumerate() {
                        self.store(1, o + d, x);
                    }
                }
            }
        }
    }

    fn swiglu(mut self, g: Grid) {
        let Params::SwiGlu(p) = self.get(3) else {
            panic!("swiglu arguments")
        };
        let p: SwiGluParams = p;
        let [nx, ny, _] = threads(g);
        let (x, mask) = (self.copy(0), self.copy(2));
        let f = u(p.f);
        for (r, &m) in mask.iter().enumerate().take(ny.min(u(p.rows))) {
            for c in 0..nx.min(f) {
                let mut v = 0.0;
                if m != 0.0 {
                    let xi = (u(p.guard) + r) * 2 * f;
                    let (a, gt) = (x[xi + c], x[xi + f + c]);
                    v = a / (1.0 + (-a).exp()) * gt;
                }
                self.store(1, (u(p.guard) + r) * f + c, v);
            }
        }
    }

    fn wino_params(&self, n: u32) -> WinoParams {
        let Params::Wino(p) = self.get(n) else {
            panic!("winograd arguments")
        };
        p
    }

    fn wino_input(mut self, g: Grid) {
        let p = self.wino_params(2);
        let [nx, ny, _] = threads(g);
        let x = self.copy(0);
        let per_b = u(p.tiles_x * p.tiles_y);
        let plane = u(p.t * p.cin);
        for t in 0..ny.min(u(p.t)) {
            let (b, tt) = (t / per_b, t % per_b);
            let (ty, tx) = (tt / u(p.tiles_x), tt % u(p.tiles_x));
            let (py0, px0) = (2 * ty + u(p.p) - 1, 2 * tx + u(p.p) - 1);
            for c in 0..nx.min(u(p.cin)) {
                let mut d = [[0.0f32; 4]; 4];
                for (i, row) in d.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        let (py, px) = (py0 + i, px0 + j);
                        if py < u(p.ph) && px < u(p.pw) {
                            let r = u(p.guard) + b * u(p.board_rows) + py * u(p.pw) + px;
                            *v = x[r * u(p.cin) + c];
                        }
                    }
                }
                let mut w = [[0.0f32; 4]; 4];
                for j in 0..4 {
                    w[0][j] = d[0][j] - d[2][j];
                    w[1][j] = d[1][j] + d[2][j];
                    w[2][j] = d[2][j] - d[1][j];
                    w[3][j] = d[1][j] - d[3][j];
                }
                let o = t * u(p.cin) + c;
                for (i, wi) in w.iter().enumerate() {
                    let vals = [wi[0] - wi[2], wi[1] + wi[2], wi[2] - wi[1], wi[1] - wi[3]];
                    for (j, v) in vals.into_iter().enumerate() {
                        self.store(1, (i * 4 + j) * plane + o, v);
                    }
                }
            }
        }
    }

    fn wino_gemm(mut self, g: Grid, (bm, bn): (usize, usize)) {
        let p = self.wino_params(3);
        let [gx, gy, gz] = groups(g);
        let (v, w) = (self.copy(0), self.copy(1));
        let (t, cin, cout) = (u(p.t), u(p.cin), u(p.cout));
        for z in 0..gz {
            for row in 0..(gy * bm).min(t) {
                let mut acc = vec![0.0f32; cout];
                for ci in 0..cin {
                    let xv = v[z * t * cin + row * cin + ci];
                    if xv == 0.0 {
                        continue;
                    }
                    let wr = z * cin * cout + ci * cout;
                    for (c, a) in acc.iter_mut().enumerate() {
                        *a += xv * w[wr + c];
                    }
                }
                for (c, a) in acc.into_iter().enumerate().take((gx * bn).min(cout)) {
                    self.store(2, z * t * cout + row * cout + c, a);
                }
            }
        }
    }

    fn wino_output(mut self, g: Grid) {
        let p = self.wino_params(2);
        let [nx, ny, _] = threads(g);
        let (m, bias, mask, scale, shift) = (
            self.copy(0),
            self.copy(3),
            self.copy(4),
            self.copy(5),
            self.copy(6),
        );
        let (t_count, cout) = (u(p.t), u(p.cout));
        for gy in 0..ny {
            for c in 0..nx.min(cout) {
                if gy >= t_count {
                    let r = gy - t_count;
                    if r >= u(p.b * p.board_rows) {
                        continue;
                    }
                    let rem = r % u(p.board_rows);
                    let (py, px) = (rem / u(p.pw), rem % u(p.pw));
                    let (pp, h, w) = (u(p.p), u(p.h), u(p.w));
                    if py >= pp && py < pp + h && px >= pp && px < pp + w {
                        continue;
                    }
                    self.store(1, (u(p.guard) + r) * cout + c, 0.0);
                    continue;
                }
                let t = gy;
                let per_b = u(p.tiles_x * p.tiles_y);
                let (b, tt) = (t / per_b, t % per_b);
                let (ty, tx) = (tt / u(p.tiles_x), tt % u(p.tiles_x));
                let plane = t_count * cout;
                let mut mm = [[0.0f32; 4]; 4];
                for (i, row) in mm.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = m[t * cout + c + (i * 4 + j) * plane];
                    }
                }
                let mut a = [[0.0f32; 4]; 2];
                for j in 0..4 {
                    a[0][j] = mm[0][j] + mm[1][j] + mm[2][j];
                    a[1][j] = mm[1][j] - mm[2][j] - mm[3][j];
                }
                for (i, ai) in a.iter().enumerate() {
                    let out = [ai[0] + ai[1] + ai[2], ai[1] - ai[2] - ai[3]];
                    for (j, o) in out.into_iter().enumerate() {
                        let (y, x) = (2 * ty + i, 2 * tx + j);
                        if y >= u(p.h) || x >= u(p.w) {
                            continue;
                        }
                        let row = b * u(p.board_rows) + (y + u(p.p)) * u(p.pw) + x + u(p.p);
                        let yi = (u(p.guard) + row) * cout + c;
                        let mut v = o;
                        if p.flags & epi::BOARD_BIAS != 0 {
                            v += bias[b * cout + c];
                        }
                        if p.flags & epi::RESIDUAL != 0 {
                            v += self.buf(1)[yi];
                        }
                        if p.flags & epi::BNACT != 0 {
                            v = activate(v * scale[c] + shift[c], p.act);
                        }
                        self.store(1, yi, if mask[row] != 0.0 { v } else { 0.0 });
                    }
                }
            }
        }
    }
}
