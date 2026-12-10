//! The plan as a list of dispatches for one batch, which the Metal device runs in one command
//! buffer (and the CPU emulator in the tests runs the same way). Metal Fused `encodePack`,
//! `encodeStep` and `encodeWino`, with the encoder calls written down as data.

use super::kernels::Kernel;
use super::params::{
    AttnParams, BnActParams, ConvParams, EpiParams, MatVecParams, PadLayout, Params, PoolParams,
    RmsNormParams, RopeParams, SwiGluParams, UnpackParams, WinoParams, epi,
};
use super::plan::{Program, Step, StepKind, act, fb};

/// A buffer a dispatch binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Buf {
    /// An activation buffer (fp16), `act::*`.
    Act(usize),
    /// A per-board float buffer, `fb::*`.
    Float(usize),
    /// The input, float NCHW.
    Input,
    /// The mask, float `[rows]` padded.
    Mask,
    /// Each board's bias from the global inputs, float `[B][trunkC]`.
    Bias,
    /// The policy, float `[B][policyC][H*W]`.
    PolicyOut,
    /// The ownership, float `[B][H*W]`.
    OwnOut,
    /// The rows' RMSNorm scales, float `[rows]`.
    RowScale,
    /// The compact mask, float `[B][H*W]`.
    MaskC,
    /// Winograd's transformed input, fp16 `[16][T][cin]`.
    WinoV,
    /// Winograd's products, fp16 `[16][T][cout]`.
    WinoM,
    /// A weight buffer of the program.
    Weight(usize),
}

/// One argument of a dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Arg {
    Buf(Buf),
    Bytes(Params),
}

/// How many threads a dispatch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Grid {
    /// `dispatchThreads` of `size` in groups of `group`.
    Threads { size: [usize; 3], group: [usize; 3] },
    /// `dispatchThreadgroups` of `count`, each of `simdgroups` × the pipeline's
    /// `threadExecutionWidth` threads.
    Simd {
        count: [usize; 3],
        simdgroups: usize,
    },
    /// `dispatchThreadgroups` of `count`, each of `threads`.
    Groups { count: [usize; 3], threads: usize },
}

/// One kernel run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dispatch {
    pub kernel: &'static str,
    /// The kernel's tile, for the emulator's checks.
    pub tile: (usize, usize),
    /// `(index, argument)`.
    pub args: Vec<(u32, Arg)>,
    pub grid: Grid,
}

/// What to put in the command buffer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Cmd {
    Dispatch(Dispatch),
    /// `memoryBarrierWithScope:MTLBarrierScopeBuffers`.
    Barrier,
}

/// The threadgroup of the element-wise kernels (Metal Fused `kEltThreadsX`, `kEltThreadsY`).
const ELT: [usize; 3] = [32, 4, 1];

fn i(v: usize) -> i32 {
    i32::try_from(v).expect("sizes of a net fit in i32")
}

fn dispatch(k: &Kernel, args: Vec<(u32, Arg)>, grid: Grid) -> Cmd {
    Cmd::Dispatch(Dispatch {
        kernel: k.name,
        tile: (k.tile_m as usize, k.tile_n as usize),
        args,
        grid,
    })
}

fn buf(n: u32, b: Buf) -> (u32, Arg) {
    (n, Arg::Buf(b))
}

fn bytes(n: u32, p: Params) -> (u32, Arg) {
    (n, Arg::Bytes(p))
}

impl Program {
    /// The commands for a batch of `b`.
    pub(crate) fn encode(&self, b: usize) -> Vec<Cmd> {
        let mut cmds = vec![self.encode_pack(b)];
        for s in &self.steps {
            cmds.push(Cmd::Barrier);
            self.encode_step(&mut cmds, s, b);
        }
        cmds
    }

    /// Float NCHW → padded NHWC fp16 and the mask. Metal Fused `encodePack`.
    fn encode_pack(&self, b: usize) -> Cmd {
        let rows = b * self.board_rows;
        let layout = PadLayout {
            b: i(b),
            h: i(self.nn_y),
            w: i(self.nn_x),
            p: i(self.p),
            ph: i(self.ph),
            pw: i(self.pw),
            guard: i(self.guard),
            rows: i(rows),
        };
        dispatch(
            &self.choices.pack,
            vec![
                buf(0, Buf::Input),
                buf(1, Buf::Act(act::IN)),
                buf(2, Buf::Mask),
                bytes(3, Params::Pad(layout)),
                bytes(4, Params::Int2([i(self.in_c), i(self.in_ld)])),
            ],
            Grid::Threads {
                size: [self.in_ld, rows, 1],
                group: ELT,
            },
        )
    }

    /// The kernel for a convolution's shape: 32 × 64 tiles for few tiles, 64 × 64 for a
    /// multiple of 64, the narrow one for outputs not a multiple of 8. Metal Fused
    /// `convKernel`.
    fn conv_kernel(&self, ci: usize, rows: usize) -> &Kernel {
        let w = &self.convs[ci];
        let c = &self.choices;
        if w.swiglu2 {
            return c
                .swiglu2
                .as_ref()
                .expect("swiglu2 weights only with its kernel");
        }
        if let Some(small) = &c.conv_small
            && w.cout.is_multiple_of(64)
            && rows > 0
            && rows.div_ceil(64) * (w.cout / 64) < c.small_tile_limit
        {
            return small;
        }
        if let Some(wide) = &c.conv_wide
            && w.cout.is_multiple_of(64)
        {
            return wide;
        }
        if w.cout.is_multiple_of(8) {
            &c.conv
        } else {
            &c.conv_narrow
        }
    }

    /// Winograd F(2x2,3x3): transform the input, 16 products, transform out with the epilogue.
    /// Metal Fused `encodeWino`.
    fn encode_wino(&self, cmds: &mut Vec<Cmd>, s: &Step, b: usize) {
        let w = &self.convs[s.idx];
        let wk = self
            .choices
            .wino
            .as_ref()
            .expect("Winograd weights only with its kernels");
        let (tiles_x, tiles_y) = (self.nn_x.div_ceil(2), self.nn_y.div_ceil(2));
        let t = b * tiles_x * tiles_y;
        let wp = Params::Wino(WinoParams {
            b: i(b),
            h: i(self.nn_y),
            w: i(self.nn_x),
            p: i(self.p),
            ph: i(self.ph),
            pw: i(self.pw),
            guard: i(self.guard),
            cin: i(w.cin),
            cout: i(w.cout),
            tiles_x: i(tiles_x),
            tiles_y: i(tiles_y),
            t: i(t),
            board_rows: i(self.board_rows),
            flags: s.flags,
            act: 0,
        });
        let u = Buf::Weight(w.wino.expect("a Winograd step has U"));
        cmds.push(dispatch(
            &wk.input,
            vec![buf(0, Buf::Act(s.input)), buf(1, Buf::WinoV), bytes(2, wp)],
            Grid::Threads {
                size: [w.cin, t, 1],
                group: ELT,
            },
        ));
        cmds.push(Cmd::Barrier);
        let g = &wk.gemm;
        cmds.push(dispatch(
            g,
            vec![
                buf(0, Buf::WinoV),
                buf(1, u),
                buf(2, Buf::WinoM),
                bytes(3, wp),
            ],
            Grid::Simd {
                count: [
                    w.cout.div_ceil(g.tile_n as usize),
                    t.div_ceil(g.tile_m as usize),
                    16,
                ],
                simdgroups: g.simdgroups as usize,
            },
        ));
        cmds.push(Cmd::Barrier);
        cmds.push(dispatch(
            &wk.output,
            vec![
                buf(0, Buf::WinoM),
                buf(1, Buf::Act(s.out)),
                bytes(2, wp),
                buf(3, Buf::Bias),
                buf(4, Buf::Mask),
                buf(5, Buf::Mask),
                buf(6, Buf::Mask),
            ],
            Grid::Threads {
                size: [w.cout, t + b * self.board_rows, 1],
                group: ELT,
            },
        ));
    }

    fn encode_conv(&self, cmds: &mut Vec<Cmd>, s: &Step, b: usize) {
        if self.is_wino_step(s) {
            self.encode_wino(cmds, s, b);
            return;
        }
        let (b_rows, rows, l_p, l_pw, mask) = self.layout(s, b);
        let w = &self.convs[s.idx];
        let k = self.conv_kernel(s.idx, rows);
        let cp = ConvParams {
            rows: i(rows),
            cin: i(w.cin),
            cout: i(w.cout),
            guard: i(self.guard),
            pw: i(l_pw),
            ksize: i(w.ksize),
            board_rows: i(b_rows),
            flags: s.flags,
        };
        // RoPE reads the position from the input's layout; a remap gives the padded side's.
        let remap = s.flags & (epi::TO_COMPACT | epi::TO_PADDED) != 0;
        let mut ep = EpiParams {
            out_ld: i(if s.flags & epi::SWIGLU != 0 {
                w.cout / 2
            } else {
                w.cout
            }),
            rope_cols: 0,
            head_dim: 1,
            num_q_heads: 1,
            num_k_heads: 1,
            k_offset: 0,
            table_heads: 1,
            num_pairs: 1,
            h: i(self.nn_y),
            w: i(self.nn_x),
            p: i(if remap { self.p } else { l_p }),
            pw: i(if remap { self.pw } else { l_pw }),
            pad_board_rows: i(self.board_rows),
            bn_act: 0,
        };
        let (mut cos, mut sin) = (mask, mask);
        if s.flags & epi::ROPE != 0
            && let Some(a) = s.aux.map(|ai| &self.attns[ai])
        {
            ep.rope_cols = i((a.num_heads + a.num_kv_heads) * a.qhd);
            ep.head_dim = i(a.qhd);
            ep.num_q_heads = i(a.num_heads);
            ep.num_k_heads = i(a.num_kv_heads);
            ep.k_offset = i(a.num_heads * a.qhd);
            ep.table_heads = i(a.table_heads);
            ep.num_pairs = i(a.num_pairs);
            if let Some((c, sn)) = a.cos_sin {
                cos = Buf::Weight(c);
                sin = Buf::Weight(sn);
            }
        }
        let weights = Buf::Weight(w.w.expect("a direct convolution has its weights"));
        cmds.push(dispatch(
            k,
            vec![
                buf(0, Buf::Act(s.input)),
                buf(1, weights),
                buf(2, Buf::Act(s.out)),
                bytes(3, Params::Conv(cp)),
                buf(4, Buf::Bias),
                buf(5, mask),
                bytes(6, Params::Epi(ep)),
                buf(7, Buf::RowScale),
                buf(8, cos),
                buf(9, sin),
            ],
            Grid::Simd {
                count: [
                    w.cout.div_ceil(k.tile_n as usize),
                    rows.div_ceil(k.tile_m as usize),
                    1,
                ],
                simdgroups: k.simdgroups as usize,
            },
        ));
    }

    /// The input's layout of `s`: rows a board, rows, padding, row width, and mask buffer.
    fn layout(&self, s: &Step, b: usize) -> (usize, usize, usize, usize, Buf) {
        if s.compact {
            let hw = self.nn_x * self.nn_y;
            (hw, b * hw, 0, self.nn_x, Buf::MaskC)
        } else {
            (
                self.board_rows,
                b * self.board_rows,
                self.p,
                self.pw,
                Buf::Mask,
            )
        }
    }

    /// One step. Metal Fused `encodeStep`.
    fn encode_step(&self, cmds: &mut Vec<Cmd>, s: &Step, b: usize) {
        let (b_rows, rows, l_p, l_pw, mask) = self.layout(s, b);
        let c = &self.choices;
        let tk = c.transformer.as_ref();
        let cmd = match s.kind {
            StepKind::Conv => {
                self.encode_conv(cmds, s, b);
                return;
            }
            StepKind::BnAct => {
                let w = &self.bns[s.idx];
                let p = BnActParams {
                    rows: i(rows),
                    ch: i(w.ch),
                    guard: i(self.guard),
                    act: w.act,
                    board_rows: i(b_rows),
                    has_board_bias: i32::from(s.flags != 0),
                };
                dispatch(
                    &c.bn_act,
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, Buf::Act(s.out)),
                        buf(2, Buf::Weight(w.scale)),
                        buf(3, Buf::Weight(w.bias)),
                        buf(4, mask),
                        bytes(5, Params::BnAct(p)),
                        buf(6, Buf::Float(fb::GBIAS)),
                    ],
                    Grid::Threads {
                        size: [w.ch, rows, 1],
                        group: ELT,
                    },
                )
            }
            StepKind::Pool => {
                let p = PoolParams {
                    b: i(b),
                    ch: i(s.idx),
                    guard: i(self.guard),
                    board_rows: i(self.board_rows),
                    mode: s.flags,
                };
                dispatch(
                    &c.gpool,
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, mask),
                        buf(2, Buf::Float(s.out)),
                        bytes(3, Params::Pool(p)),
                    ],
                    Grid::Threads {
                        size: [s.idx, b, 1],
                        group: [32, 1, 1],
                    },
                )
            }
            StepKind::MatVec => {
                let w = &self.mats[s.idx];
                let p = MatVecParams {
                    b: i(b),
                    in_c: i(w.in_c),
                    out_c: i(w.out_c),
                    has_bias: i32::from(w.bias.is_some()),
                    act: w.act,
                };
                dispatch(
                    &c.matvec,
                    vec![
                        buf(0, Buf::Float(s.input)),
                        buf(1, Buf::Weight(w.w)),
                        buf(2, Buf::Float(s.out)),
                        bytes(3, Params::MatVec(p)),
                        buf(4, Buf::Weight(w.bias.unwrap_or(w.w))),
                    ],
                    Grid::Threads {
                        size: [w.out_c, b, 1],
                        group: [32, 1, 1],
                    },
                )
            }
            StepKind::RmsNorm | StepKind::RowScale => {
                let w = &self.rmss[s.idx];
                let p = Params::RmsNorm(RmsNormParams {
                    rows: i(rows),
                    ch: i(w.ch),
                    guard: i(self.guard),
                    eps: w.eps,
                });
                let tk = tk.expect("transformer steps have their kernels");
                let args = if s.kind == StepKind::RmsNorm {
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, Buf::Act(s.out)),
                        buf(
                            2,
                            Buf::Weight(w.w.expect("an unfused RMSNorm has its weight")),
                        ),
                        buf(3, mask),
                        bytes(4, p),
                    ]
                } else {
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, Buf::RowScale),
                        buf(2, mask),
                        bytes(3, p),
                    ]
                };
                let k = if s.kind == StepKind::RmsNorm {
                    &tk.rmsnorm
                } else {
                    &tk.rowscale
                };
                dispatch(
                    k,
                    args,
                    Grid::Groups {
                        count: [rows.div_ceil(4), 1, 1],
                        threads: 128,
                    },
                )
            }
            StepKind::Rope => {
                let a = &self.attns[s.idx];
                let (cos, sin) = a.cos_sin.expect("a RoPE step has its tables");
                let p = RopeParams {
                    rows: i(rows),
                    ld: i(self.qkv_ld(a)),
                    guard: i(self.guard),
                    head_dim: i(a.qhd),
                    num_pairs: i(a.num_pairs),
                    num_q_heads: i(a.num_heads),
                    num_k_heads: i(a.num_kv_heads),
                    k_offset: i(a.num_heads * a.qhd),
                    table_heads: i(a.table_heads),
                    h: i(self.nn_y),
                    w: i(self.nn_x),
                    p: i(l_p),
                    pw: i(l_pw),
                    board_rows: i(b_rows),
                };
                dispatch(
                    &tk.expect("transformer steps have their kernels").rope,
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, Buf::Weight(cos)),
                        buf(2, Buf::Weight(sin)),
                        buf(3, mask),
                        bytes(4, Params::Rope(p)),
                    ],
                    Grid::Threads {
                        size: [a.num_pairs, a.num_heads + a.num_kv_heads, rows],
                        group: [16, 4, 1],
                    },
                )
            }
            StepKind::Attention => {
                let a = &self.attns[s.idx];
                let k_off = a.num_heads * a.qhd;
                let v_off = k_off + a.num_kv_heads * a.qhd;
                // 1/√d is in Q's weights.
                let p = AttnParams {
                    b: i(b),
                    board_rows: i(b_rows),
                    guard: i(self.guard),
                    ld: i(v_off + a.num_kv_heads * a.vhd),
                    num_heads: i(a.num_heads),
                    num_kv_heads: i(a.num_kv_heads),
                    qhd: i(a.qhd),
                    vhd: i(a.vhd),
                    k_offset: i(k_off),
                    v_offset: i(v_off),
                    out_ld: i(a.num_heads * a.vhd),
                    scale: 1.0,
                };
                let tk = tk.expect("transformer steps have their kernels");
                let (k, grid) = if a.fused {
                    let k = &tk.attention;
                    let grid = Grid::Simd {
                        count: [b_rows.div_ceil(k.tile_m as usize), a.num_heads, b],
                        simdgroups: 4,
                    };
                    (k, grid)
                } else {
                    let grid = Grid::Groups {
                        count: [rows.div_ceil(4), a.num_heads, 1],
                        threads: 128,
                    };
                    (&tk.attention_ref, grid)
                };
                dispatch(
                    k,
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, Buf::Act(s.out)),
                        buf(2, mask),
                        bytes(3, Params::Attn(p)),
                    ],
                    grid,
                )
            }
            StepKind::SwiGlu => {
                let p = SwiGluParams {
                    rows: i(rows),
                    f: i(s.idx),
                    guard: i(self.guard),
                };
                dispatch(
                    &tk.expect("transformer steps have their kernels").swiglu,
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, Buf::Act(s.out)),
                        buf(2, mask),
                        bytes(3, Params::SwiGlu(p)),
                    ],
                    Grid::Threads {
                        size: [s.idx, rows, 1],
                        group: ELT,
                    },
                )
            }
            StepKind::Unpack => {
                let p = UnpackParams {
                    b: i(b),
                    ch: i(s.idx),
                    guard: i(self.guard),
                    h: i(self.nn_y),
                    w: i(self.nn_x),
                    p: i(self.p),
                    pw: i(self.pw),
                    board_rows: i(self.board_rows),
                };
                let out = if s.out == 0 {
                    Buf::PolicyOut
                } else {
                    Buf::OwnOut
                };
                dispatch(
                    &c.unpack,
                    vec![
                        buf(0, Buf::Act(s.input)),
                        buf(1, out),
                        bytes(2, Params::Unpack(p)),
                    ],
                    Grid::Threads {
                        size: [self.nn_x * self.nn_y, s.idx, b],
                        group: [32, 1, 1],
                    },
                )
            }
        };
        cmds.push(cmd);
    }

    /// Every buffer of a batch of up to `max_b` that is not a weight: its length in elements
    /// and whether it holds fp16.
    pub(crate) fn scratch_buffers(&self, max_b: usize) -> Vec<(Buf, usize, bool)> {
        let hw = self.nn_x * self.nn_y;
        let rows = max_b * self.board_rows;
        let mut v = Vec::new();
        for (a, &w) in self.act_width.iter().enumerate() {
            v.push((Buf::Act(a), (rows + 2 * self.guard) * w.max(1), true));
        }
        for (f, &w) in self.float_width.iter().enumerate() {
            v.push((Buf::Float(f), max_b * w.max(1), false));
        }
        v.extend([
            (Buf::Input, max_b * self.in_c * hw, false),
            (Buf::Mask, rows, false),
            (Buf::Bias, max_b * self.trunk_c, false),
            (Buf::PolicyOut, max_b * self.policy_c.max(1) * hw, false),
            (Buf::OwnOut, max_b * hw, false),
            (Buf::RowScale, rows, false),
            (Buf::MaskC, max_b * hw, false),
        ]);
        if self.wino_max_cin > 0 {
            let t = max_b * self.nn_x.div_ceil(2) * self.nn_y.div_ceil(2);
            v.push((Buf::WinoV, 16 * t * self.wino_max_cin, true));
            v.push((Buf::WinoM, 16 * t * self.wino_max_cout, true));
        }
        v
    }

    /// Bytes of [`Self::scratch_buffers`].
    pub(crate) fn scratch_bytes(&self, max_b: usize) -> usize {
        self.scratch_buffers(max_b)
            .iter()
            .map(|&(_, n, half)| n * if half { 2 } else { 4 })
            .sum()
    }
}
