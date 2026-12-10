// c = a × b (or c += a × b), as matmul.wgsl, with smaller tiles for products of few rows, such
// as the 36 of a Winograd convolution on one board (25 rows): each workgroup of 8 × 8 threads
// computes a 32 × 32 tile of c, each thread 4 × 4 values of it, taking k 32 at a time, so that
// there are more workgroups and fewer steps.

struct Params {
    m: u32, n: u32, k: u32, accumulate: u32,
    a_off: u32, a_rs: u32, a_cs: u32, a_bs: u32,
    b_off: u32, b_rs: u32, b_cs: u32, b_bs: u32,
    c_off: u32, c_rs: u32, c_cs: u32, c_bs: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<T>;
@group(0) @binding(2) var<storage, read> b: array<T>;
@group(0) @binding(3) var<storage, read_write> c: array<T>;

const TILE: u32 = 32u;
const KSTEP: u32 = 32u;
var<workgroup> ta: array<array<f32, 32>, 32>;
var<workgroup> tb: array<array<f32, 32>, 32>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(local_invocation_id) l: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) w: vec3<u32>,
) {
    let row0 = w.y * TILE;
    let col0 = w.x * TILE;
    let a_base = p.a_off + w.z * p.a_bs;
    let b_base = p.b_off + w.z * p.b_bs;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < p.k; k0 += KSTEP) {
        for (var e = 0u; e < 16u; e++) {
            let idx = li + 64u * e;
            // a: 32 rows × 32 k, consecutive threads along k.
            let ar = idx / KSTEP;
            let ak = idx % KSTEP;
            var av = 0.0;
            if (row0 + ar < p.m && k0 + ak < p.k) {
                av = f32(a[a_base + (row0 + ar) * p.a_rs + (k0 + ak) * p.a_cs]);
            }
            ta[ak][ar] = av;
            // b: 32 k × 32 columns, consecutive threads along the columns.
            let bk = idx / TILE;
            let bc = idx % TILE;
            var bv = 0.0;
            if (k0 + bk < p.k && col0 + bc < p.n) {
                bv = f32(b[b_base + (k0 + bk) * p.b_rs + (col0 + bc) * p.b_cs]);
            }
            tb[bk][bc] = bv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < KSTEP; kk++) {
            let av = vec4<f32>(ta[kk][l.y], ta[kk][l.y + 8u], ta[kk][l.y + 16u], ta[kk][l.y + 24u]);
            let bv = vec4<f32>(tb[kk][l.x], tb[kk][l.x + 8u], tb[kk][l.x + 16u], tb[kk][l.x + 24u]);
            acc0 = fma(vec4<f32>(av.x), bv, acc0);
            acc1 = fma(vec4<f32>(av.y), bv, acc1);
            acc2 = fma(vec4<f32>(av.z), bv, acc2);
            acc3 = fma(vec4<f32>(av.w), bv, acc3);
        }
        workgroupBarrier();
    }
    let c_base = p.c_off + w.z * p.c_bs;
    store_row(c_base, row0 + l.y, col0 + l.x, acc0);
    store_row(c_base, row0 + l.y + 8u, col0 + l.x, acc1);
    store_row(c_base, row0 + l.y + 16u, col0 + l.x, acc2);
    store_row(c_base, row0 + l.y + 24u, col0 + l.x, acc3);
}

// Stores v at columns col + 8 j of a row, j = 0 to 3.
fn store_row(c_base: u32, row: u32, col: u32, v: vec4<f32>) {
    store(c_base, row, col, v.x);
    store(c_base, row, col + 8u, v.y);
    store(c_base, row, col + 16u, v.z);
    store(c_base, row, col + 24u, v.w);
}

fn store(c_base: u32, row: u32, col: u32, v: f32) {
    if (row < p.m && col < p.n) {
        let ci = c_base + row * p.c_rs + col * p.c_cs;
        if (p.accumulate != 0u) {
            c[ci] = T(f32(c[ci]) + v);
        } else {
            c[ci] = T(v);
        }
    }
}
