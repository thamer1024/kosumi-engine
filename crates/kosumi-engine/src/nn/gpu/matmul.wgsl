// c = a × b (or c += a × b), with any strides: element (i, j) of matrix z of `a` is at
// a[a_off + z * a_bs + i * a_rs + j * a_cs]. Each workgroup of 16 × 16 threads computes a
// 64 × 64 tile of c, each thread 4 × 4 values of it, taking k 16 at a time through
// workgroup memory.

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

const TILE: u32 = 64u;
const KSTEP: u32 = 16u;
// ta[k][i]: a's tile with k first; tb[k][j]: b's tile.
var<workgroup> ta: array<array<f32, 64>, 16>;
var<workgroup> tb: array<array<f32, 64>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) l: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) w: vec3<u32>,
) {
    let row0 = w.y * TILE;
    let col0 = w.x * TILE;
    let a_base = p.a_off + w.z * p.a_bs;
    let b_base = p.b_off + w.z * p.b_bs;
    // Rows l.y + 16 i and columns l.x + 16 j of the tile, as vectors along j. Each value has
    // its own name and no index varies at run time, so that compilers keep them in registers
    // (naga bounds Vulkan's loops, which can stop a driver unrolling them).
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < p.k; k0 += KSTEP) {
        for (var e = 0u; e < 4u; e++) {
            let idx = li + 256u * e;
            // a: 64 rows × 16 k, consecutive threads along k.
            let ar = idx / KSTEP;
            let ak = idx % KSTEP;
            var av = 0.0;
            if (row0 + ar < p.m && k0 + ak < p.k) {
                av = f32(a[a_base + (row0 + ar) * p.a_rs + (k0 + ak) * p.a_cs]);
            }
            ta[ak][ar] = av;
            // b: 16 k × 64 columns, consecutive threads along the columns.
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
            let av = vec4<f32>(ta[kk][l.y], ta[kk][l.y + 16u], ta[kk][l.y + 32u], ta[kk][l.y + 48u]);
            let bv = vec4<f32>(tb[kk][l.x], tb[kk][l.x + 16u], tb[kk][l.x + 32u], tb[kk][l.x + 48u]);
            acc0 = fma(vec4<f32>(av.x), bv, acc0);
            acc1 = fma(vec4<f32>(av.y), bv, acc1);
            acc2 = fma(vec4<f32>(av.z), bv, acc2);
            acc3 = fma(vec4<f32>(av.w), bv, acc3);
        }
        workgroupBarrier();
    }
    let c_base = p.c_off + w.z * p.c_bs;
    store_row(c_base, row0 + l.y, col0 + l.x, acc0);
    store_row(c_base, row0 + l.y + 16u, col0 + l.x, acc1);
    store_row(c_base, row0 + l.y + 32u, col0 + l.x, acc2);
    store_row(c_base, row0 + l.y + 48u, col0 + l.x, acc3);
}

// Stores v at columns col + 16 j of a row, j = 0 to 3.
fn store_row(c_base: u32, row: u32, col: u32, v: vec4<f32>) {
    store(c_base, row, col, v.x);
    store(c_base, row, col + 16u, v.y);
    store(c_base, row, col + 32u, v.z);
    store(c_base, row, col + 48u, v.w);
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
