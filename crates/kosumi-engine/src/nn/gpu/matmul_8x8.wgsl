// c = a × b (or c += a × b), with any strides, as matmul.wgsl, but each thread computes 8 × 8
// values of c rather than 4 × 4, so that it reads workgroup memory half as often for each
// multiply-add: workgroups of 8 × 8 threads, tiles of 64 × 64, k 16 at a time. Thread (x, y)
// takes rows y + 8 i and columns 4 x to 4 x + 3 and 32 + 4 x to 35 + 4 x of the tile.
// The accumulators have their own names, so that compilers keep them in registers.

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
// ta[k][i]: a's tile with k first; tb[k][j / 4][j % 4]: b's tile.
var<workgroup> ta: array<array<f32, 64>, 16>;
var<workgroup> tb: array<array<vec4<f32>, 16>, 16>;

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
    var c0l = vec4<f32>(0.0);
    var c0r = vec4<f32>(0.0);
    var c1l = vec4<f32>(0.0);
    var c1r = vec4<f32>(0.0);
    var c2l = vec4<f32>(0.0);
    var c2r = vec4<f32>(0.0);
    var c3l = vec4<f32>(0.0);
    var c3r = vec4<f32>(0.0);
    var c4l = vec4<f32>(0.0);
    var c4r = vec4<f32>(0.0);
    var c5l = vec4<f32>(0.0);
    var c5r = vec4<f32>(0.0);
    var c6l = vec4<f32>(0.0);
    var c6r = vec4<f32>(0.0);
    var c7l = vec4<f32>(0.0);
    var c7r = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < p.k; k0 += KSTEP) {
        for (var e = 0u; e < 16u; e++) {
            let idx = li + 64u * e;
            // a: 64 rows × 16 k, consecutive threads along k.
            let ar = idx / KSTEP;
            let ak = idx % KSTEP;
            var av = 0.0;
            if (row0 + ar < p.m && k0 + ak < p.k) {
                av = f32(a[a_base + (row0 + ar) * p.a_rs + (k0 + ak) * p.a_cs]);
            }
            ta[ak][ar] = av;
        }
        // b: 16 k × 16 vectors of 4 columns, consecutive threads along the columns. Each
        // thread writes whole vectors: writing one component of a vector in workgroup memory
        // reads and writes all four on Metal, so threads sharing a vector overwrote each other.
        for (var e = 0u; e < 4u; e++) {
            let idx = li + 64u * e;
            let bk = idx / 16u;
            let bj = idx % 16u;
            let bc = col0 + 4u * bj;
            var bv = vec4<f32>(0.0);
            if (k0 + bk < p.k) {
                let row = b_base + (k0 + bk) * p.b_rs;
                if (bc < p.n) { bv.x = f32(b[row + bc * p.b_cs]); }
                if (bc + 1u < p.n) { bv.y = f32(b[row + (bc + 1u) * p.b_cs]); }
                if (bc + 2u < p.n) { bv.z = f32(b[row + (bc + 2u) * p.b_cs]); }
                if (bc + 3u < p.n) { bv.w = f32(b[row + (bc + 3u) * p.b_cs]); }
            }
            tb[bk][bj] = bv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < KSTEP; kk++) {
            let bl = tb[kk][l.x];
            let br = tb[kk][l.x + 8u];
            let a0 = ta[kk][l.y + 0u];
            let a1 = ta[kk][l.y + 8u];
            let a2 = ta[kk][l.y + 16u];
            let a3 = ta[kk][l.y + 24u];
            let a4 = ta[kk][l.y + 32u];
            let a5 = ta[kk][l.y + 40u];
            let a6 = ta[kk][l.y + 48u];
            let a7 = ta[kk][l.y + 56u];
            c0l = fma(vec4<f32>(a0), bl, c0l);
            c0r = fma(vec4<f32>(a0), br, c0r);
            c1l = fma(vec4<f32>(a1), bl, c1l);
            c1r = fma(vec4<f32>(a1), br, c1r);
            c2l = fma(vec4<f32>(a2), bl, c2l);
            c2r = fma(vec4<f32>(a2), br, c2r);
            c3l = fma(vec4<f32>(a3), bl, c3l);
            c3r = fma(vec4<f32>(a3), br, c3r);
            c4l = fma(vec4<f32>(a4), bl, c4l);
            c4r = fma(vec4<f32>(a4), br, c4r);
            c5l = fma(vec4<f32>(a5), bl, c5l);
            c5r = fma(vec4<f32>(a5), br, c5r);
            c6l = fma(vec4<f32>(a6), bl, c6l);
            c6r = fma(vec4<f32>(a6), br, c6r);
            c7l = fma(vec4<f32>(a7), bl, c7l);
            c7r = fma(vec4<f32>(a7), br, c7r);
        }
        workgroupBarrier();
    }
    let c_base = p.c_off + w.z * p.c_bs;
    store4(c_base, row0 + l.y + 0u, col0 + 4u * l.x, c0l);
    store4(c_base, row0 + l.y + 0u, col0 + 32u + 4u * l.x, c0r);
    store4(c_base, row0 + l.y + 8u, col0 + 4u * l.x, c1l);
    store4(c_base, row0 + l.y + 8u, col0 + 32u + 4u * l.x, c1r);
    store4(c_base, row0 + l.y + 16u, col0 + 4u * l.x, c2l);
    store4(c_base, row0 + l.y + 16u, col0 + 32u + 4u * l.x, c2r);
    store4(c_base, row0 + l.y + 24u, col0 + 4u * l.x, c3l);
    store4(c_base, row0 + l.y + 24u, col0 + 32u + 4u * l.x, c3r);
    store4(c_base, row0 + l.y + 32u, col0 + 4u * l.x, c4l);
    store4(c_base, row0 + l.y + 32u, col0 + 32u + 4u * l.x, c4r);
    store4(c_base, row0 + l.y + 40u, col0 + 4u * l.x, c5l);
    store4(c_base, row0 + l.y + 40u, col0 + 32u + 4u * l.x, c5r);
    store4(c_base, row0 + l.y + 48u, col0 + 4u * l.x, c6l);
    store4(c_base, row0 + l.y + 48u, col0 + 32u + 4u * l.x, c6r);
    store4(c_base, row0 + l.y + 56u, col0 + 4u * l.x, c7l);
    store4(c_base, row0 + l.y + 56u, col0 + 32u + 4u * l.x, c7r);
}

// Stores v at columns col to col + 3 of a row.
fn store4(c_base: u32, row: u32, col: u32, v: vec4<f32>) {
    store(c_base, row, col, v.x);
    store(c_base, row, col + 1u, v.y);
    store(c_base, row, col + 2u, v.z);
    store(c_base, row, col + 3u, v.w);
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
