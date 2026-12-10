// The output transform of a 3 × 3 convolution by Winograd F(4 × 4, 3 × 3): for each tile and
// output channel, the 36 products m become the 4 × 4 outputs A^T m A, written (or added, when
// `accumulate`) on the board. KataGo 1.18.1 cpp/neuralnet/openclkernels.cpp
// `winogradUntransformNCHW` with CONV_XSIZE 3 and OUTTILE_XSIZE 4, on rows of `oc` channels.
// Item i is channel i % oc of tile i / oc; m[(e * tiles + tile) * oc + channel].
struct Params { batch: u32, y_len: u32, x_len: u32, oc: u32, tiles_x: u32, tiles_y: u32, tiles: u32, accumulate: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> m: array<T>;
@group(0) @binding(2) var<storage, read_write> out: array<T>;

// A^T z for one line of 6.
fn at(z0: f32, z1: f32, z2: f32, z3: f32, z4: f32, z5: f32) -> array<f32, 4> {
    return array<f32, 4>(
        z0 + z1 + z2 + z3 + z4,
        (z1 - z2) + 2.0 * (z3 - z4),
        (z1 + z2) + 4.0 * (z3 + z4),
        (z1 - z2) + 8.0 * (z3 - z4) + z5,
    );
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.tiles * p.oc) { return; }
    let ch = i % p.oc;
    let tile = i / p.oc;
    let tx = tile % p.tiles_x;
    let ty = (tile / p.tiles_x) % p.tiles_y;
    let n = tile / (p.tiles_x * p.tiles_y);
    let stride = p.tiles * p.oc;
    // Rows of the 6 × 6 first: r[ey][ox] = (m A)[ey][ox].
    var r: array<array<f32, 4>, 6>;
    for (var ey = 0u; ey < 6u; ey++) {
        let b = ey * 6u * stride + i;
        r[ey] = at(f32(m[b]), f32(m[b + stride]), f32(m[b + 2u * stride]),
                   f32(m[b + 3u * stride]), f32(m[b + 4u * stride]), f32(m[b + 5u * stride]));
    }
    for (var ox = 0u; ox < 4u; ox++) {
        let c = at(r[0][ox], r[1][ox], r[2][ox], r[3][ox], r[4][ox], r[5][ox]);
        let x = tx * 4u + ox;
        for (var oy = 0u; oy < 4u; oy++) {
            let y = ty * 4u + oy;
            if (y < p.y_len && x < p.x_len) {
                let o = ((n * p.y_len + y) * p.x_len + x) * p.oc + ch;
                if (p.accumulate != 0u) {
                    out[o] = T(f32(out[o]) + c[oy]);
                } else {
                    out[o] = T(c[oy]);
                }
            }
        }
    }
}
