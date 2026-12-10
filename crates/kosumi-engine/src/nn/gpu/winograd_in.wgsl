// The input transform of a 3 × 3 convolution by Winograd F(4 × 4, 3 × 3): for each tile of
// 4 × 4 outputs and each input channel, the 6 × 6 input patch around it (zero outside the
// board) becomes B^T d B. KataGo 1.18.1 cpp/neuralnet/openclkernels.cpp
// `winogradTransformNCHW` with CONV_XSIZE 3 and OUTTILE_XSIZE 4, on rows of `ic` channels.
// Item i is channel i % ic of tile i / ic (batch, then tile row, then tile column); it goes
// to v[(e * tiles + tile) * ic + channel] for each of the 36 places e.
struct Params { batch: u32, y_len: u32, x_len: u32, ic: u32, tiles_x: u32, tiles_y: u32, tiles: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<T>;
@group(0) @binding(2) var<storage, read_write> v: array<T>;

fn load(n: u32, y: i32, x: i32, ch: u32) -> f32 {
    if (y < 0 || y >= i32(p.y_len) || x < 0 || x >= i32(p.x_len)) { return 0.0; }
    return f32(input[((n * p.y_len + u32(y)) * p.x_len + u32(x)) * p.ic + ch]);
}

// B^T z for one line of 6.
fn bt(z0: f32, z1: f32, z2: f32, z3: f32, z4: f32, z5: f32) -> array<f32, 6> {
    return array<f32, 6>(
        4.0 * z0 - 5.0 * z2 + z4,
        -4.0 * z1 - 4.0 * z2 + z3 + z4,
        4.0 * z1 - 4.0 * z2 - z3 + z4,
        -2.0 * z1 - z2 + 2.0 * z3 + z4,
        2.0 * z1 - z2 - 2.0 * z3 + z4,
        4.0 * z1 - 5.0 * z3 + z5,
    );
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.tiles * p.ic) { return; }
    let ch = i % p.ic;
    let tile = i / p.ic;
    let tx = tile % p.tiles_x;
    let ty = (tile / p.tiles_x) % p.tiles_y;
    let n = tile / (p.tiles_x * p.tiles_y);
    let y0 = i32(ty * 4u) - 1;
    let x0 = i32(tx * 4u) - 1;
    // Rows first: r[y][e] = (z B)[y][e] for each input row y.
    var r: array<array<f32, 6>, 6>;
    for (var y = 0; y < 6; y++) {
        r[y] = bt(load(n, y0 + y, x0, ch), load(n, y0 + y, x0 + 1, ch), load(n, y0 + y, x0 + 2, ch),
                  load(n, y0 + y, x0 + 3, ch), load(n, y0 + y, x0 + 4, ch), load(n, y0 + y, x0 + 5, ch));
    }
    let stride = p.tiles * p.ic;
    for (var ex = 0; ex < 6; ex++) {
        let c = bt(r[0][ex], r[1][ex], r[2][ex], r[3][ex], r[4][ex], r[5][ex]);
        for (var ey = 0; ey < 6; ey++) {
            v[u32(ey * 6 + ex) * stride + i] = T(c[ey]);
        }
    }
}
