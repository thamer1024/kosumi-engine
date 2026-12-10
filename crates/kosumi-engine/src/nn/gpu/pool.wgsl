// Pools each channel over the board into 3 values per channel. Mode 0: mean, scaled mean and
// max (KataGo `poolRowsGPool`); mode 1: mean and two scaled means (`poolRowsValueHead`).
struct Params { c: u32, area: u32, batch: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<T>;
@group(0) @binding(2) var<storage, read> mask: array<T>;
@group(0) @binding(3) var<storage, read> mask_sum: array<T>;
@group(0) @binding(4) var<storage, read_write> output: array<T>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= p.batch * p.c) { return; }
    let n = i / p.c;
    let ch = i % p.c;
    var s = 0.0;
    var m = -1.0;
    for (var pos = 0u; pos < p.area; pos++) {
        let x = f32(input[(n * p.area + pos) * p.c + ch]);
        s = s + x;
        m = max(m, x + (f32(mask[n * p.area + pos]) - 1.0));
    }
    let div = f32(mask_sum[n]);
    let sqrt_div = sqrt(div);
    let mean = s / div;
    let o = n * 3u * p.c;
    output[o + ch] = T(mean);
    output[o + ch + p.c] = T(mean * (sqrt_div - 14.0) * 0.1);
    if (p.mode == 0u) {
        output[o + ch + 2u * p.c] = T(m);
    } else {
        output[o + ch + 2u * p.c] = T(mean * ((sqrt_div - 14.0) * (sqrt_div - 14.0) * 0.01 - 0.1));
    }
}
