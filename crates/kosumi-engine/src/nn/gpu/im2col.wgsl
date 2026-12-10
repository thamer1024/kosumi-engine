// Image patches for a convolution with zero padding: patch row r holds, for each (dy, dx) of
// the kernel, the `ic` channels of the input at (y + dy - ky/2, x + dx - kx/2).
struct Params { batch: u32, y_len: u32, x_len: u32, ic: u32, ky: u32, kx: u32, total: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<T>;
@group(0) @binding(2) var<storage, read_write> patches: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.total) { return; }
    let patch_len = p.ky * p.kx * p.ic;
    let row = i / patch_len;
    let j = i % patch_len;
    let ch = j % p.ic;
    let dx = (j / p.ic) % p.kx;
    let dy = j / (p.ic * p.kx);
    let area = p.y_len * p.x_len;
    let n = row / area;
    let y = i32((row % area) / p.x_len);
    let x = i32(row % p.x_len);
    let sy = y + i32(dy) - i32(p.ky / 2u);
    let sx = x + i32(dx) - i32(p.kx / 2u);
    var v = 0.0;
    if (sy >= 0 && sy < i32(p.y_len) && sx >= 0 && sx < i32(p.x_len)) {
        v = f32(input[((n * p.y_len + u32(sy)) * p.x_len + u32(sx)) * p.ic + ch]);
    }
    patches[i] = T(v);
}
