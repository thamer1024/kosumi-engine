// Adds one bias per batch row and channel to every position. KataGo `addNCBiasInplace`.
struct Params { c: u32, area: u32, total: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> values: array<T>;
@group(0) @binding(2) var<storage, read> bias: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.total) { return; }
    let n = i / (p.area * p.c);
    values[i] = T(f32(values[i]) + f32(bias[n * p.c + i % p.c]));
}
