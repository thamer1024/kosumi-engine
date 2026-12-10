// Adds a bias to each channel (when `has_bias`), then an activation. KataGo `MatBiasLayer`
// and `ActivationLayer` on rows of `c` channels.
struct Params { c: u32, total: u32, act: u32, has_bias: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> values: array<T>;
@group(0) @binding(2) var<storage, read> bias: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.total) { return; }
    var v = f32(values[i]);
    if (p.has_bias != 0u) { v = v + f32(bias[i % p.c]); }
    values[i] = T(activate(v, p.act));
}
