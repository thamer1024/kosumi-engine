// A merged batch norm and activation, zero where the mask is not 1. KataGo `BatchNormLayer`.
struct Params { c: u32, total: u32, act: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<T>;
@group(0) @binding(2) var<storage, read> scale: array<T>;
@group(0) @binding(3) var<storage, read> bias: array<T>;
@group(0) @binding(4) var<storage, read> mask: array<T>;
@group(0) @binding(5) var<storage, read_write> output: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.total) { return; }
    let ch = i % p.c;
    var v = 0.0;
    if (f32(mask[i / p.c]) == 1.0) {
        v = activate(f32(input[i]) * f32(scale[ch]) + f32(bias[ch]), p.act);
    }
    output[i] = T(v);
}
