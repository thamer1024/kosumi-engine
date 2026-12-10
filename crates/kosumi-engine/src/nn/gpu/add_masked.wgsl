// trunk += out × mask: the residual addition of KataGo's transformer blocks.
struct Params { c: u32, total: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> trunk: array<T>;
@group(0) @binding(2) var<storage, read> out: array<T>;
@group(0) @binding(3) var<storage, read> mask: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.total) { return; }
    trunk[i] = T(f32(trunk[i]) + f32(out[i]) * f32(mask[i / p.c]));
}
