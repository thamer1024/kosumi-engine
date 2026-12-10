// SwiGLU: SiLU(a) × gate. KataGo `TransformerFFNBlock`.
struct Params { total: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> a: array<T>;
@group(0) @binding(2) var<storage, read> gate: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.total) { return; }
    let x = f32(a[i]);
    a[i] = T(x / (1.0 + exp(-x)) * f32(gate[i]));
}
