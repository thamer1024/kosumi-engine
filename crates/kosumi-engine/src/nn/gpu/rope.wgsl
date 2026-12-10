// Rotates each pair of channels of each head by its position's angle. KataGo's `applyRoPE`
// in `TransformerAttentionBlock::apply`.
struct Params { total: u32, heads: u32, head_dim: u32, seq: u32, kv_heads: u32, learnable: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> data: array<T>;
@group(0) @binding(2) var<storage, read> cos_table: array<T>;
@group(0) @binding(3) var<storage, read> sin_table: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.total) { return; }
    let pairs = p.head_dim / 2u;
    let pair = i % pairs;
    let h = (i / pairs) % p.heads;
    let row = i / (pairs * p.heads);
    let xy = row % p.seq;
    var t = pair * p.seq + xy;
    if (p.learnable != 0u) {
        let kvh = h * p.kv_heads / p.heads;
        t = (kvh * pairs + pair) * p.seq + xy;
    }
    let c = f32(cos_table[t]);
    let s = f32(sin_table[t]);
    let j = row * p.heads * p.head_dim + h * p.head_dim + 2u * pair;
    let x0 = f32(data[j]);
    let x1 = f32(data[j + 1u]);
    data[j] = T(x0 * c - x1 * s);
    data[j + 1u] = T(x0 * s + x1 * c);
}
