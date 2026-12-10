// Scales one query's scores and turns them into a softmax over the keys on the board; zero
// for a query off the board. `softmax_row` in transformer.rs. Scores are
// `[n][head][query][key]`; a workgroup of 256 threads per query. The scaled scores are
// computed again rather than stored, so that fp16 buffers do not round them.
struct Params { seq: u32, batch: u32, scale_bits: u32, heads: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> scores: array<T>;
@group(0) @binding(2) var<storage, read> mask: array<T>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>,
        @builtin(num_workgroups) nw: vec3<u32>) {
    let r = w.x + w.y * nw.x;
    let t = l.x;
    // The whole workgroup takes the same branches, so the barriers stay uniform.
    if (r >= p.batch * p.heads * p.seq) { return; }
    let base = r * p.seq;
    let mbase = r / (p.heads * p.seq) * p.seq;
    if (f32(mask[mbase + r % p.seq]) == 0.0) {
        for (var k = t; k < p.seq; k += 256u) { scores[base + k] = T(0.0); }
        return;
    }
    let scale = bitcast<f32>(p.scale_bits);
    var mx = -1e30;
    for (var k = t; k < p.seq; k += 256u) {
        if (f32(mask[mbase + k]) != 0.0) { mx = max(mx, f32(scores[base + k]) * scale); }
    }
    mx = workgroup_reduce(mx, t, true);
    var sum = 0.0;
    for (var k = t; k < p.seq; k += 256u) {
        if (f32(mask[mbase + k]) != 0.0) { sum = sum + exp(f32(scores[base + k]) * scale - mx); }
    }
    let inv = 1.0 / workgroup_reduce(sum, t, false);
    for (var k = t; k < p.seq; k += 256u) {
        var e = 0.0;
        if (f32(mask[mbase + k]) != 0.0) { e = exp(f32(scores[base + k]) * scale - mx); }
        scores[base + k] = T(e * inv);
    }
}
