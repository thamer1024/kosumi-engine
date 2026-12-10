// RMSNorm over the channels of each position, a workgroup of 256 threads per position. Mode
// 0: weight only, KataGo `TransformerRMSNormLayer`; mode 1: gamma, beta and the activation,
// `RMSNormLayer`; mode 2: as 1 with one scale over every channel of every position on the
// board (spatial). Zero off the board.
struct Params { c: u32, rows: u32, area: u32, mode: u32, epsilon_bits: u32, act: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<T>;
@group(0) @binding(2) var<storage, read> gamma: array<T>;
@group(0) @binding(3) var<storage, read> beta: array<T>;
@group(0) @binding(4) var<storage, read> mask: array<T>;
@group(0) @binding(5) var<storage, read_write> output: array<T>;

// KataGo `RMSNormLayer::applyActivation`.
fn tip_activate(v: f32, kind: u32) -> f32 {
    switch kind {
        case 1u: { return max(v, 0.0); }
        case 2u: {
            var sp = v;
            if (v < 20.0) { sp = log(1.0 + exp(v)); }
            return v * tanh(sp);
        }
        case 3u: { return v / (1.0 + exp(-v)); }
        default: { return v; }
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>,
        @builtin(num_workgroups) nw: vec3<u32>) {
    let r = w.x + w.y * nw.x;
    let t = l.x;
    // The whole workgroup takes the same branches, so the barriers stay uniform.
    if (r >= p.rows) { return; }
    let base = r * p.c;
    if (f32(mask[r]) == 0.0) {
        for (var ch = t; ch < p.c; ch += 256u) { output[base + ch] = T(0.0); }
        return;
    }
    let eps = bitcast<f32>(p.epsilon_bits);
    var sum_sq = 0.0;
    var count = f32(p.c);
    if (p.mode == 2u) {
        let n = r / p.area;
        for (var j = t; j < p.area * p.c; j += 256u) {
            let pos = n * p.area + j / p.c;
            if (f32(mask[pos]) != 0.0) {
                let v = f32(input[pos * p.c + j % p.c]);
                sum_sq = sum_sq + v * v;
            }
        }
        var on = 0.0;
        for (var pos = t; pos < p.area; pos += 256u) {
            if (f32(mask[n * p.area + pos]) != 0.0) { on = on + 1.0; }
        }
        count = workgroup_reduce(on, t, false) * f32(p.c);
    } else {
        for (var ch = t; ch < p.c; ch += 256u) {
            let v = f32(input[base + ch]);
            sum_sq = sum_sq + v * v;
        }
    }
    sum_sq = workgroup_reduce(sum_sq, t, false);
    let rms = 1.0 / sqrt(sum_sq / count + eps);
    for (var ch = t; ch < p.c; ch += 256u) {
        let v = f32(input[base + ch]) * rms * f32(gamma[ch]);
        if (p.mode == 0u) {
            output[base + ch] = T(v);
        } else {
            output[base + ch] = T(tip_activate(v + f32(beta[ch]), p.act));
        }
    }
}
