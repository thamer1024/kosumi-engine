// KataGo's activations, as `activate` in compute.rs: 0 identity, 1 ReLU, 2 Mish, 3 SiLU, 12 Mish after scale 8.
fn activate(x: f32, kind: u32) -> f32 {
    switch kind {
        case 1u: { return max(x, 0.0); }
        case 2u: { return x * tanh(log(1.0 + exp(min(x, 20.0))) + (max(x, 20.0) - 20.0)); }
        case 3u: { return x / (exp(-x) + 1.0); }
        case 12u: { let y = 8.0 * x; return y * tanh(log(1.0 + exp(min(y, 20.0))) + (max(y, 20.0) - 20.0)) / 8.0; }
        default: { return x; }
    }
}
