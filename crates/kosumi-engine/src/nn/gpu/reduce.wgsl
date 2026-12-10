// The sum or the max over a workgroup of 256 threads, given to every thread. Every thread
// of the workgroup must call it.
var<workgroup> partial: array<f32, 256>;

fn workgroup_reduce(v: f32, t: u32, is_max: bool) -> f32 {
    partial[t] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s / 2u) {
        if (t < s) {
            if (is_max) {
                partial[t] = max(partial[t], partial[t + s]);
            } else {
                partial[t] = partial[t] + partial[t + s];
            }
        }
        workgroupBarrier();
    }
    let r = partial[0];
    workgroupBarrier();
    return r;
}
