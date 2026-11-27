// gradient of get_rows: each dst row gathers the grad rows that point to it,
// this avoids the atomics that a scatter would need
//
// grad: [ne0, n_idx, ne2, ne3], row_idx: [n_idx, ne2, ne3], dst: [ne0, ne1, ne2, ne3] (contiguous)
// dst[:, r, i2, i3] = sum of grad[:, i, i2, i3] over every i with row_idx[i, i2, i3] == r

struct Params {
    ne: u32,

    offset_grad: u32,
    offset_idx: u32,
    offset_dst: u32,

    n_idx: u32, // number of indices per batch, equal to the rows of grad

    stride_grad_0: u32,
    stride_grad_1: u32,
    stride_grad_2: u32,
    stride_grad_3: u32,

    stride_idx_0: u32,
    stride_idx_1: u32,
    stride_idx_2: u32,

    ne0: u32,
    ne1: u32,
    ne2: u32,
};

@group(0) @binding(0)
var<storage, read_write> grad: array<f32>;

@group(0) @binding(1)
var<storage, read_write> row_idx: array<i32>;

@group(0) @binding(2)
var<storage, read_write> dst: array<f32>;

@group(0) @binding(3)
var<uniform> params: Params;

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups)       num_wg: vec3<u32>) {
    let idx = gid.x + (num_wg.x * u32(WG_SIZE)) * gid.y;
    if (idx >= params.ne) {
        return;
    }

    var i = idx;
    let col = i % params.ne0;
    i = i / params.ne0;
    let row = i % params.ne1;
    i = i / params.ne1;
    let i2 = i % params.ne2;
    let i3 = i / params.ne2;

    let idx_base  = params.offset_idx + i2 * params.stride_idx_1 + i3 * params.stride_idx_2;
    let grad_base = params.offset_grad + col * params.stride_grad_0 + i2 * params.stride_grad_2 +
                    i3 * params.stride_grad_3;

    var sum = 0.0f;
    for (var k: u32 = 0; k < params.n_idx; k++) {
        if (u32(row_idx[idx_base + k * params.stride_idx_0]) == row) {
            sum += grad[grad_base + k * params.stride_grad_1];
        }
    }

    dst[params.offset_dst + idx] = sum;
}
