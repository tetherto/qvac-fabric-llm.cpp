#ifdef SMALL_K
// One full subgroup tiles consecutive (row, superblock) pairs, 16 lanes per pair.
layout(constant_id = 3) const uint ROW_BLOCKS = 1;
const uint ROW_LANES = ROW_BLOCKS * 16;
const uint PASSES = NUM_ROWS * ROW_LANES / BLOCK_SIZE;
shared FLOAT_TYPE staged[NUM_COLS][PASSES > 1 ? NUM_ROWS * ROW_LANES : 1];

void main() {
    const uint first = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);
    if (first >= p.stride_d) {
        return;
    }
    const uint rows = min(NUM_ROWS, p.stride_d - first);
    const uint tid = gl_LocalInvocationID.x;
    uint a, b, d;
    get_offsets(a, b, d);
    [[unroll]] for (uint pass = 0; pass < PASSES; ++pass) {
        const uint lane = pass * BLOCK_SIZE + tid;
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            temp[j][0] = FLOAT_TYPE(0);
        }
        // Clamp reads in the last tile: all lanes must reach the Q6 scale-cache barrier.
        small_k_dot(a, b, first + min(lane / ROW_LANES, rows - 1), ROW_BLOCKS, (lane / 16) % ROW_BLOCKS);
        if (PASSES > 1) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                staged[j][lane] = temp[j][0];
            }
        }
    }
    if (PASSES > 1) {
        barrier();
    }
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        const FLOAT_TYPE value = temp[j][0];
        [[unroll]] for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint src = r * ROW_LANES + (tid % ROW_LANES);
            // Restore the baseline lane vector, including its zero suffix, before subgroupAdd.
            const FLOAT_TYPE x = PASSES == 1 ? subgroupShuffle(value, src) : staged[j][src];
            temp[j][r] = tid < ROW_LANES ? x : FLOAT_TYPE(0);
        }
    }
    reduce_result(temp, d, first, rows, tid);
}
#endif
