#!/bin/bash
# usage: gpu-run -n 1 --timeout <s> -- gpu-hold.sh   (started on the second node over ssh by the head's weekly.sh)
# Keeps this node's gpu-lock lease for a run driven from the other node of the pair. gpu-lock grants a lease to the
# user (an ACL entry on the device node), so the rpc-server and vLLM rank 1 that the head later starts here over ssh
# can use the GPU while this holder lives. Prints "held <lease> GPU <index>" once the lease is granted, then blocks
# until its stdin closes: the head feeds it through its ssh connection until its weekly.sh ends (finished, failed or
# killed), so the lease never outlives the run. HOLD_MAX (default 14 h) bounds it in any case.
echo "held ${GPU_RUN_LEASE:-none} GPU ${GPU_RUN_GPUS:-?} ${CUDA_VISIBLE_DEVICES:-} on $(hostname) since $(date)"
timeout ${HOLD_MAX:-50400} cat > /dev/null
echo "released on $(hostname) $(date)"
