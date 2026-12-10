
//Defines:
//TILE_SIZE - workgroup size (power of two), same as pass 1

__kernel void transformerSpatialRMSNormReduce(
  __global float* input,       // N, numPartials
  __global float* output,      // N, 1
  int nSize,
  int numPartials,
  int tilesPerGroup
) {
  const int lid = get_local_id(0);
  const int n = get_group_id(1);
  if(n >= nSize) return;

  const int groupIdx = get_group_id(0);
  const int chunkStart = groupIdx * TILE_SIZE * tilesPerGroup;

  float acc = 0.0f;
  for(int t = 0; t < tilesPerGroup; t++) {
    int idx = chunkStart + t * TILE_SIZE + lid;
    if(idx < numPartials) {
      acc += input[n * numPartials + idx];
    }
  }

  __local float partials[TILE_SIZE];
  partials[lid] = acc;
  for(int span = TILE_SIZE / 2; span > 0; span /= 2) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid < span)
      partials[lid] += partials[lid + span];
  }

  if(lid == 0) {
    int numWorkgroups = get_num_groups(0);
    output[n * numWorkgroups + groupIdx] = partials[0];
  }
}
