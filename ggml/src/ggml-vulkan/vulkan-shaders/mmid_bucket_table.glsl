const uint BUCKET_MAX_PAIRS = 256u; // 32 tokens x 8 routed experts
const uint BUCKET_LANES = 64u;
const uint BUCKET_SLOTS_PER_TOKEN = 8u;

struct BucketTile {
    int expert;
    uint first;
    uint count;
};

struct BucketTable {
    uint total_tiles;
    BucketTile tiles[BUCKET_MAX_PAIRS];
    uint pairs[BUCKET_MAX_PAIRS];
};

uint pair_slot(uint pair)  { return pair % BUCKET_SLOTS_PER_TOKEN; }
uint pair_token(uint pair) { return pair / BUCKET_SLOTS_PER_TOKEN; }
