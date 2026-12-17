#!/usr/bin/env bash
# Pinned to classification-ggml/test/integration/models.manifest.json at 407dfdf5b2.
set -euo pipefail

destination="$RUNNER_TEMP/vision-checkpoints"
mkdir -p "$destination"

checkpoint() {
    local variable=$1 key="qvac_models_compiled/ggml/$2" sha=$3
    local file="$destination/${key##*/}"
    if [[ "$mode" == public ]]; then
        timeout 300 "$registry/node_modules/.bin/qvac-registry" download "$key" s3 \
            --output "$file" --timeout 240000
    else
        aws s3 cp "s3://${MODEL_S3_BUCKET:?}/$key" "$file" --only-show-errors
    fi
    printf '%s  %s\n' "$sha" "$file" | shasum -a 256 -c
    printf '%s=%s\n' "$variable" "$file" >> "$GITHUB_ENV"
}

mode=${1:?expected public or full}
case "$mode" in
    public)
        registry="$RUNNER_TEMP/vision-registry"
        npm install --prefix "$registry" --ignore-scripts --no-audit --no-fund @qvac/registry-client@0.8.0
        required=public
        ;;
    full) required=1 ;;
    *) echo "Expected public or full" >&2; exit 1 ;;
esac

checkpoint QVAC_MEGALOC_F16_MODEL_PATH \
    megaloc/2026-10-20/megaloc-f16.gguf \
    f2519f42a826bb82f5d3bd6360e6017fb156ad3cb25f71d73163df01d26c6636
checkpoint QVAC_MEGALOC_MIXED_MODEL_PATH \
    megaloc/2026-10-20/megaloc-mixed.gguf \
    c1215bca09ed783f34e66ab372b0b02e75213733bea8105764557b58f2082575
checkpoint QVAC_RTMDET_MODEL_PATH \
    rtmdet-ins-m/2026-12-09/rtmdet-ins-m-coco-f16.gguf \
    e43d60bc551ab4036cc89dbfa1a6bbfdbc6523dab2f29d2e0ea713f9381c5a35

# These three checkpoints are only available in the SDK bucket.
if [[ "$mode" == full ]]; then
    checkpoint QVAC_BRIDGEDEPTH_MODEL_PATH \
        bridgedepth/2026-11-03/bridgedepth-vits-f32.gguf \
        8a8e0774d0ccff8a787f01636b1ebfea41d4f9421494d1388765d04d1c32877d
    checkpoint QVAC_CLEANPOSE_REAL275_MODEL_PATH \
        cleanpose/2026-12-02/cleanpose-real275-f16.gguf \
        596f95636d967f4c82049fcce693ca3f600e694e2f16747c8df0784494155d7b
    checkpoint QVAC_CLEANPOSE_HOUSECAT6D_MODEL_PATH \
        cleanpose/2026-12-02/cleanpose-housecat6d-f16.gguf \
        92a7e78055adf8b1a8bbadfecf7d50ac45015135bf1081f7df175bf7da7de936
fi
printf 'QVAC_VISION_REQUIRE_CHECKPOINTS=%s\n' "$required" >> "$GITHUB_ENV"
