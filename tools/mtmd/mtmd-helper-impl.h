#pragma once

#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// mono pcm at rate resampled to target as torchaudio.functional.resample does, see mtmd_helper_init_opt::audio_resample_sinc
std::vector<float> mtmd_helper_resample_sinc(const std::vector<float> & pcm, int32_t rate, int32_t target);

// Drain complete frames in codec batches. Only advance past a batch after it decodes.
template <typename Decode>
bool mtmd_helper_fish_dac_decode(mtmd_gen_audio_type type, size_t n_frames, size_t & n_decoded,
                               bool stream, bool flush, Decode decode) {
    const size_t chunk_frames = type == MTMD_GEN_AUDIO_TYPE_DRAMA3 && n_decoded == 0 ? 1 : 7;
    if (!flush && (!stream || n_frames - n_decoded < chunk_frames)) {
        return true;
    }
    while (n_decoded < n_frames) {
        const size_t n = std::min(n_frames - n_decoded, (size_t) 64);
        if (!decode(n_decoded, n)) {
            return false;
        }
        n_decoded += n;
    }
    return true;
}

// internal mtmd-helper entry points that test-mtmd-impl calls directly
// kept free of LOG_* macros so it can be included next to mtmd-internal.h
// NOT part of the public mtmd-helper.h API

// mtmd_helper_bitmap_init_from_buf() with the model's audio sample rate passed in (< 0: no audio encoder), so that test-mtmd-impl can run the decoders without loading a model
mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_buf_impl(const mtmd_context * ctx, int audio_sample_rate,
                                                                 const unsigned char * buf, size_t len, bool placeholder,
                                                                 mtmd_helper_init_opt opt);
