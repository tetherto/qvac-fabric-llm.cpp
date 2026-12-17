#pragma once

#include "mtmd-helper-common.h"

#include <chrono>
#include <future>
#include <utility>

// One decoder per request. Only the DAC runs concurrently with generation. The
// calling thread retains the GGML state, delivers PCM and handles recovery.
class mtmd_qwen3tts_stream {
public:
    mtmd_qwen3tts_stream(mtmd_context * ctx, mtmd_gen_state * state, mtmd_qwen3tts_dac_fn predict)
        : ctx(ctx), state(state), predict(std::move(predict)) {}

    // The worker captures this stream. Keep its address stable and join it
    // before destroying the request-local state on cancellation.
    ~mtmd_qwen3tts_stream() {
        if (pending.valid()) {
            pending.wait();
        }
    }

    size_t chunk_frames() const {
        // First packet contains 160 ms at 24 kHz. Then build up a playback buffer.
        if (!predict || chunks.size() >= 3) {
            return 8;
        }
        return chunks.size() == 2 ? 4 : 2;
    }

    bool push(std::vector<int32_t> & codes, std::vector<float> & output) {
        if (!poll(true, output)) {
            return false;
        }
        if (!predict) {
            return native(codes, output, true);
        }

        chunks.push_back(codes);
        try {
            std::vector<float> features;
            if (!mtmd_qwen3tts_decode_features(ctx, state, codes, features)) {
                return recover(output, "feature extraction failed");
            }
            // Deliver the first packet immediately. Never queue a second prediction
            // against a history buffer still in use by a previous packet.
            if (chunks.size() == 1) {
                return finish(predict(features, history, pcm, error), output);
            }
            pending = std::async(std::launch::async, [this, features = std::move(features)] {
                return predict(features, history, pcm, error);
            });
            return true;
        } catch (const std::exception & e) {
            return recover(output, e.what());
        }
    }

    bool poll(bool wait, std::vector<float> & output) {
        if (!pending.valid() || (!wait && pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready)) {
            return true;
        }
        try {
            return finish(pending.get(), output);
        } catch (const std::exception & e) {
            return recover(output, e.what());
        }
    }

private:
    bool finish(bool ok, std::vector<float> & output) {
        if (!ok || pcm.size() != chunks.back().size() / MTMD_QWEN3TTS_N_CODEBOOKS * 1920) {
            return recover(output, error.empty() ? "invalid PCM length" : error.c_str());
        }
        mtmd_qwen3tts_set_decoder_used(ctx, true);
        output.insert(output.end(), pcm.begin(), pcm.end());
        return true;
    }

    bool native(std::vector<int32_t> & codes, std::vector<float> & output, bool deliver) {
        auto input = mtmd_gen_inp_default(ctx);
        input.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        input.codes = codes.data();
        input.n_codes = codes.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(ctx, state, &input, &out) != 0) {
            return false;
        }
        if (deliver) {
            output.insert(output.end(), out.audio, out.audio + out.n_samples);
        }
        return true;
    }

    bool recover(std::vector<float> & output, const char * reason) {
        LOG_WRN("%s: Core ML waveform decoder failed (%s), resuming with GGML\n", __func__, reason);
        mtmd_qwen3tts_set_decoder_used(ctx, false);
        predict = {};
        // The split graph has no native DAC history. Replay the saved codes with
        // the same chunk boundaries, keeping the predictor RNG and skipping PCM
        // already delivered. The failed chunk is always the last saved chunk.
        mtmd_gen_state_reset(state);
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (!native(chunks[i], output, i + 1 == chunks.size())) {
                return false;
            }
        }
        chunks.clear();
        return true;
    }

    mtmd_context * ctx;
    mtmd_gen_state * state;
    mtmd_qwen3tts_dac_fn predict;
    std::vector<std::vector<int32_t>> chunks;
    std::vector<float> history;
    std::vector<float> pcm;
    std::string error;
    std::future<bool> pending;
};
