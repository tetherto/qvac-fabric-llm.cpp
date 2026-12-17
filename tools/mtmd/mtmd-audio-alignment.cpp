#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <vector>

namespace {

constexpr float no_path = -std::numeric_limits<float>::infinity();
constexpr int64_t mel_per_ctc_frame = 8;
constexpr size_t max_trace_bytes = 64 * 1024 * 1024;

struct ctc_frame {
    const float * logits;
    int64_t start;
    int64_t end;
};

size_t ctc_split(size_t frames, int32_t blank, const int32_t * labels, size_t n_labels) {
    if (n_labels > frames * 2 || n_labels > (max_trace_bytes - 1) / 2) {
        return 0;
    }
    size_t needed = n_labels;
    for (size_t i = 0; i < n_labels; ++i) {
        if (labels[i] < 0 || labels[i] >= blank) {
            return 0;
        }
        needed += i > 0 && labels[i] == labels[i - 1];
    }
    const size_t split = needed > frames ? 2 : 1;
    const size_t states = n_labels * 2 + 1;
    if (frames > max_trace_bytes / states / split || needed > frames * split) {
        return 0;
    }
    return split;
}

bool align_ctc(const std::vector<ctc_frame> & frames, size_t split, int32_t blank,
               const int32_t * labels, size_t n_labels, const size_t * word_sizes, size_t n_words,
               mtmd_audio_word_span * words) {
    const size_t steps = frames.size() * split;
    const size_t states = n_labels * 2 + 1;
    std::vector<int32_t> ids(states, blank);
    std::vector<bool> can_skip(states);
    for (size_t i = 0; i < n_labels; ++i) {
        ids[2 * i + 1] = labels[i];
        can_skip[2 * i + 1] = i > 0 && labels[i] != labels[i - 1];
    }
    std::vector<float> prev(states, no_path), next(states);
    std::vector<uint8_t> trace(steps * states);
    prev[0] = 0;
    for (size_t frame = 0; frame < steps; ++frame) {
        const float * row = frames[frame / split].logits;
        for (size_t state = 0; state < states; ++state) {
            uint8_t step = 0;
            float best = prev[state];
            if (state > 0 && prev[state - 1] > best) {
                step = 1;
                best = prev[state - 1];
            }
            if (can_skip[state] && prev[state - 2] > best) {
                step = 2;
                best = prev[state - 2];
            }
            next[state] = best + row[ids[state]];
            trace[frame * states + state] = step;
        }
        prev.swap(next);
    }
    size_t state = prev[states - 2] > prev[states - 1] ? states - 2 : states - 1;
    if (!std::isfinite(prev[state])) {
        return false;
    }

    const auto stride = mel_per_ctc_frame / static_cast<int64_t>(split);
    std::vector<mtmd_audio_word_span> spans(n_labels, {-1, -1});
    for (size_t frame = steps; frame-- > 0;) {
        if (state % 2 == 1) {
            auto & span = spans[state / 2];
            const auto & source = frames[frame / split];
            const auto start = source.start + static_cast<int64_t>(frame % split) * stride;
            span.start_frame = std::min(start, source.end);
            if (span.end_frame < 0) {
                span.end_frame = std::min(start + stride, source.end);
            }
        }
        state -= trace[frame * states + state];
    }
    size_t label = 0;
    for (size_t word = 0; word < n_words; ++word) {
        words[word].start_frame = spans[label].start_frame;
        label += word_sizes[word];
        words[word].end_frame = spans[label - 1].end_frame;
        if (words[word].start_frame < 0 || words[word].start_frame >= words[word].end_frame) {
            return false;
        }
    }
    return true;
}

bool refine_boundaries(const float * logits, int64_t frames, const mtmd_audio_word_span * ctc,
                       size_t n_words, mtmd_audio_word_span * refined) {
    constexpr int64_t window = 48;
    constexpr int64_t min_duration = 6;
    constexpr double penalty = 0.05;
    struct search_window {
        int64_t start;
        std::vector<int64_t> back;
    };
    std::vector<search_window> trace;
    trace.reserve(n_words * 2);
    std::vector<double> previous;
    for (size_t boundary = 0; boundary < n_words * 2; ++boundary) {
        const bool is_end = boundary % 2 == 1;
        const auto & word = ctc[boundary / 2];
        const int64_t anchor = is_end ? word.end_frame : word.start_frame;
        const int64_t start = std::max<int64_t>(0, anchor - window);
        const int64_t end = std::min(frames, anchor + window);
        std::vector<double> current(end - start + 1, no_path);
        std::vector<int64_t> back(current.size(), -1);

        int64_t best = -1;
        size_t next = 0;
        for (int64_t t = start; t <= end; ++t) {
            if (boundary > 0) {
                const int64_t limit = t - (is_end ? min_duration : 0) - trace.back().start;
                while (next < previous.size() && static_cast<int64_t>(next) <= limit) {
                    if (std::isfinite(previous[next]) && (best < 0 || previous[next] >= previous[best])) {
                        best = static_cast<int64_t>(next);
                    }
                    ++next;
                }
                if (best < 0) {
                    continue;
                }
            }
            const float logit = logits[2 * std::min(t, frames - 1) + is_end];
            const float log_sigmoid = std::min(logit, 0.0f) - std::log1p(std::exp(-std::abs(logit)));
            const auto index = t - start;
            current[index] = log_sigmoid - penalty * std::abs(t - anchor) + (best < 0 ? 0.0 : previous[best]);
            back[index] = best;
        }
        trace.push_back({start, std::move(back)});
        previous = std::move(current);
    }
    const auto best = std::max_element(previous.begin(), previous.end());
    if (!std::isfinite(*best)) {
        return false;
    }
    int64_t index = best - previous.begin();
    for (size_t boundary = trace.size(); boundary-- > 0;) {
        const auto & row = trace[boundary];
        const int64_t frame = row.start + index;
        auto & word = refined[boundary / 2];
        if (boundary % 2 == 1) {
            word.end_frame = frame;
        } else {
            word.start_frame = frame;
        }
        index = row.back[index];
    }
    return true;
}

}

int32_t mtmd_audio_alignment_decode(mtmd_audio_alignment_view view,
                                    const int32_t * labels, size_t n_labels,
                                    const size_t * word_label_counts, size_t n_words,
                                    mtmd_audio_word_span * out_ctc, mtmd_audio_word_span * out_refined) {
    return mtmd_audio_alignment_decode_chunks(&view, 1, labels, n_labels, word_label_counts, n_words,
                                               out_ctc, out_refined);
}

int32_t mtmd_audio_alignment_decode_chunks(const mtmd_audio_alignment_view * chunks, size_t n_chunks,
                                           const int32_t * labels, size_t n_labels,
                                           const size_t * word_label_counts, size_t n_words,
                                           mtmd_audio_word_span * out_ctc, mtmd_audio_word_span * out_refined) {
    if (!chunks || n_chunks == 0 || !labels || !word_label_counts || !out_ctc || !out_refined ||
            out_ctc == out_refined || n_words == 0 || n_words > n_labels) {
        return -1;
    }
    const size_t classes = chunks[0].ctc_classes;
    if (classes < 2 || classes > INT32_MAX) {
        return -1;
    }
    size_t n_frames = 0;
    size_t mel_frames = 0;
    for (size_t i = 0; i < n_chunks; ++i) {
        const auto & chunk = chunks[i];
        if (!chunk.ctc || !chunk.boundaries || chunk.ctc_classes != classes ||
                chunk.mel_frames == 0 || chunk.mel_frames > INT32_MAX - mel_frames ||
                chunk.ctc_frames != (chunk.mel_frames + mel_per_ctc_frame - 1) / mel_per_ctc_frame ||
                chunk.ctc_frames > SIZE_MAX / classes) {
            return -1;
        }
        n_frames += chunk.ctc_frames;
        mel_frames += chunk.mel_frames;
    }
    const auto blank = static_cast<int32_t>(classes - 1);
    const size_t split = ctc_split(n_frames, blank, labels, n_labels);
    if (split == 0) {
        return -1;
    }
    size_t remaining = n_labels;
    for (size_t i = 0; i < n_words; ++i) {
        if (word_label_counts[i] == 0 || word_label_counts[i] > remaining) {
            return -1;
        }
        remaining -= word_label_counts[i];
    }
    try {
        if (remaining != 0) {
            return -1;
        }
        std::vector<ctc_frame> frames;
        frames.reserve(n_frames);
        std::vector<float> boundaries;
        if (n_chunks > 1) {
            boundaries.reserve(mel_frames * 2);
        }
        int64_t offset = 0;
        for (size_t i = 0; i < n_chunks; ++i) {
            const auto & chunk = chunks[i];
            const int64_t next_offset = offset + chunk.mel_frames;
            for (size_t j = 0; j < chunk.ctc_frames; ++j) {
                const int64_t start = offset + static_cast<int64_t>(j) * mel_per_ctc_frame;
                frames.push_back({chunk.ctc + j * classes, start, std::min(start + mel_per_ctc_frame, next_offset)});
            }
            if (n_chunks > 1) {
                boundaries.insert(boundaries.end(), chunk.boundaries, chunk.boundaries + chunk.mel_frames * 2);
            }
            offset = next_offset;
        }
        if (!align_ctc(frames, split, blank, labels, n_labels, word_label_counts, n_words, out_ctc)) {
            return -1;
        }
        const float * boundary_logits = n_chunks == 1 ? chunks[0].boundaries : boundaries.data();
        if (refine_boundaries(boundary_logits, static_cast<int64_t>(mel_frames), out_ctc, n_words, out_refined)) {
            return 1;
        }
        std::copy_n(out_ctc, n_words, out_refined);
        return 0;
    } catch (const std::exception &) {
        return -1;
    }
}
