#include "mtmd-helper.h"
#include "mtmd-cohere.h"
#include "mtmd-subcontext.h"

#include <nlohmann/json.hpp>
#include <utf8proc.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using json = nlohmann::json;
constexpr const char * metaspace = "\xe2\x96\x81";

struct codepoint {
    utf8proc_int32_t value;
    std::string bytes;
};

std::vector<codepoint> codepoints(const std::string & text) {
    std::vector<codepoint> result;
    for (size_t offset = 0; offset < text.size();) {
        utf8proc_int32_t value;
        const auto size = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset),
                                           text.size() - offset, &value);
        if (size < 0) {
            throw std::runtime_error("invalid UTF-8 in transcript");
        }
        result.push_back({value, text.substr(offset, size)});
        offset += size;
    }
    return result;
}

std::string normalize(const std::string & text, utf8proc_option_t options) {
    utf8proc_uint8_t * bytes = nullptr;
    const auto size = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(text.data()), text.size(), &bytes, options);
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owned(bytes, std::free);
    if (size < 0) {
        throw std::runtime_error(utf8proc_errmsg(size));
    }
    return std::string(reinterpret_cast<const char *>(bytes), size);
}

bool is_space(utf8proc_int32_t c) {
    const auto category = utf8proc_category(c);
    return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 ||
           (category >= UTF8PROC_CATEGORY_ZS && category <= UTF8PROC_CATEGORY_ZP);
}

bool is_digit(utf8proc_int32_t c) {
    const auto category = utf8proc_category(c);
    return category == UTF8PROC_CATEGORY_ND || category == UTF8PROC_CATEGORY_NO;
}

std::string alignable_text(const std::string & text) {
    const auto folded = normalize(text, static_cast<utf8proc_option_t>(
        UTF8PROC_STABLE | UTF8PROC_COMPAT | UTF8PROC_COMPOSE | UTF8PROC_CASEFOLD));
    const auto chars = codepoints(folded);
    std::string result;
    bool space = false;
    for (size_t i = 0; i < chars.size(); ++i) {
        const auto c = chars[i].value;
        const auto category = utf8proc_category(c);
        if (is_space(c)) {
            space = !result.empty();
            continue;
        }
        const bool is_decimal = (c == '.' || c == 0x66b) && i > 0 && i + 1 < chars.size() &&
            is_digit(chars[i - 1].value) && is_digit(chars[i + 1].value);
        if (!is_decimal && (category >= UTF8PROC_CATEGORY_PC || category == UTF8PROC_CATEGORY_CN)) {
            continue;
        }
        if (space) {
            result += ' ';
            space = false;
        }
        result += is_decimal ? "." : chars[i].bytes;
    }
    return result;
}

class alignment_tokenizer {
public:
    explicit alignment_tokenizer(const char * path) {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("cannot open alignment tokenizer");
        }
        const auto model = json::parse(file).at("model");
        if (model.at("type") != "BPE" || !model.value("byte_fallback", false)) {
            throw std::runtime_error("expected the Cohere alignment BPE tokenizer");
        }
        vocab = model.at("vocab").get<decltype(vocab)>();
        blank = vocab.at(metaspace);
        if (blank < 1 || std::any_of(vocab.begin(), vocab.end(), [&](const auto & entry) {
                return entry.second < 0 || entry.second > blank;
            })) {
            throw std::runtime_error("expected the final class to be the alignment blank");
        }
        size_t rank = 0;
        for (const auto & pair : model.at("merges")) {
            const std::string key = pair.is_array() ?
                pair.at(0).get<std::string>() + ' ' + pair.at(1).get<std::string>() : pair.get<std::string>();
            merges.emplace(key, rank++);
        }
    }

    size_t classes() const {
        return static_cast<size_t>(blank) + 1;
    }

    std::vector<int32_t> encode_word(const std::string & word) const {
        const auto text = alignable_text(word);
        if (text.empty()) {
            return {};
        }
        std::vector<std::string> symbols = {metaspace};
        for (const auto & c : codepoints(text)) {
            symbols.push_back(c.value == ' ' ? metaspace : c.bytes);
        }
        while (symbols.size() > 1) {
            size_t best_rank = std::numeric_limits<size_t>::max();
            size_t best = symbols.size();
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto merge = merges.find(symbols[i] + ' ' + symbols[i + 1]);
                if (merge != merges.end() && merge->second < best_rank) {
                    best_rank = merge->second;
                    best = i;
                }
            }
            if (best == symbols.size()) {
                break;
            }
            symbols[best] += symbols[best + 1];
            symbols.erase(symbols.begin() + best + 1);
        }

        std::vector<int32_t> labels;
        for (const auto & symbol : symbols) {
            const auto id = vocab.find(symbol);
            if (id != vocab.end()) {
                if (id->second != blank) {
                    labels.push_back(id->second);
                }
                continue;
            }
            for (const unsigned char byte : symbol) {
                char piece[7];
                std::snprintf(piece, sizeof(piece), "<0x%02X>", static_cast<unsigned>(byte));
                labels.push_back(vocab.at(piece));
            }
        }
        return labels;
    }

private:
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, size_t> merges;
    int32_t blank;
};

bool has_cjk_script(const std::string & text) {
    size_t letters = 0;
    size_t cjk = 0;
    for (const auto & cp : codepoints(text)) {
        const auto category = utf8proc_category(cp.value);
        if (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) {
            ++letters;
            const auto c = cp.value;
            cjk += (c >= 0x3040 && c <= 0x30ff) || (c >= 0x31f0 && c <= 0x31ff) ||
                   (c >= 0x3400 && c <= 0x9fff) || (c >= 0xf900 && c <= 0xfaff) ||
                   (c >= 0xff66 && c <= 0xff9f) || (c >= 0x20000 && c <= 0x2fa1f);
        }
    }
    return cjk > letters / 2;
}

std::string token_piece(const llama_vocab * vocab, llama_token token) {
    std::string piece(64, '\0');
    int count = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
    if (count < 0) {
        piece.resize(-count);
        count = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
    }
    if (count < 0) {
        throw std::runtime_error("cannot decode tokenizer piece");
    }
    piece.resize(count);
    return piece;
}

bool complete_piece(const std::string & piece) {
    const auto * bytes = reinterpret_cast<const utf8proc_uint8_t *>(piece.data());
    for (size_t offset = 0; offset < piece.size();) {
        const auto remaining = piece.size() - offset;
        if (remaining < static_cast<size_t>(utf8proc_utf8class[bytes[offset]])) {
            return false;
        }
        utf8proc_int32_t cp;
        const auto length = utf8proc_iterate(bytes + offset, remaining, &cp);
        if (length < 0) {
            throw std::runtime_error("invalid UTF-8 in decoder tokens");
        }
        offset += length;
    }
    return true;
}

std::vector<std::string> split_words(const llama_vocab * vocab, const std::string & text, const std::string & language) {
    const auto normalized = normalize(text, static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPAT | UTF8PROC_COMPOSE));
    std::vector<std::string> words;
    if (language == "ja" || language == "zh" || (language == "auto" && has_cjk_script(text))) {
        int n = llama_tokenize(vocab, normalized.c_str(), normalized.size(), nullptr, 0, false, false);
        if (n == 0) {
            return words;
        }
        std::vector<llama_token> tokens(-n);
        n = llama_tokenize(vocab, normalized.c_str(), normalized.size(), tokens.data(), tokens.size(), false, false);
        if (n < 0) {
            throw std::runtime_error("cannot tokenize transcript");
        }
        std::string piece;
        for (int i = 0; i < n; ++i) {
            piece += token_piece(vocab, tokens[i]);
            if (!complete_piece(piece)) {
                continue;
            }
            const size_t start = piece.find_first_not_of(' ');
            if (start != std::string::npos) {
                words.push_back(piece.substr(start));
            }
            piece.clear();
        }
        if (!piece.empty()) {
            throw std::runtime_error("incomplete UTF-8 in decoder tokens");
        }
        return words;
    }

    std::string word;
    for (const auto & cp : codepoints(normalized)) {
        if (is_space(cp.value)) {
            if (!word.empty()) {
                words.push_back(std::move(word));
                word.clear();
            }
        } else {
            word += cp.bytes;
        }
    }
    if (!word.empty()) {
        words.push_back(std::move(word));
    }
    return words;
}

json align(const alignment_tokenizer & tokenizer, const llama_vocab * vocab, const std::string & text,
           const std::string & language, const mtmd_audio_alignment_view * views, size_t n_views, int64_t offset) {
    if (views[0].ctc_classes != tokenizer.classes()) {
        throw std::runtime_error("alignment tokenizer and projector have different vocabularies");
    }
    std::vector<std::string> words;
    std::vector<int32_t> labels;
    std::vector<size_t> sizes;
    for (const auto & word : split_words(vocab, text, language)) {
        const auto ids = tokenizer.encode_word(word);
        if (!ids.empty()) {
            words.push_back(word);
            sizes.push_back(ids.size());
            labels.insert(labels.end(), ids.begin(), ids.end());
        }
    }

    json result = json::array();
    if (words.empty()) {
        return result;
    }
    std::vector<mtmd_audio_word_span> ctc(words.size()), refined(words.size());
    const auto status = mtmd_audio_alignment_decode_chunks(views, n_views, labels.data(), labels.size(),
                                                           sizes.data(), sizes.size(), ctc.data(), refined.data());
    if (status < 0) {
        throw std::runtime_error("cannot align the transcript to the audio");
    }
    for (size_t i = 0; i < words.size(); ++i) {
        result.push_back({{"text", words[i]}, {"start", (refined[i].start_frame + offset) / 100.0},
                          {"end", (refined[i].end_frame + offset) / 100.0},
                          {"ctc_start", (ctc[i].start_frame + offset) / 100.0},
                          {"ctc_end", (ctc[i].end_frame + offset) / 100.0}, {"refined", status == 1}});
    }
    return result;
}

std::string transcribe(llama_context * ctx, const llama_vocab * vocab) {
    const std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_init_greedy(), llama_sampler_free);
    std::string text;
    for (int i = 0; i < 512; ++i) {
        auto token = llama_sampler_sample(sampler.get(), ctx, -1);
        if (llama_vocab_is_eog(vocab, token)) {
            return text;
        }
        text += token_piece(vocab, token);
        if (llama_decode(ctx, llama_batch_get_one(&token, 1)) != 0) {
            throw std::runtime_error("transcription decoder failed");
        }
    }
    throw std::runtime_error("transcription decoder reached the token limit");
}

struct transcription_chunks {
    std::vector<const mtmd_input_chunk *> audio;
    const mtmd_input_chunk * prompt = nullptr;
};

transcription_chunks collect_chunks(const mtmd_input_chunks * chunks) {
    transcription_chunks result;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks, i);
        switch (mtmd_input_chunk_get_type(chunk)) {
            case MTMD_INPUT_CHUNK_TYPE_AUDIO: result.audio.push_back(chunk); break;
            case MTMD_INPUT_CHUNK_TYPE_TEXT: result.prompt = chunk; break;
            default: break;
        }
    }
    if (result.audio.empty() || !result.prompt) {
        throw std::runtime_error("expected audio and decoder prompt");
    }
    return result;
}

using alignment_ptr = std::unique_ptr<mtmd_audio_alignment, decltype(&mtmd_audio_alignment_free)>;

alignment_ptr encode_alignment(mtmd_context * audio, const mtmd_input_chunk * chunk, bool output_embeddings) {
    alignment_ptr encoded(mtmd_audio_alignment_encode(audio, chunk, output_embeddings), mtmd_audio_alignment_free);
    if (!encoded) {
        throw std::runtime_error("cannot run alignment heads. Reconvert the projector with alignment support.");
    }
    return encoded;
}

json align_transcript(mtmd_context * audio, const transcription_chunks & chunks, const alignment_tokenizer & tokenizer,
                      const llama_vocab * vocab, const std::string & text, const std::string & language) {
    constexpr size_t max_logit_bytes = 256 * 1024 * 1024;
    size_t remaining_frames = max_logit_bytes / sizeof(float) / tokenizer.classes();
    for (const auto * chunk : chunks.audio) {
        const size_t frames = mtmd_input_chunk_get_n_tokens(chunk);
        if (frames > remaining_frames) {
            throw std::runtime_error("forced alignment exceeds the 256 MiB CTC logit budget; split the audio and reference");
        }
        remaining_frames -= frames;
    }

    std::vector<alignment_ptr> encodings;
    std::vector<mtmd_audio_alignment_view> views;
    for (const auto * chunk : chunks.audio) {
        encodings.push_back(encode_alignment(audio, chunk, false));
        const auto view = mtmd_audio_alignment_get_view(encodings.back().get());
        if (view.ctc_classes != tokenizer.classes() || view.ctc_frames != mtmd_input_chunk_get_n_tokens(chunk)) {
            throw std::runtime_error("unexpected Cohere alignment dimensions");
        }
        views.push_back(view);
    }
    const auto words = align(tokenizer, vocab, text, language, views.data(), views.size(), 0);
    return json::array({{{"text", text}, {"words", words}}});
}

void eval_transcription_prompt(mtmd_context * audio, llama_context * ctx, const mtmd_input_chunk * chunk,
                               const mtmd_input_chunk * prompt, int32_t n_batch) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_pos past = 0;
    if (mtmd_helper_decode_image_chunk(audio, ctx, chunk, mtmd_get_output_embd(audio),
                                      0, 0, n_batch, &past, nullptr, nullptr) != 0 ||
        mtmd_helper_eval_chunk_single(audio, ctx, prompt, past, 0, n_batch, true, &past) != 0) {
        throw std::runtime_error("cannot evaluate transcription prompt");
    }
}

json transcribe_and_align(mtmd_context * audio, llama_model * model, const transcription_chunks & chunks,
                          const alignment_tokenizer & tokenizer, const std::string & language) {
    auto params = llama_context_default_params();
    params.n_ctx = 1024;
    params.n_batch = params.n_ubatch = 512;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx) {
        throw std::runtime_error("cannot initialize transcription decoder");
    }
    const auto * vocab = llama_model_get_vocab(model);
    json result = json::array();
    int64_t offset = 0;
    for (const auto * chunk : chunks.audio) {
        const auto encoded = encode_alignment(audio, chunk, true);
        const auto view = mtmd_audio_alignment_get_view(encoded.get());
        eval_transcription_prompt(audio, ctx.get(), chunk, chunks.prompt, params.n_batch);
        const auto text = transcribe(ctx.get(), vocab);
        result.push_back({{"text", text}, {"words", align(tokenizer, vocab, text, language, &view, 1, offset)}});
        offset += view.mel_frames;
    }
    return result;
}

}

namespace {

std::string available_devices() {
    std::string names;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        names += names.empty() ? "" : ", ";
        names += ggml_backend_dev_name(ggml_backend_dev_get(i));
    }
    return names.empty() ? "none" : names;
}

ggml_backend_dev_t select_shared_device(const mtmd_cohere_file_params & request) {
    if (!request.use_gpu) {
        return nullptr;
    }
    if (!mtmd_cohere_names_device(request)) {
        return mtmd_select_device(true, nullptr);
    }
    const auto device = ggml_backend_dev_by_name(request.device);
    if (!device) {
        throw std::invalid_argument(std::string("unknown device ") + request.device + ", available: " + available_devices());
    }
    return device;
}

void require_encoder_on_named_device(const mtmd_cohere_file_params & request, ggml_backend_dev_t device,
                                     const mtmd_context * encoder) {
    if (mtmd_cohere_left_named_device(request, device, mtmd_get_backend_device(encoder))) {
        throw std::runtime_error(std::string("the Cohere encoder does not fit on ") + request.device);
    }
}

json run_file(const mtmd_cohere_file_params & request, const char * coreml_ffn_cache) {
    if (!request.decoder || !*request.decoder || !request.encoder || !*request.encoder ||
        !request.tokenizer || !*request.tokenizer || !request.audio || !*request.audio) {
        throw std::invalid_argument("decoder, encoder, tokenizer and audio paths are required");
    }
    const std::string language = request.language ? request.language : "auto";
    if (language != "auto" && (language.size() != 2 || language.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos)) {
        throw std::invalid_argument("expected a two-letter language code or auto");
    }
    const std::string mode = request.clean ? "clean" : "verbatim";
    const bool forced = request.reference_text != nullptr;
    const auto device = select_shared_device(request);
    ggml_backend_dev_t decoder_devices[] = {device, nullptr};
    const alignment_tokenizer tokenizer(request.tokenizer);
    auto model_params = llama_model_default_params();
    model_params.vocab_only = forced;
    if (!request.use_gpu) {
        model_params.n_gpu_layers = 0;
    }
    if (!request.use_gpu || device) {
        model_params.devices = decoder_devices;
    }
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(request.decoder, model_params), llama_model_free);
    if (!mtmd_is_cohere_transcribe(model.get())) {
        throw std::runtime_error("expected a Cohere decoder GGUF");
    }

    auto params = mtmd_context_params_default();
    params.use_gpu = request.use_gpu;
    params.device = device;
    params.backend_device = device ? ggml_backend_dev_name(device) : nullptr;
    params.warmup = false;
    params.coreml_ffn_cache = coreml_ffn_cache;
    const mtmd::context_ptr audio(mtmd_init_from_file(request.encoder, model.get(), params));
    if (!audio) {
        throw std::runtime_error("cannot load the Cohere encoder");
    }
    require_encoder_on_named_device(request, device, audio.get());
    const auto media = mtmd_helper_bitmap_init_from_file(audio.get(), request.audio, false, mtmd_helper_init_opt_default());
    const mtmd::bitmap_ptr bitmap(media.bitmap);
    const mtmd_helper::video_ptr video(media.video_ctx);
    if (!bitmap || video || !mtmd_bitmap_is_audio(bitmap.get())) {
        throw std::runtime_error("cannot load audio");
    }

    const auto prompt = std::string(mtmd_default_marker()) + "<|startofcontext|><|startoftranscript|><|pnc|><|" +
        mode + "|><|" + (language == "auto" ? "unklang" : language) + "|>";
    const mtmd_input_text input{prompt.c_str(), prompt.size(), !forced, true};
    const auto * bitmap_raw = bitmap.get();
    const mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize(audio.get(), chunks.ptr.get(), &input, &bitmap_raw, 1) != 0) {
        throw std::runtime_error("cannot prepare audio chunks");
    }

    const auto parsed = collect_chunks(chunks.ptr.get());
    if (forced) {
        return align_transcript(audio.get(), parsed, tokenizer, llama_model_get_vocab(model.get()),
                                request.reference_text, language);
    }
    return transcribe_and_align(audio.get(), model.get(), parsed, tokenizer, language);
}

}

int32_t mtmd_cohere_run_file_with_coreml(const mtmd_cohere_file_params * request, const char * cache, char ** output) {
    if (!output) {
        return 1;
    }
    *output = nullptr;
    try {
        if (!request) {
            throw std::invalid_argument("Cohere options are required");
        }
        if (cache && *cache && !request->use_gpu) {
            throw std::invalid_argument("Cohere Core ML FFN requires Metal");
        }
        const auto json = run_file(*request, cache).dump();
        *output = new char[json.size() + 1];
        std::memcpy(*output, json.c_str(), json.size() + 1);
        return 0;
    } catch (const std::exception & error) {
        try {
            const size_t size = std::strlen(error.what()) + 1;
            *output = new char[size];
            std::memcpy(*output, error.what(), size);
        } catch (...) {
        }
        return 1;
    }
}

int32_t mtmd_cohere_run_file(const mtmd_cohere_file_params * request, char ** output) {
    return mtmd_cohere_run_file_with_coreml(request, nullptr, output);
}

void mtmd_cohere_free_string(char * output) {
    delete[] output;
}
