#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include "ggml-backend.h"

#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    void visit_tensor(ggml_tensor * tensor) override {
        tensors.insert(tensor);
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}

// llama_memory_hybrid_idx derives from llama_memory_hybrid
static const llama_memory_recurrent * llama_memory_get_recurrent(const llama_memory_t mem) {
    if (const auto * hybrid = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        return hybrid->get_mem_recr();
    }
    if (const auto * hybrid_iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(mem)) {
        return hybrid_iswa->get_mem_recr();
    }
    return dynamic_cast<const llama_memory_recurrent *>(mem);
}

bool llama_memory_gdn_deferred(const llama_memory_t mem) {
    const llama_memory_recurrent * recr = llama_memory_get_recurrent(mem);
    return recr != nullptr && recr->gdn_deferred;
}

bool llama_memory_rs_replay(const llama_memory_t mem) {
    const llama_memory_recurrent * recr = llama_memory_get_recurrent(mem);
    return recr != nullptr && recr->rs_replay;
}

bool llama_memory_rs_snapshots(const llama_memory_t mem) {
    const llama_memory_recurrent * recr = llama_memory_get_recurrent(mem);
    return recr != nullptr && recr->n_rs_seq > 0 && !recr->rs_replay && !recr->gdn_deferred;
}

// appends whole blocks of a tensor of the given type to values, as F32
static void llama_memory_append_f32(ggml_type type, const std::vector<uint8_t> & raw, std::vector<float> & values) {
    const size_t  type_size = ggml_type_size(type);
    const int64_t n_values  = (int64_t) (raw.size() / type_size) * ggml_blck_size(type);
    const size_t  base      = values.size();

    values.resize(base + n_values);
    if (type == GGML_TYPE_F32) {
        memcpy(values.data() + base, raw.data(), raw.size());
    } else {
        ggml_get_type_traits(type)->to_float(raw.data(), values.data() + base, n_values);
    }
}

// keeps the bytes a state write emits itself apart from the tensor rows it copies, which it decodes to F32
struct llama_memory_state_split_writer : public llama_io_write_i {
    std::vector<uint8_t> & meta;
    std::vector<float>   & values;
    size_t size = 0;

    llama_memory_state_split_writer(std::vector<uint8_t> & meta, std::vector<float> & values) : meta(meta), values(values) {}

    void write(const void * src, size_t n) override {
        meta.insert(meta.end(), (const uint8_t *) src, (const uint8_t *) src + n);
        size += n;
    }

    void write_f32(const float * src, size_t n) override {
        if (n % sizeof(float) != 0) {
            throw std::runtime_error("F32 rows whose size is not a multiple of 4 bytes");
        }
        values.insert(values.end(), src, src + n/sizeof(float));
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        const size_t type_size = ggml_type_size(tensor->type);
        if (offset % type_size != 0 || n % type_size != 0) {
            throw std::runtime_error("tensor rows that split a block");
        }
        if (tensor->type != GGML_TYPE_F32 && ggml_get_type_traits(tensor->type)->to_float == nullptr) {
            throw std::runtime_error(std::string("tensor type without an F32 conversion: ") + ggml_type_name(tensor->type));
        }

        std::vector<uint8_t> raw(n);
        ggml_backend_tensor_get(tensor, raw.data(), offset, n);
        llama_memory_append_f32(tensor->type, raw, values);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

bool llama_memory_seq_state_split(const llama_memory_t mem, llama_seq_id seq_id, llama_state_seq_flags flags,
        std::vector<uint8_t> & meta, std::vector<float> & values) {
    meta.clear();
    values.clear();
    if (mem == nullptr) {
        return false;
    }

    llama_memory_state_split_writer writer(meta, values);
    try {
        mem->state_write(writer, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return false;
    }

    return true;
}
