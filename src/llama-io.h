#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ggml_tensor;

// rows of pitch bytes from offset, the last one touching only last_row_bytes, must lie inside a tensor of nbytes
bool llama_io_packed_range_ok(size_t nbytes, size_t pitch, size_t offset, size_t rows, size_t last_row_bytes);

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    // offset is physical; size is serialized bytes. Nonzero packed_row excludes each row's trailing padding.
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size, size_t packed_row = 0) = 0;

    // F32 tensor rows computed on the host; writers that only keep bytes treat them as write()
    virtual void write_f32(const float * src, size_t size) { write(src, size); }

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);

protected:
    void get_tensor_data(const ggml_tensor * tensor, void * dst, size_t offset, size_t size, size_t packed_row);

private:
    std::vector<uint8_t> row_buffer;
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    // qvac: upstream b9341 redesigned the read interface: `read(size)` exposes a
    // pointer into the underlying buffer for zero-copy paths, while `read_to`
    // copies into caller-owned memory.
    virtual const uint8_t * read(size_t size) = 0;
    virtual void            read_to(void * dst, size_t size) = 0;

    // qvac: kv-cache + recurrent-memory serialization paths still call
    // `io.read(dst, size)` everywhere; route to read_to to avoid churn.
    void read(void * dst, size_t size) { read_to(dst, size); }

    // qvac: kv-cache/memory state-deserialization callers still rely on the
    // tensor convenience that upstream b9341 dropped. The base implements it on
    // top of read(); the host/device readers (added upstream after b9341)
    // override it to batch the backend copies, so it must stay virtual.
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size, size_t packed_row = 0);

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);

protected:
    void set_tensor_data(ggml_tensor * tensor, const void * src, size_t offset, size_t size, size_t packed_row);

private:
    std::vector<uint8_t> row_buffer;
};
