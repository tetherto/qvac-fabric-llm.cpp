#include "llama-io.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>
#include <vector>

bool llama_io_packed_range_ok(size_t nbytes, size_t pitch, size_t offset, size_t rows, size_t last_row_bytes) {
    if (rows == 0) {
        return offset <= nbytes;
    }
    return last_row_bytes <= pitch && offset <= nbytes && rows - 1 <= (nbytes - offset) / (pitch ? pitch : 1) &&
           offset + (rows - 1) * pitch + last_row_bytes <= nbytes;
}

void llama_io_write_i::write_string(const std::string & str) {
    uint32_t str_size = str.size();

    write(&str_size,  sizeof(str_size));
    write(str.data(), str_size);
}

void llama_io_write_i::get_tensor_data(const ggml_tensor * tensor, void * dst, size_t offset, size_t size, size_t packed_row) {
    if (!packed_row) {
        ggml_backend_tensor_get(tensor, dst, offset, size);
        return;
    }

    const size_t pitch = tensor->nb[1];
    const size_t rows  = size / packed_row;
    GGML_ASSERT(llama_io_packed_range_ok(ggml_nbytes(tensor), pitch, offset, rows, packed_row));
    const uint8_t * src;
    if (ggml_backend_buffer_is_host(tensor->buffer)) {
        src = static_cast<const uint8_t *>(tensor->data) + offset;
    } else {
        row_buffer.resize(rows * pitch);
        ggml_backend_tensor_get(tensor, row_buffer.data(), offset, row_buffer.size());
        src = row_buffer.data();
    }
    for (size_t i = 0; i < rows; ++i) {
        memcpy(static_cast<uint8_t *>(dst) + i*packed_row, src + i*pitch, packed_row);
    }
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t str_size;
    read_to(&str_size, sizeof(str_size));

    std::vector<char> buf(str_size);
    read_to(buf.data(), str_size);

    str.assign(buf.data(), str_size);
}

// qvac: convenience wrapper that consumes `size` bytes from the stream and
// writes them into `tensor` at the given byte offset via the ggml backend.
void llama_io_read_i::read_tensor(ggml_tensor * tensor, size_t offset, size_t size, size_t packed_row) {
    set_tensor_data(tensor, read(size), offset, size, packed_row);
}

void llama_io_read_i::set_tensor_data(ggml_tensor * tensor, const void * src, size_t offset, size_t size, size_t packed_row) {
    if (!packed_row) {
        ggml_backend_tensor_set(tensor, src, offset, size);
        return;
    }

    const size_t pitch = tensor->nb[1];
    const size_t rows  = size / packed_row;
    GGML_ASSERT(llama_io_packed_range_ok(ggml_nbytes(tensor), pitch, offset, rows, pitch));
    const bool host = ggml_backend_buffer_is_host(tensor->buffer);
    uint8_t * dst;
    if (host) {
        dst = static_cast<uint8_t *>(tensor->data) + offset;
    } else {
        row_buffer.resize(rows * pitch);
        dst = row_buffer.data();
    }
    for (size_t i = 0; i < rows; ++i) {
        memcpy(dst + i*pitch, static_cast<const uint8_t *>(src) + i*packed_row, packed_row);
        memset(dst + i*pitch + packed_row, 0, pitch - packed_row);
    }
    if (!host) {
        ggml_backend_tensor_set(tensor, dst, offset, row_buffer.size());
    }
}
