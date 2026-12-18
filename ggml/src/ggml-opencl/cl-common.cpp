#include "cl-common.h"
#include "ops.h"

#include <fstream>
#include <chrono>
#include <mutex>

#ifdef GGML_OPENCL_KERNEL_CACHE
#include <cstdlib>
#include <filesystem>
#endif

std::string read_file(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) {
        return "";
    }
    std::string text;
    ifs.seekg(0, std::ios::end);
    text.resize(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    ifs.read(&text[0], text.size());
    return text;
}

#ifdef GGML_OPENCL_KERNEL_CACHE
namespace {

std::string ggml_opencl_kernel_cache_dir() {
    const char * env_disable = std::getenv("GGML_OPENCL_KERNEL_CACHE");
    if (env_disable && env_disable[0] == '0' && env_disable[1] == '\0') {
        return {};
    }
    const char * override_dir = std::getenv("GGML_OPENCL_CACHE_DIR");
    if (override_dir && override_dir[0]) {
        return std::string(override_dir);
    }
    return {};
}

void ggml_opencl_cache_save_program_binary(const std::string & path, const std::vector<unsigned char> & bin) {
    try {
        namespace fs = std::filesystem;
        fs::path p(path);
        fs::create_directories(p.parent_path());
        const std::string tmp = path + ".tmp";
        std::ofstream ofs(tmp, std::ios::binary);
        if (!ofs) {
            return;
        }
        ofs.write((const char *) bin.data(), (std::streamsize) bin.size());
        ofs.close();
        fs::rename(tmp, path);
    } catch (const std::exception & e) {
        GGML_LOG_WARN("ggml_opencl: failed to save kernel cache to %s: %s\n", path.c_str(), e.what());
    } catch (...) {
        GGML_LOG_WARN("ggml_opencl: failed to save kernel cache to %s\n", path.c_str());
    }
}

bool ggml_opencl_cache_read_file(const std::string & path, std::vector<unsigned char> & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        return false;
    }
    ifs.seekg(0);
    out.resize((size_t) sz);
    ifs.read((char *) out.data(), (std::streamsize) out.size());
    return (bool) ifs;
}

} // namespace
#endif // GGML_OPENCL_KERNEL_CACHE

// fatal=false returns NULL on compile failure instead of aborting; used for
// optional FA variants that may exhaust the Adreno compiler at large DK.
// when the compiler returns CL_OUT_OF_HOST_MEMORY/CL_OUT_OF_RESOURCES (seen with DK>=256/512)
// for FA programs, do clFinish the queue to free up resources, then rebuild (up to 3x)
// if retry_queue is provided
cl_program build_program_from_source_ex(cl_context ctx, cl_device_id dev, const char* program_buffer, const std::string &compile_opts, bool fatal, const char *tag, cl_command_queue retry_queue) {
    if (tag) { GGML_LOG_INFO("ggml_opencl: compiling %s\n", tag); }
#ifdef GGML_OPENCL_KERNEL_CACHE
    std::string cache_dir = ggml_opencl_kernel_cache_dir();
    std::string cache_path;
    if (!cache_dir.empty()) {
        std::string key_material;
        key_material.append(GGML_OPENCL_CACHE_VERSION);
        key_material.push_back('\0');
        key_material.append(compile_opts);
        key_material.push_back('\0');

        auto append_device_info = [&](cl_device_info param) {
            size_t length = 0;
            CL_CHECK(clGetDeviceInfo(dev, param, 0, NULL, &length));
            if (length > 0) {
                size_t offset = key_material.size();
                // length includes the null terminator \0, we don't need an extra push_back call here
                key_material.resize(offset + length);
                CL_CHECK(clGetDeviceInfo(dev, param, length, &key_material[offset], NULL));
            } else {
                key_material.push_back('\0');
            }
        };
        append_device_info(CL_DEVICE_NAME);
        append_device_info(CL_DRIVER_VERSION);

        key_material.append(program_buffer, program_buffer + strlen(program_buffer));

        const std::string hex = cl_program_cache_sha256_hex(key_material.data(), key_material.size());
        cache_path = cache_dir + "/" + hex + ".oclbin";

        std::vector<unsigned char> cached_bin;
        if (ggml_opencl_cache_read_file(cache_path, cached_bin) && !cached_bin.empty()) {
            cl_int      err_bin  = CL_SUCCESS;
            cl_int      bin_stat = CL_SUCCESS;
            const unsigned char * bp = cached_bin.data();
            size_t        sz         = cached_bin.size();
            cl_program p_cache       = clCreateProgramWithBinary(ctx, 1, &dev, &sz, &bp, &bin_stat, &err_bin);
            if (p_cache && err_bin == CL_SUCCESS && bin_stat == CL_SUCCESS) {
                cl_int err_build = clBuildProgram(p_cache, 1, &dev, compile_opts.c_str(), NULL, NULL);
                if (err_build == CL_SUCCESS) {
                    static std::once_flag cache_log_once;
                    std::call_once(cache_log_once, [&]() {
                        GGML_LOG_INFO("ggml_opencl: using on-disk kernel cache under %s\n", cache_dir.c_str());
                    });
                    return p_cache;
                }
            }
            if (p_cache) {
                clReleaseProgram(p_cache);
            }
        }
    }
#endif // GGML_OPENCL_KERNEL_CACHE

    cl_program p;
    char *program_log;
    size_t program_size;
    size_t log_size;
    int err;

    program_size = strlen(program_buffer);

    const int max_attempts = retry_queue ? 3 : 1;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        p = clCreateProgramWithSource(ctx, 1, (const char**)&program_buffer, &program_size, &err);
        if(err < 0) {
            GGML_LOG_ERROR("OpenCL error creating program");
            if (fatal) exit(1);
            return NULL;
        }

        err = clBuildProgram(p, 0, NULL, compile_opts.c_str(), NULL, NULL);
        if (err == CL_SUCCESS) {
#ifdef GGML_OPENCL_KERNEL_CACHE
            if (!cache_dir.empty() && !cache_path.empty()) {
                cl_uint num_devices = 0;
                if (clGetProgramInfo(p, CL_PROGRAM_NUM_DEVICES, sizeof(num_devices), &num_devices, NULL) == CL_SUCCESS &&
                    num_devices > 0) {
                    std::vector<size_t> bin_sizes(num_devices);
                    clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, num_devices * sizeof(size_t), bin_sizes.data(), NULL);
                    std::vector<cl_device_id> pdevs(num_devices);
                    clGetProgramInfo(p, CL_PROGRAM_DEVICES, num_devices * sizeof(cl_device_id), pdevs.data(), NULL);
                    cl_uint idx = 0;
                    for (; idx < num_devices; ++idx) {
                        if (pdevs[idx] == dev) {
                            break;
                        }
                    }
                    if (idx >= num_devices) {
                        idx = 0;
                    }
                    const size_t bin_size = bin_sizes[idx];
                    if (bin_size > 0) {
                        std::vector<std::vector<unsigned char>> bins_storage(num_devices);
                        std::vector<unsigned char *> ptrs(num_devices);
                        for (cl_uint i = 0; i < num_devices; i++) {
                            bins_storage[i].resize(bin_sizes[i]);
                            ptrs[i] = bins_storage[i].data();
                        }
                        clGetProgramInfo(p, CL_PROGRAM_BINARIES, num_devices * sizeof(unsigned char *), ptrs.data(), NULL);
                        ggml_opencl_cache_save_program_binary(cache_path, bins_storage[idx]);
                    }
                }
            }
#endif
            return p;
        }

        const bool transient = (err == CL_OUT_OF_HOST_MEMORY || err == CL_OUT_OF_RESOURCES);
        if (retry_queue && transient && attempt + 1 < max_attempts) {
            clReleaseProgram(p);
            GGML_LOG_WARN("ggml_opencl: transient compile failure (err=%d)%s%s - clFinish + retry (%d/%d)\n",
                err, tag ? " building " : "", tag ? tag : "", attempt + 2, max_attempts);
            clFinish(retry_queue);  // drain in-flight ops holding driver host-heap
            continue;
        }

        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        program_log = (char*) malloc(log_size + 1);
        program_log[log_size] = '\0';
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, log_size + 1, program_log, NULL);
        GGML_LOG_ERROR("ggml_opencl: kernel compile error (err=%d)%s%s:\n\n%s\n", err, tag ? " building " : "", tag ? tag : "", program_log);
        free(program_log);
        clReleaseProgram(p);
        if (fatal) {
            exit(1);
        }
        return nullptr;
    }
    return NULL;
}

cl_program build_program_from_source(ggml_backend_opencl_context * backend_ctx, const char* program_buffer, const std::string &compile_opts, bool fatal) {
    cl_context   ctx = backend_ctx->context;
    cl_device_id dev = backend_ctx->device;

    // Try the on-disk binary cache first. Falls through silently on miss or
    // any failure; never blocks the build path. Disabled cache => nullptr.
    cl_program p_cached = cl_program_cache_try_load(
        backend_ctx->program_cache, ctx, dev, program_buffer, compile_opts);
    if (p_cached != nullptr) {
        return p_cached;
    }

    cl_program p = build_program_from_source_ex(ctx, dev, program_buffer, compile_opts, fatal);

    // Best-effort save of the freshly-built binary (no-op if cache disabled).
    if (p != nullptr) {
        cl_program_cache_try_save(backend_ctx->program_cache, p, dev, program_buffer, compile_opts);
    }
    return p;
}

cl_program build_program_from_binary(cl_context ctx, cl_device_id dev, const char* program_buffer, const std::string &compile_opts, size_t bin_size) {
    cl_program p;
    char *program_log;
    size_t log_size;
    int err;

    p = clCreateProgramWithBinary(ctx, 1, &dev, &bin_size, (const unsigned char**)&program_buffer, NULL, &err);
    if(err < 0) {
        GGML_LOG_ERROR("OpenCL error creating program from binary");
        exit(1);
    }

    err = clBuildProgram(p, 0, NULL, compile_opts.c_str(), NULL, NULL);
    if(err < 0) {
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        program_log = (char*) malloc(log_size + 1);
        program_log[log_size] = '\0';
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, log_size + 1, program_log, NULL);
        GGML_LOG_ERROR("ggml_opencl: kernel compile error:\n\n%s\n", program_log);
        free(program_log);
        exit(1);
    }

    return p;
}

bool use_adreno_bin_kernels(ggml_backend_opencl_context * backend_ctx) {
#ifndef GGML_OPENCL_USE_ADRENO_BIN_KERNELS
    GGML_UNUSED(backend_ctx);
    return false;
#else
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        return false;
    }
    return backend_ctx->adreno_use_bin_kernels;
#endif // GGML_OPENCL_USE_ADRENO_BIN_KERNELS
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
#define GGML_OPENCL_TRANSPOSE_TILE 32
#define GGML_OPENCL_TRANSPOSE_TILE_ROWS 8

static void transpose_launch_dims(cl_int ldi, cl_int ldo, size_t global[3], size_t local[3]) {
    local[0]  = GGML_OPENCL_TRANSPOSE_TILE;
    local[1]  = GGML_OPENCL_TRANSPOSE_TILE_ROWS;
    local[2]  = 1;
    global[0] = (size_t) CEIL_DIV(ldi, GGML_OPENCL_TRANSPOSE_TILE) * GGML_OPENCL_TRANSPOSE_TILE;
    global[1] = (size_t) CEIL_DIV(ldo, GGML_OPENCL_TRANSPOSE_TILE) * GGML_OPENCL_TRANSPOSE_TILE_ROWS;
    global[2] = 1;
}

static void transpose_2d(
    ggml_backend_opencl_context * backend_ctx,
    cl_kernel kernel,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking
) {
    ggml_cl_buffer & trans = backend_ctx->prealloc_transpose;
    trans.allocate(backend_ctx->context, size);

    cl_event evt;

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &src));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &trans.buffer));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_int), &stride));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_int), &rows));

    size_t local_size[3], global_size[3];
    transpose_launch_dims(stride, rows, global_size, local_size);
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL,
        global_size, local_size, 0, NULL, NULL));

    if (blocking) {
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, trans.buffer, dst, 0, 0, size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
    } else {
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, trans.buffer, dst, 0, 0, size, 0, NULL, NULL));
    }
}

void transpose_2d_as_8b(
    ggml_backend_opencl_context * backend_ctx,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking
) {
    transpose_2d(backend_ctx, backend_ctx->mul_mat.kernel_transpose_8_buf,
        src, dst, size, stride, rows, blocking);
}

void transpose_2d_as_16b(
    ggml_backend_opencl_context * backend_ctx,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking
) {
    transpose_2d(backend_ctx, backend_ctx->mul_mat.kernel_transpose_16_buf,
        src, dst, size, stride, rows, blocking);
}

void transpose_2d_as_32b(
    ggml_backend_opencl_context * backend_ctx,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking
) {
    transpose_2d(backend_ctx, backend_ctx->mul_mat.kernel_transpose_32_buf,
        src, dst, size, stride, rows, blocking);
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

std::vector<ggml_backend_device> g_ggml_backend_opencl_devices;
std::vector<std::unique_ptr<ggml_backend_opencl_device_context>> g_ggml_backend_opencl_dev_ctxs;

// Synchronizes the 'backend_ctx's device with others so that commands
// enqueued to it won't start until commands in the other devices have
// completed.
void sync_with_other_backends(ggml_backend_opencl_context * backend_ctx) {
    if (g_ggml_backend_opencl_devices.size() < 2) {
        return; // No other devices to synchronize with.
    }

    std::vector<cl_event> events;
    events.reserve(g_ggml_backend_opencl_devices.size());

    for (ggml_backend_device & backend_dev : g_ggml_backend_opencl_devices) {
        ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) backend_dev.context;
        auto * other_backend_ctx = dev_ctx->backend_ctx;

        if (backend_ctx != other_backend_ctx) {
            cl_event ev;
            CL_CHECK(clEnqueueMarkerWithWaitList(other_backend_ctx->queue, 0, nullptr, &ev));
            CL_CHECK(clFlush(other_backend_ctx->queue));
            events.push_back(ev);
        }
    }

    CL_CHECK(clEnqueueBarrierWithWaitList(backend_ctx->queue, events.size(), events.data(), nullptr));
    for (auto ev : events) {
        CL_CHECK(clReleaseEvent(ev));
    }
}

void sync_with_other_backends(ggml_backend_t backend) {
    auto * backend_ctx = static_cast<ggml_backend_opencl_context *>(backend->context);
    sync_with_other_backends(backend_ctx);
}

// look up or create a pooled image1d_buffer over a KV-cache view.
cl_mem ggml_cl_img_pool_get_or_create(
    ggml_backend_opencl_context * backend_ctx,
    std::map<ggml_backend_opencl_context::ImagePoolKey,
             ggml_backend_opencl_context::ImagePoolEntry> & pool,
    cl_mem data_device,
    cl_ulong offset0,
    size_t required_bytes,
    cl_channel_type channel_data_type
) {
    ggml_backend_opencl_context::ImagePoolKey key{(uintptr_t)data_device, (uint64_t)offset0};
    auto it = pool.find(key);
    if (it != pool.end()
        && it->second.k_bytes >= required_bytes
        && it->second.channel_data_type == channel_data_type
        && it->second.image != nullptr) {
        return it->second.image;
    }

    // need to create or recreate and release any stale entry first.
    if (it != pool.end()) {
        if (it->second.image)      { CL_CHECK(clReleaseMemObject(it->second.image)); }
        if (it->second.sub_buffer) {CL_CHECK(clReleaseMemObject(it->second.sub_buffer)); }
        pool.erase(it);
    }

    cl_int status = CL_SUCCESS;
    cl_buffer_region region = {};
    region.origin = (size_t)offset0;
    region.size   = required_bytes;
    cl_mem sub = clCreateSubBuffer(data_device, 0,
                                   CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    if (status != CL_SUCCESS) {
        return nullptr;
    }

    const size_t pixel_size = (channel_data_type == CL_HALF_FLOAT) ? 8 : 16;
    cl_image_format fmt = {CL_RGBA, channel_data_type};
    cl_image_desc   desc = {};
    desc.image_type   = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width  = required_bytes / pixel_size;
    desc.buffer       = sub;
    cl_mem img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY,
                               &fmt, &desc, NULL, &status);
    if (status != CL_SUCCESS) {
        CL_CHECK(clReleaseMemObject(sub));
        return nullptr;
    }

    ggml_backend_opencl_context::ImagePoolEntry entry;
    entry.sub_buffer = sub;
    entry.image      = img;
    entry.k_bytes    = required_bytes;
    entry.channel_data_type = channel_data_type;
    pool[key] = entry;
    return img;
}

bool use_adreno_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    int64_t threshold_ne0 = 512;
    int64_t threshold_ne1 = 512;
    if (!backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0) &&
         backend_ctx->adreno_cl_compiler_version.type != DX) {
        threshold_ne0 = 128;
        threshold_ne1 = 128;
    }
    // K floor 256 on X2E: the gemma-4 E2B/E4B MTP drafters' weights are all K = 256.
    // Default on for X2E, GGML_OPENCL_K_FLOOR_256=0/1 forces it.
    static const char * k_floor_256_env = getenv("GGML_OPENCL_K_FLOOR_256");
    const bool k_floor_256 = k_floor_256_env ? atoi(k_floor_256_env) != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
    if (k_floor_256 && threshold_ne0 > 256) {
        threshold_ne0 = 256;
    }
    bool threashold_ok = tensor->ne[0] >= threshold_ne0 && tensor->ne[1] >= threshold_ne1 &&
            tensor->ne[2] == 1 && tensor->ne[3] == 1;

    // the transposed layout needs K % 32 == 0 and M % 4 == 0
    if (tensor->ne[0] % 32 != 0 || tensor->ne[1] % 4 != 0) {
        return false;
    }

    // The noshuffle layout packs 2 rows per 32-bit texel and the GEMV reads it at an
    // ne1/2 texel stride with an exact-cover dispatch, so it is only addressable when
    // ne1 is a multiple of 64; an unaligned ne1 truncates the stride and the weight is
    // read misaligned. That is a property of the layout, not of one quant -- q4_K, q5_K
    // and q8_0 read the same packing as q6_K. The bound is 64, not 128: a q8_0 attention
    // weight of ne1 = 2880 is a multiple of 64 but not 128 and is correct.
    switch (tensor->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return threashold_ok && tensor->ne[1] % 64 == 0;
        default:
            break;
    }
    return threashold_ok;
}

bool adreno_e17_compiler_quirks(const ggml_backend_opencl_context *backend_ctx) {
    if (!backend_ctx || backend_ctx->gpu_family != GPU_FAMILY::ADRENO ||
        backend_ctx->adreno_cl_compiler_version.type != ADRENO_CL_COMPILER_TYPE::E17) {
        return false;
    }

    static const bool enabled = []() {
        const char * e = getenv("GGML_OPENCL_ADRENO_E17_QUIRKS");
        return e && e[0] && e[0] != '0';
    }();
    return enabled;
}

bool ggml_cl_q2_k_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_Q2_K_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_Q2_K &&
           backend_ctx->gpu_family == ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_q3_k_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_Q3_K_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_Q3_K &&
           backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq3_s_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ3_S_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ3_S &&
           backend_ctx->gpu_family == ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq3_xxs_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ3_XXS_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ3_XXS &&
           backend_ctx->gpu_family == ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq4_xs_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ4_XS_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ4_XS &&
           backend_ctx->gpu_family == ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq1_m_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ1_M_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ1_M &&
           backend_ctx->gpu_family == ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq1_s_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ1_S_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ1_S &&
           backend_ctx->gpu_family == ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_q2_0_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_Q2_0_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_Q2_0 &&
           backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq2_s_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ2_S_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ2_S &&
           backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq2_xs_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ2_XS_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ2_XS &&
           backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_iq2_xxs_use_noshuffle(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#if defined(GGML_OPENCL_SOA_Q) && defined(GGML_OPENCL_USE_ADRENO_KERNELS)
    if (const char * env = getenv("GGML_OPENCL_IQ2_XXS_NOSHUFFLE")) {
        if (env[0] == '0') {
            return false;
        }
    }
    return tensor->type == GGML_TYPE_IQ2_XXS &&
           backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
           ggml_is_contiguous(tensor) && !tensor->view_src &&
           use_adreno_kernels(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool use_adreno_moe_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    // Keep A6x and A7x on their existing fallbacks until the optimized kernels
    // are validated on those generations. Unknown Adreno devices also fall back.
    if (backend_ctx && (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X ||
                        backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X ||
                        backend_ctx->adreno_gen == ADRENO_GPU_GEN::ADRENO_UNKNOWN)) {
        return false;
    }

    if (adreno_e17_compiler_quirks(backend_ctx)) {
        return false;
    }

    int ne01 = tensor->ne[1];
    return (((strstr(tensor->name, "ffn") != NULL) && (strstr(tensor->name, "exps") != NULL)) || (strstr(tensor->name, "as") != NULL)) && (ne01 % 32 == 0);
}

bool enable_adreno_trans_weight(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {

    bool adreno_kernel = use_adreno_kernels(backend_ctx, tensor);

    size_t elem_num = tensor->ne[0] * tensor->ne[1] * tensor->ne[2] * tensor->ne[3];

    // The 2D weight transpose (transpose_2d_as_*) tiles rows by 4 over a 2D matrix,
    // so it requires K(ne0)%32==0, M(ne1)%4==0 and ne2==ne3==1.
    const bool shape_ok = (tensor->ne[0] % 32 == 0) && (tensor->ne[1] % 4 == 0) &&
                          (tensor->ne[2] == 1) && (tensor->ne[3] == 1);

    return ((elem_num < 128 * 1024 * 1024) && adreno_kernel && shape_ok);  // max element num: 2**27
}

// Whether the tiled/o4 lm_head GEMV variants can be launched at all on this
// device (see check_wide_gemv_workgroup). Not overridable: a variant that does
// not fit aborts in clEnqueueNDRangeKernel.
static inline bool wide_gemv_usable(const ggml_backend_opencl_context *backend_ctx) {
    return backend_ctx && backend_ctx->wide_gemv_wg_ok;
}

// Default for the o4 lm_head/embed GEMV variants: off on the E031.47 compiler
// (see adreno_e031_47_compiler), where the Galaxy S25 Ultra aborted in
// clEnqueueNDRangeKernel on the q6_K variant during decode. Those devices keep
// the 2-output kernels the 10549 line shipped, unless the tiled layout below
// takes the weight. The GGML_OPENCL_{Q4K,Q6K}_GEMV_O4 knobs still force o4 on.
static inline bool wide_gemv_default_on(const ggml_backend_opencl_context *backend_ctx) {
    return wide_gemv_usable(backend_ctx) && !adreno_e031_47_compiler(backend_ctx);
}

// Unlike o4, the tiled layout stays on with the E031.47 compiler, as upstream
// has it: upstream b12859 runs it on a Galaxy S25 (Adreno 830, E031.47.18.36)
// at every decode step. With the 2-output fallback, which reads the long-vocab
// lm_head through the texture cache, that phone decoded about 20% slower than
// upstream on every model with a q6_K lm_head (llama 1B Q4_0 tg128: 47 against
// 59 tok/s) and at the same speed on Q8_0 models.
static inline bool tiled_gemv_default_on(const ggml_backend_opencl_context *backend_ctx) {
    return wide_gemv_usable(backend_ctx) &&
           (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
            backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X);
}

// o4 lm_head/embed GEMV (default on where wide_gemv_default_on; forced either
// way by GGML_OPENCL_{Q6K,Q4K}_GEMV_O4: =0 off, else on).
bool q6k_gemv_o4_enabled(const ggml_backend_opencl_context *backend_ctx) {
    static const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_O4");
    if (e && e[0] != '\0') {
        return e[0] != '0' && wide_gemv_usable(backend_ctx);
    }
    return wide_gemv_default_on(backend_ctx);
}

bool q4k_gemv_o4_enabled(const ggml_backend_opencl_context *backend_ctx) {
    static const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_O4");
    if (e && e[0] != '\0') {
        return e[0] != '0' && wide_gemv_usable(backend_ctx);
    }
    return wide_gemv_default_on(backend_ctx);
}
static inline bool q6k_gemv_tiled_enabled(const ggml_backend_opencl_context *backend_ctx) {
    static const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_TILED");
    if (e && e[0] != '\0') {
        return e[0] != '0' && wide_gemv_usable(backend_ctx);
    }
    return tiled_gemv_default_on(backend_ctx);
}
bool use_q6k_tiled(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    return q6k_gemv_tiled_enabled(backend_ctx) && tensor->type == GGML_TYPE_Q6_K &&
           tensor->ne[1] >= 32768 && tensor->ne[1] % 64 == 0 &&
           use_adreno_kernels(backend_ctx, tensor);
}
static inline bool q4k_gemv_tiled_enabled(const ggml_backend_opencl_context *backend_ctx) {
    if (!backend_ctx->has_integer_dot) {
        return false;
    }
    static const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_TILED");
    if (e && e[0] != '\0') {
        return e[0] != '0' && wide_gemv_usable(backend_ctx);
    }
    return tiled_gemv_default_on(backend_ctx);
}
bool use_q4k_tiled(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    return q4k_gemv_tiled_enabled(backend_ctx) && tensor->type == GGML_TYPE_Q4_K &&
           tensor->ne[1] >= 32768 && tensor->ne[1] % 64 == 0 &&
           use_adreno_kernels(backend_ctx, tensor);
}

static inline bool flat_large_m_enabled() {
    static const char * e = getenv("GGML_OPENCL_FLAT_LARGE_M");
    static const bool en = e != nullptr && atoi(e) != 0;
    return en;
}
bool enable_adreno_trans_weight_q5_K(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    if (!use_adreno_kernels(backend_ctx, tensor)) {
        return false;
    }

    const size_t elem_num = ggml_nelements(tensor);
    const size_t q_img_width = elem_num / 8;
    const size_t qh_img_width = elem_num / 16;
    const bool shape_ok = tensor->ne[0] % 32 == 0 && tensor->ne[1] % 4 == 0 &&
                          tensor->ne[2] == 1 && tensor->ne[3] == 1;

    return shape_ok && q_img_width <= backend_ctx->image_max_buffer_size &&
           qh_img_width <= backend_ctx->image_max_buffer_size;
}

// The noshuffle Q4_K weight image stores eight weights per uint texel.
static inline bool q4_K_weight_image_fits(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    const size_t texels = (size_t) ggml_nelements(tensor) / 8;
    return texels != 0 && texels <= backend_ctx->image_max_buffer_size;
}

bool use_flat_gemv_for_large_m_q4_K(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    if (tensor->ne[1] % 4 != 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
        return true;
    }

    if (tensor->ne[2] != 1 || tensor->ne[3] != 1 || use_q4k_tiled(backend_ctx, tensor)) {
        return false;
    }

    // The image limit is a correctness guard, independent of the large-M opt-in.
    if (!q4_K_weight_image_fits(backend_ctx, tensor)) {
        return true;
    }

    // gemv_noshuffle variant perf drops for large M, use flat variant for large M.
    // threshold is well above typical hidden/FFN dims, but below typical vocab sizes.
    // note that this forces large M weights to use LM GEMM.
    return flat_large_m_enabled() && tensor->ne[1] >= 32768;
}

bool use_flat_gemv_for_large_m_q6_K(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    // NOTE on ordering: the ne01 % 128 escape below is a CORRECTNESS guard, not a
    // performance one, so it must be reachable regardless of flat_large_m_enabled().
    // The opt-in gate therefore sits after it, and after the tiled deferral.
    // gemv_noshuffle variant perf drops for large M, use flat variant for large M.
    // threshold is well above typical hidden/FFN dims, but below typical vocab sizes.
    // q6_K flat gemv is worse for smaller K; 2048 seems to be a reasonable threshold.
    // note that this forces large M weights to use LM GEMM.
    // When this branch's tiled-canonical lm_head/embed layout is active, the weight is
    // converted to the 64-row tiled layout, which the flat gemv would misread as
    // garbage. use_q6k_tiled owns these large-M weights (it requires ne01 % 64 == 0,
    // so it never claims an odd-vocab weight), so defer to it first.
    if (use_q6k_tiled(backend_ctx, tensor)) {
        return false;
    }
    // The noshuffle (transposed-weight) layout packs 2 rows per 32-bit texel and the
    // gemv reads it with a ne01/2 texel stride and an exact-cover dispatch of
    // ceil(ne01/2 / 64)*64 work-items with no store guard; the gemm uses 4-row tiles.
    // It is therefore only correct for ne01 % 128 == 0: an odd ne01 (e.g. granitemoe
    // lm_head [1536, 49155] -- odd vocab) truncates the texel stride, misaligning every
    // odd column of the transposed layout (gross garbage) and dropping the last row;
    // other non-multiples over-dispatch and write past the end of dst. Route such
    // tensors to the flat GEMV + regular convert; the matching GEMM (ne1>1) falls back
    // to CPU (see supports_op). All standard even-vocab/hidden dims are multiples of
    // 128 and keep the noshuffle path.
    if ((tensor->ne[1] % 128 != 0) && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
        return true;
    }

    if (!flat_large_m_enabled()) {
        return false;
    }

    // The gemv_noshuffle slowdown tracks TOTAL weight size, not ne0 alone; ne0 >= 2048 is a
    // proxy for "large weight" that misses a narrow-hidden vocab-scale lm_head.
    // Add a direct size escape so such weights also take the flat path, without changing
    // which weights ne0 >= 2048 already routes there.
    // The size escape is not taken on the A7X since its compiler miscompiles the flat K-quant GEMV
    return tensor->ne[1] >= 32768
        && (tensor->ne[0] >= 2048 || (backend_ctx->adreno_gen != ADRENO_GPU_GEN::A7X && ggml_nbytes(tensor) >= (256ull << 20)))
        && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

// check if a Q8_0 tensor has been SOA'ed in set_tensor
// we store SOA'ed tensors in a map in set_tensor, check against that map
bool use_q4_0_bin_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat)) {
        return false;
    }
    // bin kernels require ne2 == 1 and ne3 == 1 for weights
    return tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[0] % 32 == 0) && (tensor->ne[1] % 64 == 0);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool use_q4_k_bin_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat)) {
        return false;
    }
    // bin kernels require ne2 == 1 and ne3 == 1 for weights
    return tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[0] % 256 == 0) && (tensor->ne[1] % 64 == 0) &&
           !use_q4k_tiled(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q4_K(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool use_q5_k_bin_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_coopmat)) {
        return false;
    }
    return (tensor->ne[0] % 256 == 0) && (tensor->ne[1] % 64 == 0);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool use_q6_k_bin_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat)) {
        return false;
    }
    // bin kernels require ne2 == 1 and ne3 == 1 for weights
    return tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[0] % 256 == 0) && (tensor->ne[1] % 64 == 0) &&
           !use_q6k_tiled(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q6_K(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_is_q8_0_soa(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q8_0 || tensor->buffer == nullptr) {
        return false;
    }
    auto * ctx = (ggml_backend_opencl_buffer_context *) tensor->buffer->context;
    if (ctx == nullptr) {
        return false;
    }
    const ggml_tensor * key = tensor->view_src != nullptr ? tensor->view_src : tensor;
    return key->extra != nullptr && ctx->q8_0_soa_tensors.count(key->extra) > 0;
}

// check if a Q4_0 tensor has been SOA'ed in set_tensor
// we store SOA'ed tensors in a map in set_tensor, check against that map
bool ggml_cl_is_q4_0_soa(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q4_0 || tensor->buffer == nullptr) {
        return false;
    }
    auto * ctx = (ggml_backend_opencl_buffer_context *) tensor->buffer->context;
    if (ctx == nullptr) {
        return false;
    }
    const ggml_tensor * key = tensor->view_src != nullptr ? tensor->view_src : tensor;
    return key->extra != nullptr && ctx->q4_0_soa_tensors.count(key->extra) > 0;
}

// The PQ2_0 mat-vec indexes the word-major storage of the whole weight by row, so it takes a view only when the
// view starts at the weight's first row and keeps its row width.
bool ggml_cl_pq2_0_matches_weight_rows(const ggml_tensor * t) {
    const ggml_tensor * weight = t->view_src != nullptr ? t->view_src : t;
    return ggml_is_contiguous(t) && t->view_offs == 0 && t->ne[0] == weight->ne[0];
}

// PQ2_0 weights are stored word-major over all rows of the tensor; the convert and restore kernels take its shape.
void ggml_cl_set_pq2_0_layout_args(cl_kernel kernel, const ggml_tensor * tensor) {
    const cl_int n_rows = ggml_nrows(tensor);
    const cl_int nb_row = tensor->ne[0]/ggml_blck_size(tensor->type);
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_int), &n_rows));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_int), &nb_row));
}


std::string ggml_opencl_make_compile_opts(const ggml_backend_opencl_context * backend_ctx) {
    const auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." +
        std::to_string(backend_ctx->opencl_c_version.minor);
    std::string compile_opts = std::string("-cl-std=") + opencl_c_std +
        " -cl-mad-enable -cl-unsafe-math-optimizations"
        " -cl-finite-math-only -cl-fast-relaxed-math";
    if (backend_ctx->adreno_use_large_buffer) {
        compile_opts += " -qcom-enable-large-buffer ";
    }

    return compile_opts;
}

std::recursive_mutex s_kernel_compile_mutex;

// The Qualcomm E031.47 compiler (Adreno 830 on the Galaxy S25 Ultra) rejects
// the wide decode GEMV launches at clEnqueueNDRangeKernel that E031.50 (Adreno
// 840) accepts, and needed the trans4_ns nibble-packing workaround (c4277689f).
// The wide variants default off on it; the env knobs still force them on.
bool adreno_e031_47_compiler(const ggml_backend_opencl_context *backend_ctx) {
    return backend_ctx && backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
           backend_ctx->adreno_cl_compiler_version.type == ADRENO_CL_COMPILER_TYPE::E031 &&
           backend_ctx->adreno_cl_compiler_version.major == 47;
}

// A compiler can give a kernel a smaller work-group cap than the launch it is
// written for (register and private-memory pressure differ per driver);
// enqueueing it then fails and CL_CHECK aborts the process in the middle of
// decode. Checked once at creation so the dispatch can stay on a kernel that
// fits. Returns false, after logging, when `needed` work-items do not fit.
bool kernel_fits_workgroup(ggml_backend_opencl_context *backend_ctx, cl_kernel kernel, const char *name, size_t needed) {
    size_t cap = 0;
    cl_int err = clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(cap), &cap, NULL);
    if (err != CL_SUCCESS || cap < needed) {
        GGML_LOG_WARN("ggml_opencl: %s: work-group cap %zu < %zu (err %d), not using it\n", name, cap, needed, err);
        return false;
    }
    return true;
}

// The tiled and o4 lm_head/embed GEMV kernels launch 64x4 work-items per group,
// like the 2-output kernel they replace; keep the dispatch on the 2-output kernels
// when a variant would not fit.
void check_wide_gemv_workgroup(ggml_backend_opencl_context *backend_ctx, cl_kernel kernel, const char *name) {
    if (!kernel_fits_workgroup(backend_ctx, kernel, name, 64 * 4)) {
        backend_ctx->wide_gemv_wg_ok = false;
    }
}

// The multi-row f16 decode GEMV launches 64 x MROW(16) = 1024 work-items per
// group and stages the activation column in __local; the dispatch falls back to
// the 1-row kernel when a variant does not fit.
void check_f16_mrow_kernel(ggml_backend_opencl_context *backend_ctx, cl_kernel kernel, const char *name) {
    if (!kernel_fits_workgroup(backend_ctx, kernel, name, 64 * 16)) {
        backend_ctx->f16_mrow = false;
    }
    cl_ulong local_bytes = 0;
    if (clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(local_bytes), &local_bytes, NULL) == CL_SUCCESS) {
        backend_ctx->f16_mrow_static_local = std::max(backend_ctx->f16_mrow_static_local, local_bytes);
    }
}

void load_cl_kernels(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->kernels_loaded) {
        return;
    }

    // Serialize first-time kernel compilation across threads.
    std::lock_guard<std::recursive_mutex> compile_lock(s_kernel_compile_mutex);
    if (backend_ctx->kernels_loaded) {
        return;
    }

    GGML_LOG_INFO("ggml_opencl: loading OpenCL kernels");
    ggml_cl_load_kernels_add(backend_ctx);
    ggml_cl_load_kernels_add_id(backend_ctx);
    ggml_cl_load_kernels_tri(backend_ctx);
    ggml_cl_load_kernels_fill(backend_ctx);
    ggml_cl_load_kernels_arange(backend_ctx);
    ggml_cl_load_kernels_clamp(backend_ctx);
    ggml_cl_load_kernels_cpy(backend_ctx);
    ggml_cl_load_kernels_repack(backend_ctx);
    ggml_cl_load_kernels_diag(backend_ctx);
    ggml_cl_load_kernels_gelu(backend_ctx);
    ggml_cl_load_kernels_glu(backend_ctx);
    ggml_cl_load_kernels_get_rows(backend_ctx);
    ggml_cl_load_kernels_solve_tri(backend_ctx);
    ggml_cl_load_kernels_im2col(backend_ctx);
    ggml_cl_load_kernels_im2col_3d(backend_ctx);
    ggml_cl_load_kernels_mul_mat(backend_ctx);
    ggml_cl_load_kernels_mul(backend_ctx);
    ggml_cl_load_kernels_norm(backend_ctx);
    ggml_cl_load_kernels_relu(backend_ctx);
    ggml_cl_load_kernels_rms_norm(backend_ctx);
    ggml_cl_load_kernels_l2_norm(backend_ctx);
    ggml_cl_load_kernels_rope(backend_ctx);
    ggml_cl_load_kernels_scale(backend_ctx);
    ggml_cl_load_kernels_silu(backend_ctx);
    ggml_cl_load_kernels_soft_max(backend_ctx);
    ggml_cl_load_kernels_div(backend_ctx);
    ggml_cl_load_kernels_sqr(backend_ctx);
    ggml_cl_load_kernels_sqrt(backend_ctx);
    ggml_cl_load_kernels_mean(backend_ctx);
    ggml_cl_load_kernels_sub(backend_ctx);
    ggml_cl_load_kernels_dsv4_hc(backend_ctx);
    ggml_cl_load_kernels_sum_rows(backend_ctx);
    ggml_cl_load_kernels_cumsum(backend_ctx);
    ggml_cl_load_kernels_sigmoid(backend_ctx);
    ggml_cl_load_kernels_group_norm(backend_ctx);
    ggml_cl_load_kernels_repeat(backend_ctx);
    ggml_cl_load_kernels_pad(backend_ctx);
    ggml_cl_load_kernels_tanh(backend_ctx);
    ggml_cl_load_kernels_neg(backend_ctx);
    ggml_cl_load_kernels_exp(backend_ctx);
    ggml_cl_load_kernels_expm1(backend_ctx);
    ggml_cl_load_kernels_abs(backend_ctx);
    ggml_cl_load_kernels_xielu(backend_ctx);
    ggml_cl_load_kernels_softplus(backend_ctx);
    ggml_cl_load_kernels_upscale(backend_ctx);
    ggml_cl_load_kernels_concat(backend_ctx);
    ggml_cl_load_kernels_gru(backend_ctx);
    ggml_cl_load_kernels_zero_upsample(backend_ctx);
    ggml_cl_load_kernels_channel_shuffle(backend_ctx);
    ggml_cl_load_kernels_affine_prelu(backend_ctx);
    ggml_cl_load_kernels_snake(backend_ctx);
    ggml_cl_load_kernels_unary_f32(backend_ctx);
    ggml_cl_load_kernels_col2im_1d(backend_ctx);
    ggml_cl_load_kernels_timestep_embedding(backend_ctx);
    ggml_cl_load_kernels_set_rows(backend_ctx);
    ggml_cl_load_kernels_conv_2d(backend_ctx);
    ggml_cl_load_kernels_conv_2d_dw(backend_ctx);
    ggml_cl_load_kernels_pool_2d(backend_ctx);
    ggml_cl_load_kernels_ssm_conv(backend_ctx);
    ggml_cl_load_kernels_ssm_scan(backend_ctx);
    ggml_cl_load_kernels_gated_delta_net(backend_ctx);
    ggml_cl_load_kernels_lightning_indexer(backend_ctx);
    ggml_cl_load_kernels_top_k(backend_ctx);
    ggml_cl_load_kernels_top_k_mask(backend_ctx);
    ggml_cl_load_kernels_mul_mat_id(backend_ctx);
    ggml_cl_load_kernels_mul_mat_adreno(backend_ctx);
    ggml_cl_load_kernels_unary_ext(backend_ctx);
    ggml_cl_load_kernels_flash_attn(backend_ctx);
    GGML_LOG_CONT("\n");
    backend_ctx->kernels_loaded = true;
}
