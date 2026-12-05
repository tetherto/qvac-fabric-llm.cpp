#include "ggml-vulkan/ggml-vulkan-spirv.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

using words = std::vector<uint32_t>;

void check(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

words load(const char * path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamsize bytes = in.tellg();
    check(bytes > 0 && bytes % sizeof(uint32_t) == 0, "cannot read input SPIR-V");
    words result(static_cast<size_t>(bytes) / sizeof(uint32_t));
    check(static_cast<bool>(in.seekg(0).read(reinterpret_cast<char *>(result.data()), bytes)), "truncated input SPIR-V");
    return result;
}

void save(const std::string & path, const words & shader) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(shader.data()), shader.size() * sizeof(uint32_t));
    out.close();
    check(static_cast<bool>(out), "cannot write output SPIR-V");
}

// Removing just the requested f32 declarations must recover every byte of the original (or fp16-only) module.
void check_fp32_patch(const words & shader, const words & before, bool extension_was_present) {
    constexpr size_t header_words = 5;
    constexpr char extension[] = "SPV_KHR_float_controls";
    check(shader.size() >= header_words && shader[0] == spv::MagicNumber, "invalid SPIR-V header");
    words remaining(shader.begin(), shader.begin() + header_words);
    uint32_t main_id = 0;
    unsigned capabilities = 0, extensions = 0, modes = 0;
    for (size_t i = header_words; i < shader.size();) {
        const auto len = shader[i] >> spv::WordCountShift;
        const auto op = shader[i] & spv::OpCodeMask;
        check(len && len <= shader.size() - i, "invalid instruction size");
        bool added = false;
        if (op == spv::OpEntryPoint && len >= 5 && shader[i + 1] == spv::ExecutionModelGLCompute &&
            std::memcmp(shader.data() + i + 3, "main", sizeof("main")) == 0) {
            main_id = shader[i + 2];
        } else if (op == spv::OpCapability && len == 2 && shader[i + 1] == spv::CapabilitySignedZeroInfNanPreserve) {
            ++capabilities;
            added = true;
        } else if (op == spv::OpExtension && (len - 1) * sizeof(uint32_t) >= sizeof(extension) &&
                   std::memcmp(shader.data() + i + 1, extension, sizeof(extension)) == 0) {
            ++extensions;
            added = !extension_was_present;
        } else if (op == spv::OpExecutionMode && len == 4 && shader[i + 2] == spv::ExecutionModeSignedZeroInfNanPreserve) {
            check(main_id && shader[i + 1] == main_id && shader[i + 3] == 32, "wrong entry point or float width");
            ++modes;
            added = true;
        }
        if (!added) {
            remaining.insert(remaining.end(), shader.begin() + i, shader.begin() + i + len);
        }
        i += len;
    }
    check(capabilities == 1 && extensions == 1 && modes == 1, "expected exactly one f32 capability, extension and execution mode");
    check(remaining == before, "float-control patch changed unrelated shader words");
}

void test(const char * input, const char * plain_input, const std::string & output) {
    using ggml_vk_spirv::patch_float_controls;
    const words src = load(input);
    const words plain = load(plain_input);
    check(patch_float_controls(plain.data(), plain.size(), {}).empty(), "a request for no float controls returned a shader");

    const words fp32 = patch_float_controls(src.data(), src.size(), {false, false, true});
    check_fp32_patch(fp32, src, false);
    save(output + ".fp32.spv", fp32);

    const words fp16 = patch_float_controls(src.data(), src.size(), {true, true, false});
    const words combined = patch_float_controls(src.data(), src.size(), {true, true, true});
    check_fp32_patch(combined, fp16, true);
    check(patch_float_controls(fp16.data(), fp16.size(), {false, false, true}) == combined, "existing extension was not reused");
    check(patch_float_controls(combined.data(), combined.size(), {true, true, true}).empty(), "patch reinserted existing controls");
    save(output + ".combined.spv", combined);
}

} // namespace

int main(int argc, char ** argv) {
    try {
        check(argc == 4, "usage: test-vulkan-float-controls SITU.spv PLAIN.spv OUTPUT_PREFIX");
        test(argv[1], argv[2], argv[3]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
