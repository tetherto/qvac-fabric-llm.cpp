#include "ggml.h"
#include "gguf.h"
#include "stable-diffusion.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace {

    constexpr int64_t CHANNELS            = 64;
    constexpr float FILL_VALUE            = 0.5f;
    constexpr size_t TENSOR_CONTEXT_MEM   = 1024 * 1024;
    constexpr int TEMP_DIRECTORY_ATTEMPTS = 16;
    constexpr const char* TEMP_PREFIX     = "stable-diffusion-convert-norm-types-";
    constexpr const char* INPUT_FILE      = "in.gguf";
    constexpr const char* DEFAULT_OUTPUT  = "out-default.gguf";
    constexpr const char* RULE_OUTPUT     = "out-rule.gguf";
    constexpr const char* NO_RULES        = "";
    constexpr const char* NORM1_Q8_0_RULE = "transformer_blocks\\.0\\.norm1\\.weight=q8_0";

    struct TensorCase {
        std::string name;
        std::vector<int64_t> shape;
        ggml_type expected_default;
        ggml_type expected_with_rule;
    };

    enum class Scenario {
        default_type,
        explicit_rule,
    };

    const std::vector<TensorCase>& tensor_cases() {
        static const std::vector<TensorCase> cases = {
            {"model.diffusion_model.input_blocks.1.0.in_layers.0.weight", {CHANNELS}, GGML_TYPE_F32, GGML_TYPE_F32},
            {"model.diffusion_model.input_blocks.1.0.in_layers.0.bias", {CHANNELS}, GGML_TYPE_F32, GGML_TYPE_F32},
            {"model.diffusion_model.input_blocks.1.1.transformer_blocks.0.norm1.weight", {CHANNELS}, GGML_TYPE_F32, GGML_TYPE_Q8_0},
            {"model.diffusion_model.input_blocks.1.1.norm.weight", {CHANNELS, 1}, GGML_TYPE_F32, GGML_TYPE_F32},
            {"model.diffusion_model.out.0.weight", {CHANNELS}, GGML_TYPE_F32, GGML_TYPE_F32},
            {"model.diffusion_model.input_blocks.1.1.proj_in.weight", {CHANNELS, CHANNELS}, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0},
        };
        return cases;
    }

    class ScopedTempDirectory {
    public:
        ScopedTempDirectory()
            : path_(create_unique()) {}

        ~ScopedTempDirectory() {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
        }

        ScopedTempDirectory(const ScopedTempDirectory&)            = delete;
        ScopedTempDirectory& operator=(const ScopedTempDirectory&) = delete;

        std::filesystem::path file(const char* name) const {
            return path_ / name;
        }

    private:
        static std::filesystem::path create_unique() {
            std::random_device random;
            const std::filesystem::path base = std::filesystem::temp_directory_path();
            for (int attempt = 0; attempt < TEMP_DIRECTORY_ATTEMPTS; ++attempt) {
                const std::filesystem::path candidate = base / (TEMP_PREFIX + std::to_string(random()) + "-" + std::to_string(random()));
                if (std::filesystem::create_directory(candidate)) {
                    return candidate;
                }
            }
            GGML_ABORT("could not create a unique temporary directory");
        }

        std::filesystem::path path_;
    };

    void fill_tensor(ggml_tensor* tensor) {
        float* data           = static_cast<float*>(tensor->data);
        const int64_t n_items = ggml_nelements(tensor);
        for (int64_t i = 0; i < n_items; ++i) {
            data[i] = FILL_VALUE;
        }
    }

    ggml_tensor* new_tensor(ggml_context* ctx, const TensorCase& tensor_case) {
        const std::vector<int64_t>& shape = tensor_case.shape;
        ggml_tensor* tensor               = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(shape.size()), shape.data());
        ggml_set_name(tensor, tensor_case.name.c_str());
        fill_tensor(tensor);
        return tensor;
    }

    void add_tensors(ggml_context* ctx, gguf_context* gguf) {
        for (const TensorCase& tensor_case : tensor_cases()) {
            gguf_add_tensor(gguf, new_tensor(ctx, tensor_case));
        }
    }

    void write_input_model(const std::filesystem::path& path) {
        ggml_init_params params = {TENSOR_CONTEXT_MEM, nullptr, false};
        ggml_context* ctx       = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);
        gguf_context* gguf = gguf_init_empty();
        add_tensors(ctx, gguf);
        GGML_ASSERT(gguf_write_to_file(gguf, path.string().c_str(), false));
        gguf_free(gguf);
        ggml_free(ctx);
    }

    ggml_type tensor_type_in_file(gguf_context* gguf, const std::string& name) {
        const int64_t tensor_id = gguf_find_tensor(gguf, name.c_str());
        GGML_ASSERT(tensor_id >= 0);
        return gguf_get_tensor_type(gguf, tensor_id);
    }

    ggml_type expected_type(const TensorCase& tensor_case, Scenario scenario) {
        return scenario == Scenario::explicit_rule ? tensor_case.expected_with_rule : tensor_case.expected_default;
    }

    int count_wrong_types(gguf_context* gguf, Scenario scenario) {
        int wrong_types = 0;
        for (const TensorCase& tensor_case : tensor_cases()) {
            const ggml_type actual_type = tensor_type_in_file(gguf, tensor_case.name);
            const ggml_type expected    = expected_type(tensor_case, scenario);
            if (actual_type != expected) {
                fprintf(stderr, "%s: expected %s, got %s\n", tensor_case.name.c_str(),
                        ggml_type_name(expected), ggml_type_name(actual_type));
                ++wrong_types;
            }
        }
        return wrong_types;
    }

    int check_output_model(const std::filesystem::path& path, Scenario scenario) {
        gguf_init_params params = {true, nullptr};
        gguf_context* gguf      = gguf_init_from_file(path.string().c_str(), params);
        GGML_ASSERT(gguf != nullptr);
        const int wrong_types = count_wrong_types(gguf, scenario);
        gguf_free(gguf);
        return wrong_types;
    }

    int convert_and_check(const std::filesystem::path& input, const std::filesystem::path& output, const char* tensor_type_rules, Scenario scenario) {
        const bool converted = convert(input.string().c_str(), nullptr, output.string().c_str(),
                                       SD_TYPE_Q4_0, tensor_type_rules, false);
        GGML_ASSERT(converted);
        return check_output_model(output, scenario);
    }

}  // namespace

int main() {
    GGML_ASSERT(str_to_sd_type("unknown-weight-type") == SD_TYPE_COUNT);
    const ScopedTempDirectory directory;
    const std::filesystem::path input = directory.file(INPUT_FILE);
    write_input_model(input);
    const int wrong_types =
        convert_and_check(input, directory.file(DEFAULT_OUTPUT), NO_RULES, Scenario::default_type) +
        convert_and_check(input, directory.file(RULE_OUTPUT), NORM1_Q8_0_RULE, Scenario::explicit_rule);
    return wrong_types == 0 ? 0 : 1;
}
