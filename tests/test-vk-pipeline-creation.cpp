#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>

namespace {

using verify_fn = bool (*)(ggml_backend_t, uint64_t *, uint64_t *, bool);

// a pipeline registered at device creation keeps the arguments the registration walk compiles it from
bool check_creation_identity(ggml_backend_t vk, verify_fn verify) {
    uint64_t checked = 0, mismatched = 0;
    if (!verify(vk, &checked, &mismatched, false)) {
        std::fprintf(stderr, "the verify hook failed\n");
        return false;
    }
    std::printf("green: %" PRIu64 " registrations checked, %" PRIu64 " differ from the stored creation\n", checked, mismatched);
    return checked > 0 && mismatched == 0;
}

// the same compare with one walked field made wrong must flag every registration, or the green run proves nothing
bool check_compare_is_live(ggml_backend_t vk, verify_fn verify) {
    uint64_t checked = 0, mismatched = 0;
    if (!verify(vk, &checked, &mismatched, true)) {
        std::fprintf(stderr, "the verify hook failed\n");
        return false;
    }
    std::printf("red: %" PRIu64 " registrations checked, %" PRIu64 " flagged with a wrong wg_denoms\n", checked, mismatched);
    return checked > 0 && mismatched == checked;
}

} // namespace

int main() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("Vulkan0");
    if (!dev) {
        std::puts("no Vulkan0, skipped");
        return 77;
    }
    ggml_backend_ptr vk(ggml_backend_dev_init(dev, nullptr));
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto verify = reinterpret_cast<verify_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_test_verify_pipeline_creation"));
    if (!vk || !verify) {
        std::fprintf(stderr, "Vulkan0 and the pipeline creation verify hook are required\n");
        return 1;
    }
    const bool live = check_compare_is_live(vk.get(), verify);
    const bool same = check_creation_identity(vk.get(), verify);
    return live && same ? 0 : 1;
}
