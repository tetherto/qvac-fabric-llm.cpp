#include "common.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>

static constexpr int exit_skip = 77;

static bool names_radv_gfx1151(const char * description) {
    return strstr(description, "RADV") != nullptr &&
           (strstr(description, "GFX1151") != nullptr || strstr(description, "STRIX_HALO") != nullptr);
}

// A device the check calls RADV gfx1151 must say so in its description, and a Vulkan device that does must pass.
// Skips (77) when no such device exists, which is every host but Strix Halo.
int main() {
    ggml_backend_load_all();
    int n_checked = 0;
    int n_gfx1151 = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        const char * description = ggml_backend_dev_description(dev);
        const bool is_gfx1151 = common_device_is_radv_gfx1151(dev);
        printf("device %s: %s: common_device_is_radv_gfx1151 = %d\n", ggml_backend_dev_name(dev), description, (int) is_gfx1151);
        if (is_gfx1151 != names_radv_gfx1151(description)) {
            fprintf(stderr, "FAIL: %s: the check says %d, the description says %d\n", ggml_backend_dev_name(dev),
                    (int) is_gfx1151, (int) names_radv_gfx1151(description));
            return 1;
        }
        n_gfx1151 += is_gfx1151;
        ++n_checked;
    }
    if (common_device_is_radv_gfx1151(nullptr) || common_model_is_radv_gfx1151(nullptr)) {
        fprintf(stderr, "FAIL: a missing device or model must not count as RADV gfx1151\n");
        return 1;
    }
    if (n_gfx1151 == 0) {
        printf("SKIP: %d devices, none is RADV gfx1151\n", n_checked);
        return exit_skip;
    }
    return 0;
}
