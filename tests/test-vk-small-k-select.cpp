#include "ggml-backend-impl.h"
#include "ggml-vulkan/ggml-vulkan-cover-test.h"

#include <cstdint>
#include <cstdio>

#ifdef GGML_BACKEND_DL
#include "ggml-backend-dl.h"
#endif

namespace {
struct select_case {
    ggml_type type;
    uint64_t tokens, used, experts;
    bool expected;
};

// Only Q6_K expert mat-vecs, and only up to one pair read per two experts (tokens * used / experts <= 1/2)
constexpr select_case cases[] = {
    { GGML_TYPE_Q6_K,   5, 8, 256, true  },
    { GGML_TYPE_Q6_K,  16, 8, 256, true  },
    { GGML_TYPE_Q6_K,  17, 8, 256, false },
    { GGML_TYPE_Q6_K,   6, 8,  96, true  },
    { GGML_TYPE_Q6_K,   7, 8,  96, false },
    { GGML_TYPE_Q6_K,  10, 8, 160, true  },
    { GGML_TYPE_Q6_K,  11, 8, 160, false },
    { GGML_TYPE_Q6_K,  32, 4, 256, true  },
    { GGML_TYPE_Q6_K,  33, 4, 256, false },
    { GGML_TYPE_Q6_K,   1, 8,   8, false },
    { GGML_TYPE_Q6_K,   1, 8,  40, true  },
    { GGML_TYPE_Q6_K,  10, 8,  40, false },
    { GGML_TYPE_Q6_K,   1, 8,   0, false },
    { GGML_TYPE_Q5_K,   5, 8, 256, false },
    { GGML_TYPE_Q4_K,   5, 8, 256, false },
    { GGML_TYPE_Q8_0,   5, 8, 256, false },
};

template <typename select_fn>
int check_cases(select_fn select) {
    int failed = 0;
    for (const auto & c : cases) {
        const bool got = select(c.type, c.tokens, c.used, c.experts);
        const bool ok = got == c.expected;
        std::printf("%s tokens=%llu used=%llu experts=%llu: selected %d expected %d: %s\n", ggml_type_name(c.type),
                (unsigned long long) c.tokens, (unsigned long long) c.used, (unsigned long long) c.experts,
                int(got), int(c.expected), ok ? "PASS" : "FAIL");
        failed += ok ? 0 : 1;
    }
    return failed;
}
}

int main(int argc, char ** argv) {
#ifdef GGML_BACKEND_DL
    GGML_ASSERT(argc == 2);
    dl_handle_ptr module { dl_load_library(argv[1]) };
    auto select = module ? reinterpret_cast<decltype(&ggml_vk_test_small_k_id_selected)>(
                               dl_get_sym(module.get(), "ggml_vk_test_small_k_id_selected")) : nullptr;
    if (!select) {
        std::fprintf(stderr, "cannot load the small-K selector from %s: %s\n", argv[1], dl_error());
        return 1;
    }
#else
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
    auto select = ggml_vk_test_small_k_id_selected;
#endif
    return check_cases(select) == 0 ? 0 : 1;
}
