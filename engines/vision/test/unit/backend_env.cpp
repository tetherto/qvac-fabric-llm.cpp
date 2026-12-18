#include <ggml-backend.h>
#include <gtest/gtest.h>

namespace {

class GgmlBackendEnvironment : public ::testing::Environment {
public:
  void SetUp() override {
#ifdef GGML_BACKEND_DL
    ggml_backend_load_all();
#endif
    ASSERT_NE(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
  }
};

const auto* const backendEnvironment =
    ::testing::AddGlobalTestEnvironment(new GgmlBackendEnvironment);

} // namespace
