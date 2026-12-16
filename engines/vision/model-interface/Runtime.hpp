#pragma once

#include <any>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace classification_ggml {

enum class ErrorCode { InvalidArgument, InternalError };

class StatusError : public std::runtime_error {
public:
  StatusError(ErrorCode code, const std::string& message)
      : std::runtime_error(message), code_(code) {}

  [[nodiscard]] ErrorCode code() const noexcept { return code_; }

private:
  ErrorCode code_;
};

using RuntimeStatValue = std::variant<double, int64_t, std::string>;
using RuntimeStats = std::vector<std::pair<std::string, RuntimeStatValue>>;

} // namespace classification_ggml
