#pragma once

#include "conversation/adapters.h"

namespace qvac::conversation::app {

enum class DesktopApplication { calculator, calendar, notes };

std::function<bool(DesktopApplication)> desktop_application_launcher();

} // namespace qvac::conversation::app
