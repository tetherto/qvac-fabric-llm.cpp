#pragma once

#include "conversation/tools.h"
#include <vector>

namespace qvac::conversation::app {

std::vector<ConversationTool> make_host_tools(bool desktop, const std::string & workspace,
                                              std::string * workspace_inventory = nullptr);

}
