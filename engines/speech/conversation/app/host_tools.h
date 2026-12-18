#pragma once

#include "conversation/tools.h"
#include <filesystem>
#include <vector>

namespace qvac::conversation::app {

struct WorkspaceToolOptions {
    std::string replace_document;
    std::function<void(const std::filesystem::path &)> launch_document;
};

std::vector<ConversationTool> make_host_tools(bool desktop, const std::string & workspace,
                                              const WorkspaceToolOptions & = {});

}
