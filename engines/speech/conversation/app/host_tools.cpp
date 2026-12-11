#include "host_tools.h"
#include "desktop_application.h"
#include <json.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <crt_externs.h>
#include <spawn.h>
#include <sys/wait.h>
#endif

#include <array>
#include <filesystem>

namespace qvac::conversation::app {
namespace {

namespace fs = std::filesystem;
using ToolJson = nlohmann::json;
constexpr std::size_t maximum_document_bytes = 16 * 1024;
constexpr std::size_t maximum_inventory_context_bytes = 1024;

class WorkspaceFiles {
public:
    explicit WorkspaceFiles(const std::string & directory) : workspace_(fs::canonical(fs::path(directory))) {
        if (!fs::is_directory(workspace_)) throw std::invalid_argument("The tool workspace must be a directory.");
    }
    fs::path document_path(const std::string &) const;
    ToolJson list_files() const;
    void write_document(const fs::path &, const std::string &, bool) const;
    void open_document(const fs::path &) const;

private:
    fs::path workspace_;
};

bool writable_document(const fs::path & path) {
    const auto ext = path.extension();
    return ext == ".html" || ext == ".md" || ext == ".txt";
}

bool readable_document(const fs::path & path) {
    return writable_document(path) || path.extension() == ".jsonl" || path.extension() == ".json" ||
           path.extension() == ".csv" || path.extension() == ".log";
}

std::string read_document(const fs::path & path) {
    if (!fs::is_regular_file(path)) throw std::invalid_argument("The file does not exist.");
    if (fs::file_size(path) > maximum_document_bytes) throw std::invalid_argument("The file exceeds the text tool's size limit.");
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Could not read the file.");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

fs::path WorkspaceFiles::document_path(const std::string & filename) const {
    const fs::path name(filename);
    if (filename.empty() || filename.front() == '.' || name.filename() != name ||
        filename.find_first_of("\\") != std::string::npos || filename.find('\0') != std::string::npos ||
        !readable_document(name)) {
        throw std::invalid_argument("Supply a supported filename inside the workspace.");
    }
    const auto path = workspace_ / name;
    if (fs::is_symlink(fs::symlink_status(path))) throw std::invalid_argument("Symbolic links are outside the tool workspace.");
    return path;
}

ToolJson WorkspaceFiles::list_files() const {
    std::vector<std::string> files;
    for (const auto & entry : fs::directory_iterator(workspace_)) {
        const auto name = entry.path().filename().string();
        if (name.front() != '.' && fs::is_regular_file(entry.symlink_status()) && readable_document(entry.path())) {
            files.push_back(name);
        }
    }
    std::sort(files.begin(), files.end());
    return {{"workspace", workspace_.filename().string()}, {"files", files}};
}

void WorkspaceFiles::write_document(const fs::path & path, const std::string & content, bool replace) const {
    if (!writable_document(path) || content.empty() || content.size() > maximum_document_bytes) {
        throw std::invalid_argument("Supply a nonempty HTML, Markdown, or text document within the size limit.");
    }
    if (fs::exists(path) && (!replace || !fs::is_regular_file(path))) {
        throw std::invalid_argument("That document already exists. Use replace only for a requested update.");
    }
#if defined(__unix__) || defined(__APPLE__)
    auto temporary = (workspace_ / ".qvac-document-XXXXXX").string();
    const int descriptor = mkstemp(temporary.data());
    if (descriptor < 0) throw std::runtime_error("Could not create the document.");
    std::size_t written = 0;
    while (written < content.size()) {
        const auto count = write(descriptor, content.data() + written, content.size() - written);
        if (count > 0) written += static_cast<std::size_t>(count);
        else if (count == 0 || errno != EINTR) break;
    }
    const auto closed = close(descriptor);
    std::error_code publish;
    if (written == content.size() && closed == 0) {
        if (replace) fs::rename(temporary, path, publish);
        else fs::create_hard_link(temporary, path, publish);
    }
    std::error_code cleanup;
    fs::remove(temporary, cleanup);
    if (written != content.size() || closed != 0 || publish) throw std::runtime_error("Could not save the document.");
#else
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(content.data(), static_cast<std::streamsize>(content.size()));
    output.close();
    if (!output) throw std::runtime_error("Could not save the document.");
#endif
}

void WorkspaceFiles::open_document(const fs::path & path) const {
    if (!writable_document(path) || !fs::is_regular_file(path)) {
        throw std::invalid_argument("Select an existing HTML, Markdown, or text document.");
    }
#if defined(__APPLE__)
    std::string file = path.string();
    char program[] = "/usr/bin/open";
    char * arguments[] = {program, file.data(), nullptr};
    pid_t child;
    if (posix_spawn(&child, program, nullptr, nullptr, arguments, *_NSGetEnviron()) != 0) {
        throw std::runtime_error("Could not open the document.");
    }
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited == -1 && errno == EINTR);
    if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("Could not open the document.");
    }
#else
    throw std::runtime_error("Opening documents is available on macOS.");
#endif
}

ConversationTool host_tool(const char * name, const char * description, ToolJson properties,
                           ToolJson required, std::function<std::string(const ToolJson &)> action, bool read_only = false) {
    return {name, description,
            ToolJson{{"type", "object"}, {"properties", properties}, {"required", required}, {"additionalProperties", false}}.dump(),
            [action = std::move(action)](std::string_view arguments, Cancellation &) {
                try { return action(ToolJson::parse(arguments)); }
                catch (const ToolJson::exception &) { return ToolJson({{"error", "Invalid arguments."}}).dump(); }
                catch (const fs::filesystem_error &) { return ToolJson({{"error", "The file operation failed."}}).dump(); }
                catch (const std::exception & error) { return ToolJson({{"error", error.what()}}).dump(); }
            }, read_only};
}

void add_workspace_tools(std::vector<ConversationTool> & tools, const std::string & workspace,
                         std::string * workspace_inventory) {
    auto files = std::make_shared<WorkspaceFiles>(workspace);
    if (workspace_inventory) {
        const auto inventory = files->list_files().at("files").dump(-1, ' ', false, ToolJson::error_handler_t::replace);
        if (inventory.size() <= maximum_inventory_context_bytes) *workspace_inventory = inventory;
    }
    const ToolJson filename{{"type", "string"}, {"description", "A filename directly inside the workspace."}};
    tools.push_back(host_tool("list_files", "List supported files in the active workspace.", ToolJson::object(), ToolJson::array(),
        [files](const ToolJson &) { return files->list_files().dump(); }, true));
    tools.push_back(host_tool("read_file", "Read a UTF-8 text file in the active workspace.", {{"filename", filename}}, {"filename"},
        [files](const ToolJson & args) {
            const auto path = files->document_path(args.at("filename").get<std::string>());
            return ToolJson({{"filename", path.filename().string()}, {"content", read_document(path)}})
                .dump(-1, ' ', false, ToolJson::error_handler_t::replace);
        }, true));
    tools.push_back(host_tool("write_document", "Create a text, Markdown, or HTML document. Set replace only for a requested update.",
        {{"filename", filename}, {"content", {{"type", "string"}}}, {"replace", {{"type", "boolean"}}}}, {"filename", "content"},
        [files](const ToolJson & args) {
            const auto path = files->document_path(args.at("filename").get<std::string>());
            files->write_document(path, args.at("content").get<std::string>(), args.value("replace", false));
            return "Saved " + path.filename().string() + ".";
        }));
    tools.push_back(host_tool("open_document", "Open a text, Markdown, or HTML document in its default application.",
        {{"filename", filename}}, {"filename"}, [files](const ToolJson & args) {
            const auto path = files->document_path(args.at("filename").get<std::string>());
            files->open_document(path);
            return "Opened " + path.filename().string() + ".";
        }));
}

ConversationTool application_tool() {
    constexpr std::array applications = {
        std::pair{DesktopApplication::calculator, std::string_view("Calculator")},
        std::pair{DesktopApplication::calendar, std::string_view("Calendar")},
        std::pair{DesktopApplication::notes, std::string_view("Notes")},
    };
    auto names = ToolJson::array();
    for (const auto & entry : applications) names.push_back(entry.second);
    return host_tool("open_application", "Launch a macOS application when the user asks you to open it.",
        {{"application", {{"type", "string"}, {"enum", names}}}}, {"application"},
        [applications, launch = desktop_application_launcher()](const ToolJson & args) {
            const auto name = args.at("application").get<std::string>();
            for (const auto & entry : applications) {
                if (entry.second == name) return (launch(entry.first) ? "Opened " : "Could not open ") + name + '.';
            }
            throw std::invalid_argument("That application is unavailable.");
        });
}

} // namespace

std::vector<ConversationTool> make_host_tools(bool desktop, const std::string & workspace,
                                              std::string * workspace_inventory) {
    std::vector<ConversationTool> tools;
    if (desktop) tools.push_back(application_tool());
    if (!workspace.empty()) add_workspace_tools(tools, workspace, workspace_inventory);
    return tools;
}

} // namespace qvac::conversation::app
