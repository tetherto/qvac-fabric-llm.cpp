#include "host_tools.h"
#include "desktop_application.h"
#include "workspace_publish.h"
#include <json.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <winternl.h>
#include <random>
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

#if defined(__unix__) || defined(__APPLE__)
class FileDescriptor {
public:
    explicit FileDescriptor(int value) : value_(value) {}
    ~FileDescriptor() { if (value_ >= 0) ::close(value_); }
    FileDescriptor(const FileDescriptor &) = delete;
    FileDescriptor & operator=(const FileDescriptor &) = delete;
    int get() const { return value_; }
private:
    int value_;
};
#elif defined(_WIN32)
struct CloseFileHandle {
    void operator()(void * handle) const { CloseHandle(handle); }
};
using FileHandle = std::unique_ptr<void, CloseFileHandle>;

FileHandle open_workspace(const fs::path & path) {
    const auto handle = CreateFileW(path.c_str(), FILE_LIST_DIRECTORY | FILE_TRAVERSE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    FileHandle directory(handle == INVALID_HANDLE_VALUE ? nullptr : handle);
    BY_HANDLE_FILE_INFORMATION info{};
    if (!directory || !GetFileInformationByHandle(directory.get(), &info) ||
        !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        throw std::invalid_argument("Could not pin the tool workspace directory.");
    }
    return directory;
}

FileHandle open_workspace_file(HANDLE directory, std::wstring name) {
    using OpenFile = NTSTATUS (NTAPI *)(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, PIO_STATUS_BLOCK, ULONG, ULONG);
    static const auto open_file = reinterpret_cast<OpenFile>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtOpenFile"));
    constexpr ULONG synchronous_io = 0x20;
    constexpr ULONG non_directory = 0x40;
    constexpr ULONG open_reparse_point = 0x00200000;
    constexpr ULONG case_insensitive = 0x40;
    if (!open_file || name.size() > std::numeric_limits<USHORT>::max() / sizeof(wchar_t)) return {};
    const auto bytes = static_cast<USHORT>(name.size() * sizeof(wchar_t));
    UNICODE_STRING filename{bytes, bytes, name.data()};
    OBJECT_ATTRIBUTES attributes{sizeof(OBJECT_ATTRIBUTES), directory, &filename, case_insensitive, nullptr, nullptr};
    IO_STATUS_BLOCK status{};
    HANDLE handle = nullptr;
    if (open_file(&handle, FILE_GENERIC_READ, &attributes, &status, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                  synchronous_io | non_directory | open_reparse_point) < 0) return {};
    return FileHandle(handle);
}

void publish_windows_document(const fs::path & path, const std::string & content, bool replace) {
    std::random_device random;
    const auto temporary = path.parent_path() /
        (L".qvac-document-" + std::to_wstring(random()) + L"-" + std::to_wstring(random()));
    const auto handle = CreateFileW(temporary.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("Could not create the document.");
    DWORD written = 0;
    const auto wrote = WriteFile(handle, content.data(), static_cast<DWORD>(content.size()), &written, nullptr);
    const auto closed = CloseHandle(handle);
    if (!wrote || !closed || written != content.size() || !detail::publish_document(temporary, path, replace)) {
        DeleteFileW(temporary.c_str());
        throw std::runtime_error("Could not save the document.");
    }
}
#endif

class WorkspaceFiles {
public:
    explicit WorkspaceFiles(const std::string & directory)
        : workspace_(fs::canonical(fs::path(directory)))
#if defined(__unix__) || defined(__APPLE__)
        , directory_(::open(workspace_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW))
#elif defined(_WIN32)
        , directory_(open_workspace(workspace_))
#endif
    {
#if defined(__unix__) || defined(__APPLE__)
        if (directory_.get() < 0) throw std::invalid_argument("Could not pin the tool workspace directory.");
#endif
    }
    fs::path document_name(const std::string &) const;
    fs::path document_path(const std::string &) const;
    ToolJson list_files() const;
    std::string read_document(const fs::path &) const;
    void write_document(const fs::path &, const std::string &, bool) const;
    void open_document(const fs::path &) const;

private:
    fs::path workspace_;
#if defined(__unix__) || defined(__APPLE__)
    FileDescriptor directory_;
#elif defined(_WIN32)
    FileHandle directory_;
#endif
};

bool writable_document(const fs::path & path) {
    const auto ext = path.extension();
    return ext == ".html" || ext == ".md" || ext == ".txt";
}

bool readable_document(const fs::path & path) {
    return writable_document(path) || path.extension() == ".jsonl" || path.extension() == ".json" ||
           path.extension() == ".csv" || path.extension() == ".log";
}

std::string WorkspaceFiles::read_document(const fs::path & name) const {
    std::string content(maximum_document_bytes + 1, '\0');
    std::size_t used = 0;
#if defined(__unix__) || defined(__APPLE__)
    // Nonblocking open lets us reject FIFOs without waiting for a writer.
    FileDescriptor file(::openat(directory_.get(), name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat info{};
    if (file.get() < 0 || ::fstat(file.get(), &info) != 0 || !S_ISREG(info.st_mode)) {
        throw std::invalid_argument("The file does not exist or is not a regular workspace file.");
    }
    if (static_cast<std::uintmax_t>(info.st_size) > maximum_document_bytes) {
        throw std::invalid_argument("The file exceeds the text tool's size limit.");
    }
    while (used < content.size()) {
        const auto count = ::read(file.get(), content.data() + used, content.size() - used);
        if (count == 0) break;
        if (count < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Could not read the file.");
        }
        used += static_cast<std::size_t>(count);
    }
#elif defined(_WIN32)
    auto file = open_workspace_file(directory_.get(), name.native());
    BY_HANDLE_FILE_INFORMATION info{};
    if (!file || GetFileType(file.get()) != FILE_TYPE_DISK || !GetFileInformationByHandle(file.get(), &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
        throw std::invalid_argument("The file does not exist or is not a regular workspace file.");
    }
    if (info.nFileSizeHigh || info.nFileSizeLow > maximum_document_bytes) {
        throw std::invalid_argument("The file exceeds the text tool's size limit.");
    }
    while (used < content.size()) {
        DWORD count = 0;
        if (!ReadFile(file.get(), content.data() + used, static_cast<DWORD>(content.size() - used), &count, nullptr)) {
            if (GetLastError() == ERROR_HANDLE_EOF) break;
            throw std::runtime_error("Could not read the file.");
        }
        if (!count) break;
        used += count;
    }
#else
    throw std::runtime_error("Workspace file reads are unavailable on this platform.");
#endif
    if (used > maximum_document_bytes) throw std::invalid_argument("The file exceeds the text tool's size limit.");
    content.resize(used);
    return content;
}

fs::path WorkspaceFiles::document_name(const std::string & filename) const {
    const fs::path name(filename);
    if (filename.empty() || filename.front() == '.' || name.filename() != name ||
        filename.find_first_of("\\") != std::string::npos || filename.find('\0') != std::string::npos ||
        !readable_document(name)) {
        throw std::invalid_argument("Supply a supported filename inside the workspace.");
    }
#if defined(_WIN32)
    if (filename.find(':') != std::string::npos) throw std::invalid_argument("Supply a filename without a stream name.");
#endif
    return name;
}

fs::path WorkspaceFiles::document_path(const std::string & filename) const {
    const auto path = workspace_ / document_name(filename);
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
    const bool published = written == content.size() && closed == 0 && detail::publish_document(temporary, path, replace);
    std::error_code cleanup;
    fs::remove(temporary, cleanup);
    if (!published) throw std::runtime_error("Could not save the document.");
#elif defined(_WIN32)
    publish_windows_document(path, content, replace);
#else
    throw std::runtime_error("Workspace file writes are unavailable on this platform.");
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
            const auto name = files->document_name(args.at("filename").get<std::string>());
            return ToolJson({{"filename", name.string()}, {"content", files->read_document(name)}})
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
