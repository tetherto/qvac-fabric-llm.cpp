#include "host_tools.h"
#include "desktop_application.h"
#include "workspace_publish.h"
#include <json.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <winternl.h>
#endif

#if defined(__APPLE__)
#include <crt_externs.h>
#include <spawn.h>
#include <sys/wait.h>
#endif

#include <array>
#include <fstream>

namespace qvac::conversation::app {
namespace {

namespace fs = std::filesystem;
using ToolJson = nlohmann::json;
constexpr std::size_t maximum_document_bytes = 16 * 1024;
constexpr std::size_t maximum_listing_bytes = 4 * 1024;

using DocumentLauncher = decltype(WorkspaceToolOptions::launch_document);

#if defined(__unix__) || defined(__APPLE__)
class FileDescriptor {
public:
    explicit FileDescriptor(int value) : value_(value) {}
    ~FileDescriptor() { if (value_ >= 0) ::close(value_); }
    FileDescriptor(FileDescriptor && other) noexcept : value_(std::exchange(other.value_, -1)) {}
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

FileHandle open_workspace_file(HANDLE directory, std::wstring name, ACCESS_MASK access = FILE_GENERIC_READ,
                               bool create = false) {
    using NtCreate = NTSTATUS (NTAPI *)(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, PIO_STATUS_BLOCK,
        PLARGE_INTEGER, ULONG, ULONG, ULONG, ULONG, PVOID, ULONG);
    static const auto create_file = reinterpret_cast<NtCreate>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtCreateFile"));
    constexpr ULONG synchronous_io = 0x20;
    constexpr ULONG non_directory = 0x40;
    constexpr ULONG open_reparse_point = 0x00200000;
    constexpr ULONG case_insensitive = 0x40;
    constexpr ULONG open_existing = 1;
    constexpr ULONG create_new = 2;
    if (!create_file || name.size() > std::numeric_limits<USHORT>::max() / sizeof(wchar_t)) return {};
    const auto bytes = static_cast<USHORT>(name.size() * sizeof(wchar_t));
    UNICODE_STRING filename{bytes, bytes, name.data()};
    OBJECT_ATTRIBUTES attributes{sizeof(OBJECT_ATTRIBUTES), directory, &filename, case_insensitive, nullptr, nullptr};
    IO_STATUS_BLOCK status{};
    HANDLE handle = nullptr;
    const ULONG sharing = create ? 0 : FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    if (create_file(&handle, access, &attributes, &status, nullptr, FILE_ATTRIBUTE_NORMAL, sharing,
                    create ? create_new : open_existing, synchronous_io | non_directory | open_reparse_point,
                    nullptr, 0) < 0) return {};
    return FileHandle(handle);
}

bool regular_file_attributes(DWORD attributes) {
    return !(attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT));
}

bool regular_file(HANDLE file, BY_HANDLE_FILE_INFORMATION & info) {
    return GetFileType(file) == FILE_TYPE_DISK && GetFileInformationByHandle(file, &info) &&
        regular_file_attributes(info.dwFileAttributes);
}
#endif

class WorkspaceFiles {
public:
    explicit WorkspaceFiles(const std::string & directory)
        : workspace_(fs::canonical(fs::u8path(directory)))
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
    ToolJson list_files(const std::string & after) const;
    std::string read_document(const fs::path &) const;
    void write_document(const fs::path &, const std::string &, bool) const;
    void open_document(const fs::path &, const DocumentLauncher &) const;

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

#if defined(__unix__) || defined(__APPLE__)
FileDescriptor open_regular_document(int directory, const fs::path & name, struct stat & info) {
    // Nonblocking open lets us reject FIFOs without waiting for a writer.
    FileDescriptor file(::openat(directory, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    if (file.get() < 0 || ::fstat(file.get(), &info) != 0 || !S_ISREG(info.st_mode)) {
        throw std::invalid_argument("The file does not exist or is not a regular workspace file.");
    }
    return file;
}

std::size_t read_document_bytes(int descriptor, char * bytes, std::size_t size) {
    ssize_t count;
    do { count = ::read(descriptor, bytes, size); } while (count < 0 && errno == EINTR);
    if (count < 0) throw std::runtime_error("Could not read the file.");
    return static_cast<std::size_t>(count);
}
#endif

std::string WorkspaceFiles::read_document(const fs::path & name) const {
    std::string content(maximum_document_bytes + 1, '\0');
    std::size_t used = 0;
#if defined(__unix__) || defined(__APPLE__)
    struct stat info{};
    const auto file = open_regular_document(directory_.get(), name, info);
    if (static_cast<std::uintmax_t>(info.st_size) > maximum_document_bytes) {
        throw std::invalid_argument("The file exceeds the text tool's size limit.");
    }
    while (used < content.size()) {
        const auto count = read_document_bytes(file.get(), content.data() + used, content.size() - used);
        if (count == 0) break;
        used += count;
    }
#elif defined(_WIN32)
    auto file = open_workspace_file(directory_.get(), name.native());
    BY_HANDLE_FILE_INFORMATION info{};
    if (!file || !regular_file(file.get(), info)) {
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
    const auto name = fs::u8path(filename);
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

ToolJson WorkspaceFiles::list_files(const std::string & after) const {
    std::vector<std::string> files;
#if defined(__unix__) || defined(__APPLE__)
    // Open a new directory stream so each list starts at its own offset.
    const auto descriptor = ::openat(directory_.get(), ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (descriptor < 0) throw std::runtime_error("Could not list the workspace.");
    std::unique_ptr<DIR, decltype(&::closedir)> entries(::fdopendir(descriptor), &::closedir);
    if (!entries) {
        ::close(descriptor);
        throw std::runtime_error("Could not list the workspace.");
    }
    for (;;) {
        errno = 0;
        const auto * entry = ::readdir(entries.get());
        if (!entry) {
            if (errno) throw std::runtime_error("Could not list the workspace.");
            break;
        }
        if (entry->d_name[0] == '.' || !readable_document(entry->d_name)) continue;
        struct stat info{};
        if (::fstatat(descriptor, entry->d_name, &info, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(info.st_mode)) {
            files.emplace_back(entry->d_name);
        }
    }
#elif defined(_WIN32)
    alignas(FILE_ID_BOTH_DIR_INFO) std::array<unsigned char, maximum_document_bytes> buffer{};
    auto info_class = FileIdBothDirectoryRestartInfo;
    while (GetFileInformationByHandleEx(directory_.get(), info_class, buffer.data(), static_cast<DWORD>(buffer.size()))) {
        const auto * entry = reinterpret_cast<const FILE_ID_BOTH_DIR_INFO *>(buffer.data());
        for (;;) {
            const fs::path name(std::wstring(entry->FileName, entry->FileNameLength / sizeof(wchar_t)));
            if (!name.empty() && name.native().front() != L'.' && regular_file_attributes(entry->FileAttributes) &&
                readable_document(name)) {
                files.push_back(name.u8string());
            }
            if (!entry->NextEntryOffset) break;
            const auto * next = reinterpret_cast<const unsigned char *>(entry) + entry->NextEntryOffset;
            entry = reinterpret_cast<const FILE_ID_BOTH_DIR_INFO *>(next);
        }
        info_class = FileIdBothDirectoryInfo;
    }
    if (GetLastError() != ERROR_NO_MORE_FILES) throw std::runtime_error("Could not list the workspace.");
#else
    throw std::runtime_error("Workspace listing is unavailable on this platform.");
#endif
    std::sort(files.begin(), files.end());
    ToolJson page{{"workspace", workspace_.filename().u8string()}, {"files", ToolJson::array()}, {"next_page", nullptr}};
    auto & names = page.at("files");
    std::size_t bytes = page.dump().size();
    for (auto it = std::upper_bound(files.begin(), files.end(), after); it != files.end(); ++it) {
        const ToolJson name = *it;
        const auto encoded = name.dump(-1, ' ', false, ToolJson::error_handler_t::ignore);
        // A name that cannot round-trip through JSON cannot be addressed by the tools.
        if (ToolJson::parse(encoded) != name) continue;
        const auto entry_bytes = encoded.size() + (names.empty() ? 0 : 1);
        if (bytes + entry_bytes + encoded.size() > maximum_listing_bytes) {
            if (names.empty()) throw std::runtime_error("A workspace filename exceeds the listing page limit.");
            page["next_page"] = names.back();
            return page;
        }
        names.push_back(name);
        bytes += entry_bytes;
    }
    page["next_page"] = nullptr;
    return page;
}

fs::path temporary_document_name() {
    std::random_device random;
    return ".qvac-document-" + std::to_string(random()) + "-" + std::to_string(random());
}

void WorkspaceFiles::write_document(const fs::path & name, const std::string & content, bool replace) const {
    if (!writable_document(name) || content.empty() || content.size() > maximum_document_bytes) {
        throw std::invalid_argument("Supply a nonempty HTML, Markdown, or text document within the size limit.");
    }
    const auto temporary = temporary_document_name();
#if defined(__unix__) || defined(__APPLE__)
    const auto directory = directory_.get();
    struct stat existing{};
    if (::fstatat(directory, name.c_str(), &existing, AT_SYMLINK_NOFOLLOW) == 0 && (!replace || !S_ISREG(existing.st_mode))) {
        throw std::invalid_argument("That document already exists. Use replace only for a requested update.");
    }
    const auto descriptor = ::openat(directory, temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (descriptor < 0) throw std::runtime_error("Could not create the document.");
    std::size_t written = 0;
    while (written < content.size()) {
        const auto count = ::write(descriptor, content.data() + written, content.size() - written);
        if (count > 0) written += static_cast<std::size_t>(count);
        else if (count == 0 || errno != EINTR) break;
    }
    const auto closed = ::close(descriptor);
    const bool published = written == content.size() && closed == 0 &&
        detail::publish_document(directory, temporary.c_str(), name.c_str(), replace);
    ::unlinkat(directory, temporary.c_str(), 0);
    if (!published) throw std::runtime_error("Could not save the document.");
#elif defined(_WIN32)
    auto existing = open_workspace_file(directory_.get(), name.native(), FILE_READ_ATTRIBUTES | SYNCHRONIZE);
    BY_HANDLE_FILE_INFORMATION info{};
    if (existing && (!replace || !regular_file(existing.get(), info))) {
        throw std::invalid_argument("That document already exists. Use replace only for a requested update.");
    }
    existing.reset();
    auto staged = open_workspace_file(directory_.get(), temporary.native(), FILE_GENERIC_WRITE | DELETE, true);
    if (!staged) throw std::runtime_error("Could not create the document.");
    DWORD written = 0;
    if (!WriteFile(staged.get(), content.data(), static_cast<DWORD>(content.size()), &written, nullptr) ||
        written != content.size() || !detail::publish_document(directory_.get(), staged.get(), name.native(), replace)) {
        FILE_DISPOSITION_INFO remove{TRUE};
        SetFileInformationByHandle(staged.get(), FileDispositionInfo, &remove, sizeof(remove));
        throw std::runtime_error("Could not save the document.");
    }
#else
    throw std::runtime_error("Workspace file writes are unavailable on this platform.");
#endif
}

#if defined(__APPLE__)
void copy_snapshot(int source, off_t size, const fs::path & snapshot) {
    std::ofstream output(snapshot, std::ios::binary);
    std::array<char, maximum_document_bytes> buffer{};
    while (output && size > 0) {
        const auto requested = static_cast<std::size_t>(std::min(size, static_cast<off_t>(buffer.size())));
        const auto copied = read_document_bytes(source, buffer.data(), requested);
        if (copied == 0) throw std::runtime_error("The document changed while copying it.");
        output.write(buffer.data(), static_cast<std::streamsize>(copied));
        size -= static_cast<off_t>(copied);
    }
    output.close();
    if (!output) throw std::runtime_error("Could not copy the document.");
}

void launch_snapshot(const fs::path & path) {
    char program[] = "/usr/bin/open";
    auto filename = path.native();
    char * arguments[] = {program, filename.data(), nullptr};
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
}
#endif

void WorkspaceFiles::open_document(const fs::path & name, const DocumentLauncher & launch) const {
#if defined(__APPLE__)
    if (!writable_document(name)) throw std::invalid_argument("Select an existing HTML, Markdown, or text document.");
    struct stat info{};
    const auto file = open_regular_document(directory_.get(), name, info);
    auto directory = (fs::temp_directory_path() / "qvac-document-XXXXXX").native();
    if (!::mkdtemp(directory.data())) throw std::runtime_error("Could not create a private document directory.");
    const auto snapshot = fs::path(directory) / name;
    try {
        copy_snapshot(file.get(), info.st_size, snapshot);
        // Launch Services can open the path after the command returns. Leave the
        // successful snapshot in the system temporary directory.
        if (launch) launch(snapshot);
        else launch_snapshot(snapshot);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(directory, ignored);
        throw;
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
                         const WorkspaceToolOptions & options) {
    auto files = std::make_shared<WorkspaceFiles>(workspace);
    const auto authorized = options.replace_document.empty() ? fs::path{} : files->document_name(options.replace_document);
    if (!authorized.empty() && !writable_document(authorized)) {
        throw std::invalid_argument("Replacement authorization requires a writable document filename.");
    }
    const ToolJson filename{{"type", "string"}, {"description", "A filename directly inside the workspace."}};
    const ToolJson after{{"type", "string"}, {"description", "The next_page token from the previous listing."}};
    tools.push_back(host_tool("list_files", "List a page of supported files. Pass the returned next_page as after to continue.",
        {{"after", after}}, ToolJson::array(), [files](const ToolJson & args) {
            return files->list_files(args.value("after", std::string{})).dump();
        }, true));
    tools.push_back(host_tool("read_file", "Read a UTF-8 text file in the active workspace.", {{"filename", filename}}, {"filename"},
        [files](const ToolJson & args) {
            const auto name = files->document_name(args.at("filename").get<std::string>());
            return ToolJson({{"filename", name.u8string()}, {"content", files->read_document(name)}})
                .dump(-1, ' ', false, ToolJson::error_handler_t::replace);
        }, true));
    tools.push_back(host_tool("write_document", "Create a text, Markdown, or HTML document. Replacement requires host authorization.",
        {{"filename", filename}, {"content", {{"type", "string"}}}, {"replace", {{"type", "boolean"}}}}, {"filename", "content"},
        [files, authorized](const ToolJson & args) {
            const auto name = files->document_name(args.at("filename").get<std::string>());
            const bool replace = args.value("replace", false);
            if (replace && name != authorized) throw std::invalid_argument("The host has not authorized replacing this document.");
            files->write_document(name, args.at("content").get<std::string>(), replace);
            return "Saved " + name.u8string() + ".";
        }));
    tools.push_back(host_tool("open_document", "Open a text, Markdown, or HTML document in its default application.",
        {{"filename", filename}}, {"filename"}, [files, launch = options.launch_document](const ToolJson & args) {
            const auto name = files->document_name(args.at("filename").get<std::string>());
            files->open_document(name, launch);
            return "Opened a copy of " + name.u8string() + ".";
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
                                              const WorkspaceToolOptions & options) {
    std::vector<ConversationTool> tools;
    if (desktop) tools.push_back(application_tool());
    if (!workspace.empty()) add_workspace_tools(tools, workspace, options);
    return tools;
}

} // namespace qvac::conversation::app
