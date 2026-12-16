#import <UIKit/UIKit.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <os/proc.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

int llama_tts_main(int argc, char ** argv);

static constexpr double bytes_per_mib = 1024.0 * 1024.0;
static constexpr NSUInteger worker_stack_size = 8 * 1024 * 1024;
static constexpr mode_t private_read_write = S_IRUSR | S_IWUSR;
static int cli_argc;
static char ** cli_argv;

static bool open_benchmark_log() {
    NSURL * documents = [[NSFileManager defaultManager] URLsForDirectory:NSDocumentDirectory
                                                               inDomains:NSUserDomainMask].firstObject;
    if (!documents || chdir(documents.fileSystemRepresentation) != 0) {
        perror("change to Documents");
        return false;
    }
    const int log = open("llama-tts.log", O_WRONLY | O_CREAT | O_TRUNC, private_read_write);
    if (log < 0) {
        perror("open Documents/llama-tts.log");
        return false;
    }
    const bool redirected = dup2(log, STDERR_FILENO) >= 0 && dup2(log, STDOUT_FILENO) >= 0;
    if (log != STDERR_FILENO && log != STDOUT_FILENO) {
        close(log);
    }
    if (!redirected) {
        perror("redirect benchmark log");
        return false;
    }
    setvbuf(stderr, nullptr, _IOLBF, 0);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    return true;
}

static std::vector<char *> cli_arguments() {
    std::vector<char *> args(cli_argv, cli_argv + cli_argc + 1);
    // devicectl forwards its option separator as the first app argument.
    if (cli_argc > 1 && std::strcmp(args[1], "--") == 0) {
        args.erase(args.begin() + 1);
    }
    return args;
}

static int run_benchmark() {
    auto args = cli_arguments();
    if (args.size() == 2) {
        fprintf(stderr, "Supply llama-tts arguments with devicectl device process launch.\n");
        return EXIT_FAILURE;
    }
    if (!open_benchmark_log()) {
        return EXIT_FAILURE;
    }
    fprintf(stderr, "[llama-tts-ios] available memory: %.1f MiB\n", os_proc_available_memory() / bytes_per_mib);
    const auto start = std::chrono::steady_clock::now();
    const int result = llama_tts_main(static_cast<int>(args.size() - 1), args.data());
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    task_vm_info_data_t memory = {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    fprintf(stderr, "[llama-tts-ios] exit status: %d, wall: %.3f s", result, elapsed.count());
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &memory, &count) == KERN_SUCCESS &&
        count >= TASK_VM_INFO_REV3_COUNT) {
        fprintf(stderr, ", peak footprint: %.1f MiB", memory.ledger_phys_footprint_peak / bytes_per_mib);
        fprintf(stderr, ", neural footprint: %lld bytes", (long long) memory.ledger_tag_neural_footprint);
        if (count >= TASK_VM_INFO_REV7_COUNT) {
            fprintf(stderr, ", neural non-footprint peak: %lld bytes",
                    (long long) memory.ledger_tag_neural_nofootprint_peak);
        }
    }
    fprintf(stderr, "\n");
    return result;
}

@interface TTSCliSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(strong, nonatomic) UIWindow * window;
@end

@implementation TTSCliSceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [[UIViewController alloc] init];
    [self.window makeKeyAndVisible];
}
@end

@interface TTSCliAppDelegate : UIResponder <UIApplicationDelegate>
@end

@implementation TTSCliAppDelegate
- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)options {
    application.idleTimerDisabled = YES;
    NSThread * worker = [[NSThread alloc] initWithBlock:^{
        @autoreleasepool {
            exit(run_benchmark());
        }
    }];
    worker.stackSize = worker_stack_size;
    worker.qualityOfService = NSQualityOfServiceUserInitiated;
    [worker start];
    return YES;
}
@end

int main(int argc, char ** argv) {
    cli_argc = argc;
    cli_argv = argv;
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([TTSCliAppDelegate class]));
    }
}
