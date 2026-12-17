#import <Metal/Metal.h>
#import <UIKit/UIKit.h>
#import <dlfcn.h>
#import <fcntl.h>
#import <sys/resource.h>
#import <sys/sysctl.h>
#import <sys/utsname.h>
#import <time.h>
#import <unistd.h>

typedef int (*BenchEntry)(int argumentCount, char **arguments);
typedef void (*BenchExitObserver)(int exitCode);
typedef void (*BenchObserveExit)(BenchExitObserver observer);

static NSString *const WorkDirectoryName = @"speech-bench";
static NSString *const RequestDirectoryName = @"request";
static NSString *const ResultDirectoryName = @"result";
static NSString *const ArgumentsFileName = @"arguments";
static NSString *const RemovalsFileName = @"removals";
static NSString *const DirectoriesFileName = @"directories";
static NSString *const StandardOutputFileName = @"stdout";
static NSString *const StandardErrorFileName = @"stderr";
static NSString *const MeasurementsFileName = @"measurements";
static NSString *const RunRecordFormat = @"run_id %@\n";
static NSString *const OutcomeRecordFormat = @"exit_code %d\nwall_ms %llu\npeak_rss_kib %ld\n";
static NSString *const DeviceRecordFormat =
    @"physical_memory_kib %llu\nthermal_state %ld\nprocessor_count %lu\nsystem_version %@\ndevice_model %@\n"
    @"device_name %@\ncpu_brand %@\nkernel_release %@\ngpu_name %@\n";
static NSString *const NoOutcomeRecord = @"";
static NSString *const NoDeviceRecord = @"";
static NSString *const UnknownDeviceFact = @"";
static NSString *const SimulatorModelVariable = @"SIMULATOR_MODEL_IDENTIFIER";
static const char *const MachineControlName = "hw.machine";
static const char *const ProcessorBrandControlName = "machdep.cpu.brand_string";
static NSString *const ProgramsDirectoryName = @"Frameworks";
static NSString *const ProgramFileExtension = @"bundle";
static NSString *const EntryTableName = @"programs";
static NSString *const EntryTableExtension = @"plist";
static NSString *const UnknownRunIdentifier = @"";
static const char *const ExitObserverSymbol = "bench_observe_exit";
static const char *const ProgramUnavailableFormat = "speech bench host: cannot load program %s: %s\n";
static const char *const MissingEntryReason = "no entry point is listed for it";
static const char FieldTerminator = '\0';
static const int SuccessExitCode = 0;
static const int ProgramUnavailableExitCode = 127;
static const mode_t StreamFileMode = 0644;
static const NSUInteger ProgramStackBytes = 8 * 1024 * 1024;
static const NSUInteger ArgumentListTerminatorCount = 1;
static const uint64_t ProgramNotStarted = 0;
static const uint64_t NanosecondsPerMillisecond = 1000000;
static const uint64_t BytesPerKibibyte = 1024;

static uint64_t programStartNanoseconds = ProgramNotStarted;
static BOOL requestIsDeviceProbe = NO;
static NSString *runIdentifier = nil;

static NSURL *WorkDirectoryURL(void) {
    NSURL *documents = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory inDomains:NSUserDomainMask].firstObject;
    return [documents URLByAppendingPathComponent:WorkDirectoryName isDirectory:YES];
}

static void EnterWorkDirectory(void) {
    NSURL *work = WorkDirectoryURL();
    [NSFileManager.defaultManager createDirectoryAtURL:work withIntermediateDirectories:YES attributes:nil error:nil];
    chdir(work.fileSystemRepresentation);
}

static NSString *FieldOfBytes(const char *bytes, NSUInteger length) {
    NSString *field = [[NSString alloc] initWithBytes:bytes length:length encoding:NSUTF8StringEncoding];
    return field ?: @"";
}

static NSArray<NSString *> *FieldsOfData(NSData *data) {
    NSMutableArray<NSString *> *fields = [NSMutableArray array];
    const char *bytes = data.bytes;
    NSUInteger start = 0;
    for (NSUInteger index = 0; index < data.length; index++) {
        if (bytes[index] != FieldTerminator) {
            continue;
        }
        [fields addObject:FieldOfBytes(bytes + start, index - start)];
        start = index + 1;
    }
    return fields;
}

static NSString *PendingRequestPath(void) {
    NSArray<NSString *> *pending = [NSFileManager.defaultManager contentsOfDirectoryAtPath:RequestDirectoryName error:nil];
    NSString *latest = [pending sortedArrayUsingSelector:@selector(compare:)].lastObject;
    return latest == nil ? nil : [RequestDirectoryName stringByAppendingPathComponent:latest];
}

static NSArray<NSString *> *RequestFields(NSString *request, NSString *fileName) {
    if (request == nil) {
        return @[];
    }
    NSData *data = [NSData dataWithContentsOfFile:[request stringByAppendingPathComponent:fileName]];
    return FieldsOfData(data ?: [NSData data]);
}

static void RemovePaths(NSArray<NSString *> *paths) {
    for (NSString *path in paths) {
        [NSFileManager.defaultManager removeItemAtPath:path error:nil];
    }
}

static void CreateDirectories(NSArray<NSString *> *paths) {
    for (NSString *path in paths) {
        [NSFileManager.defaultManager createDirectoryAtPath:path withIntermediateDirectories:YES attributes:nil error:nil];
    }
}

static void RedirectStream(int descriptor, NSString *fileName) {
    NSString *path = [ResultDirectoryName stringByAppendingPathComponent:fileName];
    int file = open(path.fileSystemRepresentation, O_WRONLY | O_CREAT | O_TRUNC, StreamFileMode);
    if (file < 0) {
        return;
    }
    dup2(file, descriptor);
    close(file);
}

static uint64_t MonotonicNanoseconds(void) {
    return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

static uint64_t ElapsedMilliseconds(uint64_t finishedNanoseconds) {
    if (programStartNanoseconds == ProgramNotStarted) {
        return 0;
    }
    return (finishedNanoseconds - programStartNanoseconds) / NanosecondsPerMillisecond;
}

static long PeakResidentKibibytes(void) {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return (long)((uint64_t)usage.ru_maxrss / BytesPerKibibyte);
}

static void WriteMeasurements(NSString *outcomeRecord) {
    NSString *runRecord = [NSString stringWithFormat:RunRecordFormat, runIdentifier ?: UnknownRunIdentifier];
    NSString *path = [ResultDirectoryName stringByAppendingPathComponent:MeasurementsFileName];
    [[runRecord stringByAppendingString:outcomeRecord] writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil];
}

static void RecordStart(void) {
    WriteMeasurements(NoOutcomeRecord);
}

static NSString *SystemControlString(const char *name) {
    size_t size = 0;
    if (sysctlbyname(name, NULL, &size, NULL, 0) != 0 || size == 0) {
        return UnknownDeviceFact;
    }
    NSMutableData *value = [NSMutableData dataWithLength:size];
    if (sysctlbyname(name, value.mutableBytes, &size, NULL, 0) != 0) {
        return UnknownDeviceFact;
    }
    return [NSString stringWithUTF8String:value.bytes] ?: UnknownDeviceFact;
}

static NSString *DeviceModelIdentifier(void) {
    return NSProcessInfo.processInfo.environment[SimulatorModelVariable] ?: SystemControlString(MachineControlName);
}

static NSString *KernelRelease(void) {
    struct utsname description;
    if (uname(&description) != 0) {
        return UnknownDeviceFact;
    }
    return [NSString stringWithUTF8String:description.release] ?: UnknownDeviceFact;
}

static NSString *GraphicsDeviceName(void) {
    return MTLCreateSystemDefaultDevice().name ?: UnknownDeviceFact;
}

static NSString *DeviceRecord(void) {
    NSProcessInfo *process = NSProcessInfo.processInfo;
    UIDevice *device = UIDevice.currentDevice;
    return [NSString stringWithFormat:DeviceRecordFormat, process.physicalMemory / BytesPerKibibyte, (long)process.thermalState,
                                      (unsigned long)process.activeProcessorCount, device.systemVersion, DeviceModelIdentifier(),
                                      device.name, SystemControlString(ProcessorBrandControlName), KernelRelease(),
                                      GraphicsDeviceName()];
}

static void RecordOutcome(int exitCode) {
    uint64_t wallMilliseconds = ElapsedMilliseconds(MonotonicNanoseconds());
    NSString *outcome = [NSString stringWithFormat:OutcomeRecordFormat, exitCode, wallMilliseconds, PeakResidentKibibytes()];
    WriteMeasurements([outcome stringByAppendingString:requestIsDeviceProbe ? DeviceRecord() : NoDeviceRecord]);
}

static NSString *ProgramPath(NSString *name) {
    NSString *programs = [NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:ProgramsDirectoryName];
    return [programs stringByAppendingPathComponent:[name stringByAppendingPathExtension:ProgramFileExtension]];
}

static NSString *EntrySymbol(NSString *name) {
    NSURL *table = [NSBundle.mainBundle URLForResource:EntryTableName withExtension:EntryTableExtension];
    if (table == nil) {
        return nil;
    }
    return [NSDictionary dictionaryWithContentsOfURL:table][name];
}

static void ObserveProgramExit(void *program) {
    BenchObserveExit observe = (BenchObserveExit)dlsym(program, ExitObserverSymbol);
    if (observe != NULL) {
        observe(RecordOutcome);
    }
}

static void ReportUnavailableProgram(NSString *name, const char *reason) {
    fprintf(stderr, ProgramUnavailableFormat, name.UTF8String, reason);
}

static BenchEntry LoadEntry(NSString *name) {
    NSString *symbol = EntrySymbol(name);
    if (symbol == nil) {
        ReportUnavailableProgram(name, MissingEntryReason);
        return NULL;
    }
    void *program = dlopen(ProgramPath(name).fileSystemRepresentation, RTLD_NOW | RTLD_LOCAL);
    if (program == NULL) {
        ReportUnavailableProgram(name, dlerror());
        return NULL;
    }
    ObserveProgramExit(program);
    return (BenchEntry)dlsym(program, symbol.UTF8String);
}

static char **CopyArguments(NSArray<NSString *> *arguments) {
    char **copies = calloc(arguments.count + ArgumentListTerminatorCount, sizeof(char *));
    for (NSUInteger index = 0; index < arguments.count; index++) {
        copies[index] = strdup(arguments[index].UTF8String);
    }
    return copies;
}

static int RunProgram(NSArray<NSString *> *arguments) {
    BenchEntry entry = LoadEntry(arguments.firstObject);
    if (entry == NULL) {
        return ProgramUnavailableExitCode;
    }
    char **copies = CopyArguments(arguments);
    programStartNanoseconds = MonotonicNanoseconds();
    return entry((int)arguments.count, copies);
}

static void ServeRequest(void) {
    EnterWorkDirectory();
    NSString *request = PendingRequestPath();
    NSArray<NSString *> *removals = RequestFields(request, RemovalsFileName);
    NSArray<NSString *> *directories = RequestFields(request, DirectoriesFileName);
    NSArray<NSString *> *arguments = RequestFields(request, ArgumentsFileName);
    runIdentifier = request.lastPathComponent;
    requestIsDeviceProbe = arguments.count == 0;
    RemovePaths([removals arrayByAddingObject:RequestDirectoryName]);
    CreateDirectories([directories arrayByAddingObject:ResultDirectoryName]);
    RecordStart();
    RedirectStream(STDOUT_FILENO, StandardOutputFileName);
    RedirectStream(STDERR_FILENO, StandardErrorFileName);
    int exitCode = requestIsDeviceProbe ? SuccessExitCode : RunProgram(arguments);
    RecordOutcome(exitCode);
    exit(exitCode);
}

@interface BenchSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@end

@implementation BenchSceneDelegate

- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    if (![scene isKindOfClass:[UIWindowScene class]]) {
        return;
    }
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [[UIViewController alloc] init];
    self.window.rootViewController.view.backgroundColor = UIColor.systemBackgroundColor;
    [self.window makeKeyAndVisible];
}

@end

@interface BenchAppDelegate : UIResponder <UIApplicationDelegate>
@end

@implementation BenchAppDelegate

- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)launchOptions {
    application.idleTimerDisabled = YES;
    [self startProgramThread];
    return YES;
}

- (void)startProgramThread {
    NSThread *thread = [[NSThread alloc] initWithBlock:^{
        ServeRequest();
    }];
    thread.stackSize = ProgramStackBytes;
    thread.qualityOfService = NSQualityOfServiceUserInteractive;
    [thread start];
}

@end

int main(int argumentCount, char *arguments[]) {
    @autoreleasepool {
        return UIApplicationMain(argumentCount, arguments, nil, NSStringFromClass([BenchAppDelegate class]));
    }
}
