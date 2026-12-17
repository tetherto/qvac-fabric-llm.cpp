// Named functions of a multifunction Core ML bundle, shared by the encoder
// and decoder wrappers.
//
// Apple-only, Objective-C++ header: included by the .mm wrappers under
// PARAKEET_USE_COREML only.

#pragma once

#import <CoreML/CoreML.h>

#include "coreml/parakeet-encoder.h"

#define PARAKEET_COREML_NAMED_FUNCTIONS_OS macOS 15.0, iOS 18.0, *

// Points `config` at one function of a multifunction bundle; false when this
// OS cannot load a named function.
inline bool parakeet_coreml_select_function(MLModelConfiguration * config, const char * function_name) {
    if (!parakeet_coreml_named_functions_available()) return false;
    if (@available(PARAKEET_COREML_NAMED_FUNCTIONS_OS)) {
        config.functionName = [NSString stringWithUTF8String:function_name];
        return true;
    }
    return false;
}
