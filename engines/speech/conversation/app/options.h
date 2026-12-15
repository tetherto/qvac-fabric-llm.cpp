#pragma once
#include "audio.h"
#include "conversation/amphionlive_barge_in.h"
#include "conversation/adapters.h"
#include <string>

namespace qvac::conversation::app {
struct Options {
    RecognizerConfig recognizer;
    LanguageModelConfig language_model;
    SynthesizerConfig synthesizer;
    PipelineConfig pipeline;
    CaptureOptions capture;
    AmphionLiveConfig amphionlive;
    std::string input_wav, output_wav, text;
    std::string tool_workspace;
    std::string tool_replace_document;
    std::string reply_language = "speech";
    std::string playback_feedback = "segment";
    std::string speech_vad_model;
    int playback_device = -1;
    int turns = 0;
    bool play = true, help = false, list_devices = false, verbose = false;
    bool events_json = false, control_stdin = false;
    bool interruption = true;
    bool assistant_interruption = false;
    bool desktop_tools = false;
    bool asr_fast_final = false;
};
Options parse_options(int argc, const char * const * argv);
std::string usage();
}
