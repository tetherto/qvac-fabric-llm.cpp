#include "voice_processing_audio.h"

#include <CoreAudio/CoreAudio.h>

#include <climits>
#include <stdexcept>
#include <string>

namespace qvac::conversation::app {
namespace {
constexpr AudioUnitElement speaker_bus = 0;
constexpr AudioUnitElement microphone_bus = 1;

void require_voice_processing(OSStatus result, const char * action) {
    if (result != noErr) throw std::runtime_error(std::string(action) + " (Core Audio status " + std::to_string(result) + ")");
}

AudioStreamBasicDescription mono_float(int rate) {
    AudioStreamBasicDescription format{};
    format.mSampleRate = rate;
    format.mFormatID = kAudioFormatLinearPCM;
    format.mFormatFlags = kAudioFormatFlagsNativeFloatPacked;
    format.mBytesPerPacket = sizeof(float);
    format.mFramesPerPacket = 1;
    format.mBytesPerFrame = sizeof(float);
    format.mChannelsPerFrame = 1;
    format.mBitsPerChannel = sizeof(float) * CHAR_BIT;
    return format;
}

template<class T>
void set_property(AudioUnit unit, AudioUnitPropertyID property, AudioUnitScope scope, AudioUnitElement bus,
                  const T & value, const char * action) {
    require_voice_processing(AudioUnitSetProperty(unit, property, scope, bus, &value, sizeof(value)), action);
}

template<class T>
T output_property(AudioDeviceID device, AudioObjectPropertySelector selector) {
    const AudioObjectPropertyAddress address{selector, kAudioDevicePropertyScopeOutput, kAudioObjectPropertyElementMain};
    T value{};
    UInt32 size = sizeof(value);
    AudioObjectGetPropertyData(device, &address, 0, nullptr, &size, &value);
    return value;
}
}

VoiceProcessingAudio::VoiceProcessingAudio(int sample_rate, void * context,
                                           Capture capture, Playback playback)
    : context_(context), capture_(capture), playback_(playback) {
    AudioComponentDescription description{};
    description.componentType = kAudioUnitType_Output;
    description.componentSubType = kAudioUnitSubType_VoiceProcessingIO;
    description.componentManufacturer = kAudioUnitManufacturer_Apple;
    const auto component = AudioComponentFindNext(nullptr, &description);
    if (!component) throw std::runtime_error("Core Audio voice processing is unavailable");
    require_voice_processing(AudioComponentInstanceNew(component, &unit_), "Open voice-processing audio");
    try {
        configure(sample_rate);
        require_voice_processing(AudioOutputUnitStart(unit_), "Start voice-processing audio");
    } catch (...) {
        close();
        throw;
    }
}

VoiceProcessingAudio::~VoiceProcessingAudio() { close(); }

void VoiceProcessingAudio::close() noexcept {
    AudioOutputUnitStop(unit_);
    AudioUnitUninitialize(unit_);
    AudioComponentInstanceDispose(unit_);
}

void VoiceProcessingAudio::configure(int sample_rate) {
    constexpr UInt32 enabled = 1;
    set_property(unit_, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, microphone_bus, enabled,
                 "Enable voice-processing microphone");
    set_property(unit_, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, speaker_bus, enabled,
                 "Enable voice-processing speaker");
    const auto format = mono_float(sample_rate);
    set_property(unit_, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, microphone_bus,
                 format, "Set voice-processing capture format");
    set_property(unit_, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, speaker_bus,
                 format, "Set voice-processing playback format");
    set_property(unit_, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, speaker_bus,
                 AURenderCallbackStruct{capture_callback, this}, "Set voice-processing input callback");
    set_property(unit_, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, speaker_bus,
                 AURenderCallbackStruct{playback_callback, this}, "Set voice-processing output callback");
    require_voice_processing(AudioUnitInitialize(unit_), "Initialize voice-processing audio");
    UInt32 frames = 0;
    UInt32 size = sizeof(frames);
    require_voice_processing(AudioUnitGetProperty(unit_, kAudioUnitProperty_MaximumFramesPerSlice,
        kAudioUnitScope_Global, speaker_bus, &frames, &size), "Get voice-processing buffer size");
    if (!frames) throw std::runtime_error("Invalid voice-processing buffer size");
    capture_buffer_.resize(frames);
}

OSStatus VoiceProcessingAudio::capture_callback(void * context, AudioUnitRenderActionFlags * flags,
    const AudioTimeStamp * timestamp, UInt32, UInt32 count, AudioBufferList *) noexcept {
    auto & audio = *static_cast<VoiceProcessingAudio *>(context);
    if (count > audio.capture_buffer_.size()) {
        audio.capture_error_.store(kAudioUnitErr_TooManyFramesToProcess);
        return kAudioUnitErr_TooManyFramesToProcess;
    }
    AudioBufferList buffers{1, {{1, static_cast<UInt32>(count * sizeof(float)), audio.capture_buffer_.data()}}};
    const auto result = AudioUnitRender(audio.unit_, flags, timestamp, microphone_bus, count, &buffers);
    if (result == noErr) audio.capture_(audio.context_, static_cast<const float *>(buffers.mBuffers[0].mData), count);
    else audio.capture_error_.store(result);
    return result;
}

OSStatus VoiceProcessingAudio::playback_callback(void * context, AudioUnitRenderActionFlags *,
    const AudioTimeStamp *, UInt32, UInt32 count, AudioBufferList * buffers) noexcept {
    auto & audio = *static_cast<VoiceProcessingAudio *>(context);
    audio.playback_(audio.context_, static_cast<float *>(buffers->mBuffers[0].mData), count);
    return noErr;
}

OSStatus VoiceProcessingAudio::capture_error() const noexcept { return capture_error_.load(); }

double VoiceProcessingAudio::playback_latency() const {
    Float64 unit_latency = 0;
    UInt32 size = sizeof(unit_latency);
    AudioUnitGetProperty(unit_, kAudioUnitProperty_Latency, kAudioUnitScope_Global, speaker_bus, &unit_latency, &size);
    AudioDeviceID device = kAudioObjectUnknown;
    size = sizeof(device);
    AudioUnitGetProperty(unit_, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, speaker_bus, &device, &size);
    if (device == kAudioObjectUnknown) return unit_latency;
    const auto rate = output_property<Float64>(device, kAudioDevicePropertyNominalSampleRate);
    const auto frames = output_property<UInt32>(device, kAudioDevicePropertyBufferFrameSize) +
                        output_property<UInt32>(device, kAudioDevicePropertyLatency) +
                        output_property<UInt32>(device, kAudioDevicePropertySafetyOffset);
    return unit_latency + (rate > 0 ? frames / rate : 0);
}
}
