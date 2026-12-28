#include <openvino/openvino.hpp>
#include <openvino/genai/whisper_pipeline.hpp>
#include <openvino/genai/automatic_speech_recognition/pipeline.hpp>
#include <openvino/genai/automatic_speech_recognition/forced_aligner.hpp>
#include "worker-helpers.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using trackdub::openvino_worker::alignment_language;
using trackdub::openvino_worker::ascii_arg;
using trackdub::openvino_worker::coverage_normalize;
using trackdub::openvino_worker::direct_device;
using trackdub::openvino_worker::json_number;
using trackdub::openvino_worker::json_string;
using trackdub::openvino_worker::normalize_segments;
using trackdub::openvino_worker::TimestampedSegment;
using trackdub::openvino_worker::read_pcm;
using trackdub::openvino_worker::utf8_sequence_length;
using trackdub::openvino_worker::word_span;

static void require_utf8(const std::string& value, const char* error) {
    for (std::size_t i = 0; i < value.size();) {
        const std::size_t width = static_cast<unsigned char>(value[i]) < 0x80
            ? 1 : utf8_sequence_length(value, i);
        if (width == 0) throw std::runtime_error(error);
        i += width;
    }
}

static ov::AnyMap qwen_properties(const std::vector<fs::path>& args, const std::string& device) {
    if (args.size() == 7) return {};
    if (args.size() != 8) throw std::runtime_error("Unexpected extra Qwen arguments");
    if (device != "CPU") throw std::runtime_error("Optional thread count is CPU-only");
    const auto raw = ascii_arg(args[7]);
    if (raw.empty() || raw.size() > 3 ||
        !std::all_of(raw.begin(), raw.end(), [](char c) { return c >= '0' && c <= '9'; }))
        throw std::runtime_error("Invalid CPU thread count");
    const auto threads = std::stoi(raw);
    if (threads < 1 || threads > 256) throw std::runtime_error("CPU threads must be 1-256");
    return {ov::inference_num_threads(threads)};
}

static std::string requested_threads(const std::vector<fs::path>& args) {
    return args.size() == 8 ? std::to_string(std::stoi(ascii_arg(args[7]))) : "null";
}

static double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

static bool try_device_name(ov::Core& core, const std::string& device, std::string& name) {
    try {
        name = core.get_property(device, ov::device::full_name);
        return true;
    } catch (const std::exception& error) {
        name.clear();
        std::cerr << "Could not resolve OpenVINO device name for " << device << ": " << error.what() << '\n';
        return false;
    }
}

static int emit_aligned_words(ov::Core& core, const std::string& device, const std::string& code,
                              const std::string& text, const std::vector<ov::genai::ASRDecodedResultChunk>& words,
                              double duration, double init_ms, const std::string& asr_ms,
                              double align_ms, const std::string& mode, const std::string& threads) {
    if (words.empty()) throw std::runtime_error("Forced aligner returned no timestamps");
    const std::string normalized_text = coverage_normalize(text);
    if (normalized_text.empty()) throw std::runtime_error("Transcript has no alignable content");
    std::string aligned_text;
    for (const auto& word : words) aligned_text += word.text;
    if (coverage_normalize(aligned_text) != normalized_text)
        throw std::runtime_error("Forced aligner words do not cover the transcript");

    std::string device_name;
    const bool device_name_resolved = try_device_name(core, device, device_name);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\"runtimeVersion\":" << json_string(ov::get_openvino_version().buildNumber)
        << ",\"requestedDevice\":" << json_string(device)
        << ",\"deviceName\":" << json_string(device_name)
        << ",\"deviceNameResolved\":" << (device_name_resolved ? "true" : "false")
        << ",\"executionVerificationLevel\":\"SelectedDeviceOnly\",\"language\":" << json_string(code)
        << ",\"timingSource\":\"qwen3-forced-aligner\",\"mode\":" << json_string(mode)
        << ",\"cpuThreadsRequested\":" << threads
        << ",\"initMs\":" << json_number(init_ms) << ",\"asrMs\":" << asr_ms
        << ",\"alignmentMs\":" << json_number(align_ms)
        << ",\"text\":" << json_string(text) << ",\"words\":[";
    bool first = true;
    bool timestamps_adjusted = false;
    double previous_end = 0;
    for (const auto& word : words) {
        // Invalid spans fail; an end past the audio duration is clamped to it
        // and flagged. Missing timestamps are never invented.
        const auto span = word_span(word.start_ts, word.end_ts, previous_end, duration, word.text);
        if (!span) throw std::runtime_error("Forced aligner returned invalid or non-monotonic word timestamps");
        timestamps_adjusted = timestamps_adjusted || span->adjusted;
        if (!first) out << ',';
        first = false;
        out << "{\"startSeconds\":" << json_number(span->start) << ",\"endSeconds\":" << json_number(span->end)
            << ",\"text\":" << json_string(word.text) << '}';
        previous_end = span->end;
    }
    std::cout << out.str() << "],\"timestampsAdjusted\":" << (timestamps_adjusted ? "true" : "false") << "}\n";
    return 0;
}

static int transcribe_qwen(const std::vector<fs::path>& args, ov::Core& core,
                           const std::vector<std::string>& devices) {
    if (args.size() != 7 && args.size() != 8)
        throw std::runtime_error("Usage: transcribe-qwen ASR_DIR ALIGNER_DIR WAV DEVICE LANGUAGE [CPU_THREADS]");
    const std::string device = ascii_arg(args[5]);
    if (!direct_device(device) || std::find(devices.begin(), devices.end(), device) == devices.end())
        throw std::runtime_error("Requested direct OpenVINO device is unavailable");
    const std::string code = ascii_arg(args[6]);
    const std::string language = alignment_language(code);
    const auto props = qwen_properties(args, device);
    // Fail fast on a missing aligner export before the slow ASR model load.
    if (!fs::is_directory(args[3])) throw std::runtime_error("Forced aligner directory not found");
    const auto audio = read_pcm(args[4], 300u * 32000u);
    const double duration = static_cast<double>(audio.size()) / 16000.0;
    double init_ms = 0;
    std::string transcript;
    double asr_ms = 0;
    {
        const auto initialized = Clock::now();
        ov::genai::ASRPipeline pipeline(args[2], device, props);
        const auto started = Clock::now();
        init_ms += elapsed_ms(initialized, started);
        auto config = pipeline.get_generation_config();
        config.language = language;
        auto result = pipeline.generate(audio, config);
        asr_ms = elapsed_ms(started, Clock::now());
        if (result.texts.size() != 1 || result.texts.front().find_first_not_of(" \t\r\n") == std::string::npos)
            throw std::runtime_error("No final Qwen transcription");
        transcript = result.texts.front();
    }
    require_utf8(transcript, "Invalid UTF-8 in Qwen ASR output");
    // The ASR pipeline is out of scope here, so only one model is resident at a time.
    const auto aligner_init_started = Clock::now();
    ov::genai::ASRForcedAligner aligner(args[3], device, props);
    const auto align_started = Clock::now();
    init_ms += elapsed_ms(aligner_init_started, align_started);
    auto words = aligner.align(audio, transcript, ov::genai::language(language));
    const auto alignment_ms = elapsed_ms(align_started, Clock::now());
    return emit_aligned_words(core, device, code, transcript, words, duration, init_ms,
                              json_number(asr_ms), alignment_ms, "transcribe-and-align",
                              requested_threads(args));
}

static int align_qwen(const std::vector<fs::path>& args, ov::Core& core,
                      const std::vector<std::string>& devices) {
    if (args.size() != 7 && args.size() != 8)
        throw std::runtime_error("Usage: align-qwen ALIGNER_DIR WAV DEVICE LANGUAGE TRANSCRIPT_FILE [CPU_THREADS]");
    const std::string device = ascii_arg(args[4]);
    if (!direct_device(device) || std::find(devices.begin(), devices.end(), device) == devices.end())
        throw std::runtime_error("Requested direct OpenVINO device is unavailable");
    const std::string code = ascii_arg(args[5]);
    const auto language = alignment_language(code);
    const auto props = qwen_properties(args, device);
    const auto length = fs::file_size(args[6]);
    if (length == 0 || length > 65536) throw std::runtime_error("Transcript file must contain 1-65536 bytes");
    std::ifstream input(args[6], std::ios::binary);
    std::string transcript(static_cast<size_t>(length), '\0');
    if (!input.read(transcript.data(), static_cast<std::streamsize>(length)))
        throw std::runtime_error("Cannot read transcript");
    if (transcript.rfind("\xef\xbb\xbf", 0) == 0) transcript.erase(0, 3);
    if (transcript.find_first_not_of(" \t\r\n") == std::string::npos || transcript.find('\0') != std::string::npos)
        throw std::runtime_error("Invalid transcript");
    require_utf8(transcript, "Invalid UTF-8 in transcript file");
    if (!fs::is_directory(args[2])) throw std::runtime_error("Forced aligner directory not found");
    const auto audio = read_pcm(args[3], 300u * 32000u);
    const double duration = static_cast<double>(audio.size()) / 16000.0;
    const auto initialized = Clock::now();
    ov::genai::ASRForcedAligner aligner(args[2], device, props);
    const auto started = Clock::now();
    auto words = aligner.align(audio, transcript, ov::genai::language(language));
    const auto alignment_ms = elapsed_ms(started, Clock::now());
    return emit_aligned_words(core, device, code, transcript, words, duration,
                              elapsed_ms(initialized, started), "null", alignment_ms, "align-only",
                              requested_threads(args));
}

static int run(const std::vector<fs::path>& args) {
    if (args.size() < 2) throw std::runtime_error("Usage: probe | transcribe MODEL_DIR WAV DEVICE LANGUAGE | transcribe-qwen ASR_DIR ALIGNER_DIR WAV DEVICE LANGUAGE [CPU_THREADS] | align-qwen ALIGNER_DIR WAV DEVICE LANGUAGE TRANSCRIPT_FILE [CPU_THREADS]");
    const auto version = ov::get_openvino_version();
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (args[1] == "probe" && args.size() == 2) {
        std::ostringstream out;
        out << "{\"runtimeVersion\":" << json_string(version.buildNumber) << ",\"devices\":[";
        bool first = true;
        for (const auto& device : devices) {
            if (!first) out << ',';
            first = false;
            std::string name;
            const bool name_resolved = try_device_name(core, device, name);
            out << "{\"id\":" << json_string(device) << ",\"name\":" << json_string(name)
                << ",\"nameResolved\":" << (name_resolved ? "true" : "false") << '}';
        }
        std::cout << out.str() << "]}\n";
        return 0;
    }
    if (args[1] == "transcribe-qwen") return transcribe_qwen(args, core, devices);
    if (args[1] == "align-qwen") return align_qwen(args, core, devices);
    if (args[1] != "transcribe" || args.size() != 6) throw std::runtime_error("Invalid command");
    const std::string device = args[4].string();
    const std::string language = args[5].string();
    if (!direct_device(device) || std::find(devices.begin(),devices.end(),device)==devices.end())
        throw std::runtime_error("Requested direct OpenVINO device is unavailable");
    if (language != "auto" && (language.size()<2 || language.size()>3 ||
        !std::all_of(language.begin(),language.end(),[](char c){return c>='a' && c<='z';})))
        throw std::runtime_error("Invalid language code");
    const auto audio = read_pcm(args[3]);
    const double duration = static_cast<double>(audio.size()) / 16000.0;
    const auto initialized = Clock::now();
    ov::genai::WhisperGenerationConfig config(args[2] / "generation_config.json");
    const bool is_multilingual = config.is_multilingual;
    if (is_multilingual) {
        if (language != "auto") config.language = "<|" + language + "|>";
        config.task = "transcribe";
    } else if (language != "auto" && language != "en") {
        throw std::runtime_error("English-only Whisper model requires en or auto");
    }
    config.return_timestamps = true;
    ov::genai::WhisperPipeline pipeline(args[2], device);
    const auto started = Clock::now();
    auto result = pipeline.generate(audio, config);
    const auto ended = Clock::now();
    const std::string text = result.texts.empty() ? std::string() : result.texts.front();
    std::string device_name;
    const bool device_name_resolved = try_device_name(core, device, device_name);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\"runtimeVersion\":" << json_string(version.buildNumber)
        << ",\"requestedDevice\":" << json_string(device)
        << ",\"deviceName\":" << json_string(device_name)
        << ",\"deviceNameResolved\":" << (device_name_resolved ? "true" : "false")
        << ",\"executionVerificationLevel\":\"SelectedDeviceOnly\",\"language\":" << json_string(result.language)
        << ",\"initMs\":" << json_number(std::chrono::duration<double,std::milli>(started-initialized).count())
        << ",\"inferenceMs\":" << json_number(std::chrono::duration<double,std::milli>(ended-started).count())
        << ",\"text\":" << json_string(text) << ",\"segments\":[";
    bool first = true;
    const std::size_t chunk_count = result.chunks ? result.chunks->size() : 0;
    std::vector<TimestampedSegment> raw_segments;
    raw_segments.reserve(chunk_count);
    for (std::size_t i = 0; i < chunk_count; ++i) {
        const auto& chunk = (*result.chunks)[i];
        raw_segments.push_back({chunk.start_ts, chunk.end_ts, chunk.text});
    }
    const auto segments = normalize_segments(raw_segments, duration);
    for (const auto& segment : segments.segments) {
        if (!first) out << ',';
        first = false;
        out << "{\"startSeconds\":" << json_number(segment.start_seconds) << ",\"endSeconds\":"
            << json_number(segment.end_seconds) << ",\"text\":" << json_string(segment.text) << '}';
    }
    std::cout << out.str() << "],\"timestampsAdjusted\":" << (segments.adjusted ? "true" : "false") << "}\n";
    return 0;
}
#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    const std::vector<fs::path> args(argv, argv+argc);
    return run(args);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
