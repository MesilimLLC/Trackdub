#include <openvino/openvino.hpp>
#include <openvino/genai/whisper_pipeline.hpp>
#include <openvino/genai/automatic_speech_recognition/pipeline.hpp>
#include <openvino/genai/automatic_speech_recognition/forced_aligner.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

// Return the width of a valid non-ASCII UTF-8 sequence, or zero.
static size_t utf8_sequence_width(const std::string& value, size_t i) {
    const auto lead = static_cast<unsigned char>(value[i]);
    if (lead < 0xC2 || lead > 0xF4) return 0;
    const size_t width = lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    if (width > value.size() - i) return 0;
    const auto second = static_cast<unsigned char>(value[i + 1]);
    if ((lead == 0xE0 && second < 0xA0) || (lead == 0xED && second >= 0xA0) ||
        (lead == 0xF0 && second < 0x90) || (lead == 0xF4 && second >= 0x90))
        return 0;
    for (size_t j = 1; j < width; ++j) {
        if ((static_cast<unsigned char>(value[i + j]) & 0xC0) != 0x80) return 0;
    }
    return width;
}

static void require_utf8(const std::string& value, const char* error) {
    for (size_t i = 0; i < value.size();) {
        const size_t width = static_cast<unsigned char>(value[i]) < 0x80
            ? 1 : utf8_sequence_width(value, i);
        if (width == 0) throw std::runtime_error(error);
        i += width;
    }
}

static std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (size_t i = 0; i < value.size();) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        if (c == '"' || c == '\\') { out << '\\' << static_cast<char>(c); ++i; }
        else if (c < 32) { out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(c) << std::dec; ++i; }
        else if (c < 0x80) { out << static_cast<char>(c); ++i; }
        else {
            const auto len = utf8_sequence_width(value, i);
            if (len == 0) throw std::runtime_error("Invalid UTF-8 in model output");
            out.write(value.data()+i, len);
            i += len;
        }
    }
    out << '"';
    return out.str();
}
static uint32_t le(const unsigned char* b, size_t n) {
    uint32_t value = 0;
    for (size_t i = 0; i < n; ++i) value |= uint32_t(b[i]) << (8*i);
    return value;
}
static void read_exact(std::ifstream& in, unsigned char* bytes, size_t n) {
    if (!in.read(reinterpret_cast<char*>(bytes), static_cast<std::streamsize>(n)))
        throw std::runtime_error("Truncated WAV");
}
static std::string fourcc(const unsigned char* bytes) {
    return std::string(reinterpret_cast<const char*>(bytes), 4);
}
static std::vector<float> read_pcm(const fs::path& path, uint32_t max_data_bytes = 115200000u) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open WAV");
    const auto size = fs::file_size(path);
    unsigned char header[12];
    read_exact(in, header, sizeof(header));
    if (fourcc(header) != "RIFF" || fourcc(header + 8) != "WAVE")
        throw std::runtime_error("Expected RIFF/WAVE");
    const uint64_t end = uint64_t(le(header + 4, 4)) + 8;
    if (end > size || end < 12) throw std::runtime_error("Invalid RIFF size");
    bool format_ok = false;
    std::vector<float> samples;
    while (static_cast<uint64_t>(in.tellg()) + 8 <= end) {
        unsigned char ch[8];
        read_exact(in, ch, sizeof(ch));
        const uint32_t n = le(ch + 4, 4);
        const uint64_t start = static_cast<uint64_t>(in.tellg());
        const uint64_t next = start + n + (n & 1u);
        if (next > end) throw std::runtime_error("Invalid WAV chunk size");
        if (fourcc(ch) == "fmt ") {
            if (n < 16) throw std::runtime_error("Invalid WAV format");
            unsigned char fmt[16];
            read_exact(in, fmt, 16);
            format_ok = le(fmt,2)==1 && le(fmt+2,2)==1 && le(fmt+4,4)==16000 &&
                le(fmt+8,4)==32000 && le(fmt+12,2)==2 && le(fmt+14,2)==16;
            if (!format_ok) throw std::runtime_error("Expected mono PCM16 at 16000 Hz");
        } else if (fourcc(ch) == "data") {
            if (!format_ok || !samples.empty() || n == 0 || n%2 || n > max_data_bytes)
                throw std::runtime_error("Invalid or oversized PCM data");
            std::vector<unsigned char> raw(n);
            read_exact(in, raw.data(), raw.size());
            samples.reserve(n/2);
            for (size_t i=0; i<raw.size(); i+=2) {
                const int value = static_cast<int>(le(raw.data()+i,2));
                samples.push_back(static_cast<float>(value >= 32768 ? value-65536 : value) / 32768.0f);
            }
        }
        in.seekg(static_cast<std::streamoff>(next), std::ios::beg);
    }
    if (samples.empty()) throw std::runtime_error("No PCM samples");
    return samples;
}
static bool direct_device(const std::string& device) {
    if (device == "CPU" || device == "GPU" || device == "NPU") return true;
    if (device.rfind("GPU.",0) != 0 && device.rfind("NPU.",0) != 0) return false;
    return device.size()>4 && std::all_of(device.begin()+4,device.end(),[](char c){return c>='0' && c<='9';});
}
static std::string alignment_language(const std::string& code) {
    static const std::map<std::string, std::string> supported = {
        {"zh", "Chinese"}, {"en", "English"}, {"yue", "Cantonese"},
        {"fr", "French"}, {"de", "German"}, {"it", "Italian"},
        {"ja", "Japanese"}, {"ko", "Korean"}, {"pt", "Portuguese"},
        {"ru", "Russian"}, {"es", "Spanish"}
    };
    const auto it = supported.find(code);
    if (it == supported.end())
        throw std::runtime_error("Unsupported Qwen forced-alignment language; pass an explicit supported ISO code");
    return it->second;
}

static ov::AnyMap qwen_properties(const std::vector<fs::path>& args, const std::string& device) {
    if (args.size() == 7) return {};
    if (args.size() != 8 || device != "CPU")
        throw std::runtime_error("Optional thread count is CPU-only");
    const auto raw = args[7].generic_string();
    if (raw.empty() || raw.size() > 3 || !std::all_of(raw.begin(), raw.end(), [](char c){return c >= '0' && c <= '9';}))
        throw std::runtime_error("Invalid CPU thread count");
    const auto threads = std::stoi(raw);
    if (threads < 1 || threads > 256) throw std::runtime_error("CPU threads must be 1-256");
    return {ov::inference_num_threads(threads)};
}

static int emit_aligned_words(ov::Core& core, const std::string& device, const std::string& code,
                              const std::string& text, const std::vector<ov::genai::ASRDecodedResultChunk>& words,
                              double duration, double init_ms, const std::string& asr_ms,
                              double align_ms, const std::string& mode, const std::string& threads) {
    if (words.empty()) throw std::runtime_error("Forced aligner returned no timestamps");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\"runtimeVersion\":" << json_string(ov::get_openvino_version().buildNumber)
        << ",\"requestedDevice\":" << json_string(device)
        << ",\"deviceName\":" << json_string(core.get_property(device, ov::device::full_name))
        << ",\"executionVerificationLevel\":\"SelectedDeviceOnly\",\"language\":" << json_string(code)
        << ",\"timingSource\":\"qwen3-forced-aligner\",\"mode\":" << json_string(mode)
        << ",\"cpuThreadsRequested\":" << threads
        << ",\"initMs\":" << init_ms << ",\"asrMs\":" << asr_ms << ",\"alignmentMs\":" << align_ms
        << ",\"text\":" << json_string(text) << ",\"words\":[";
    bool first = true;
    double previous_end = 0;
    for (const auto& word : words) {
        const double start = word.start_ts;
        const double end = word.end_ts;
        if (!std::isfinite(start) || !std::isfinite(end) || start < 0 || end < start ||
            end > duration + .08 || start + .001 < previous_end ||
            word.text.find_first_not_of(" \t\r\n") == std::string::npos)
            throw std::runtime_error("Forced aligner returned invalid or non-monotonic word timestamps");
        if (!first) out << ',';
        first = false;
        out << "{\"startSeconds\":" << start << ",\"endSeconds\":" << end
            << ",\"text\":" << json_string(word.text) << '}';
        previous_end = end;
    }
    std::cout << out.str() << "]}\n";
    return 0;
}

static double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double,std::milli>(end-start).count();
}

static int transcribe_qwen(const std::vector<fs::path>& args, ov::Core& core,
                           const std::vector<std::string>& devices) {
    if (args.size() != 7 && args.size() != 8)
        throw std::runtime_error("Usage: transcribe-qwen ASR_DIR ALIGNER_DIR WAV DEVICE LANGUAGE [CPU_THREADS]");
    const std::string device = args[5].generic_string();
    if (!direct_device(device) || std::find(devices.begin(), devices.end(), device) == devices.end())
        throw std::runtime_error("Requested direct OpenVINO device is unavailable");
    const std::string code = args[6].generic_string();
    const std::string language = alignment_language(code);
    const auto props = qwen_properties(args, device);
    const auto audio = read_pcm(args[4], 300u * 32000u);
    const double duration = static_cast<double>(audio.size()) / 16000.0;
    // Release ASR weights before loading the aligner. Keep initialization and
    // inference timing separate even though the two sessions are sequential.
    const auto initialized = Clock::now();
    std::string transcript;
    double init_ms = 0, asr_ms = 0;
    {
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
    const auto aligner_initializing = Clock::now();
    ov::genai::ASRForcedAligner aligner(args[3], device, props);
    const auto align_started = Clock::now();
    init_ms += elapsed_ms(aligner_initializing, align_started);
    auto words = aligner.align(audio, transcript, ov::genai::language(language));
    const auto ended = Clock::now();
    std::ostringstream asr_value;
    asr_value.imbue(std::locale::classic());
    asr_value << asr_ms;
    return emit_aligned_words(core, device, code, transcript, words, duration,
                              init_ms, asr_value.str(), elapsed_ms(align_started, ended),
                              "transcribe-and-align",args.size()==8 ? std::to_string(std::stoi(args[7].generic_string())) : "null");
}

static int align_qwen(const std::vector<fs::path>& args, ov::Core& core,
                      const std::vector<std::string>& devices) {
    if (args.size() != 7 && args.size() != 8)
        throw std::runtime_error("Usage: align-qwen ALIGNER_DIR WAV DEVICE LANGUAGE TRANSCRIPT_FILE [CPU_THREADS]");
    const auto device = args[4].generic_string();
    if (!direct_device(device) || std::find(devices.begin(),devices.end(),device)==devices.end())
        throw std::runtime_error("Requested direct OpenVINO device is unavailable");
    const auto code = args[5].generic_string();
    const auto language = alignment_language(code);
    const auto props = qwen_properties(args, device);
    // Known, edited or cached transcript: never re-run ASR or load its weights.
    const auto length = fs::file_size(args[6]);
    if (length == 0 || length > 65536) throw std::runtime_error("Transcript file must contain 1-65536 bytes");
    std::ifstream input(args[6],std::ios::binary);
    std::string text(static_cast<size_t>(length),'\0');
    if (!input.read(text.data(),static_cast<std::streamsize>(length))) throw std::runtime_error("Cannot read transcript");
    if (text.rfind("\xef\xbb\xbf",0)==0) text.erase(0,3);
    if (text.find_first_not_of(" \t\r\n")==std::string::npos || text.find('\0')!=std::string::npos)
        throw std::runtime_error("Invalid transcript");
    require_utf8(text, "Invalid UTF-8 in transcript file");
    const auto audio = read_pcm(args[3], 300u * 32000u);
    const double duration = static_cast<double>(audio.size()) / 16000.0;
    const auto initialized = Clock::now();
    ov::genai::ASRForcedAligner aligner(args[2], device, props);
    const auto started = Clock::now();
    auto words = aligner.align(audio, text, ov::genai::language(language));
    const auto ended = Clock::now();
    return emit_aligned_words(core,device,code,text,words,duration,elapsed_ms(initialized,started),
                              "null",elapsed_ms(started,ended),"align-only",
                              args.size()==8 ? std::to_string(std::stoi(args[7].generic_string())) : "null");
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
            out << "{\"id\":" << json_string(device) << ",\"name\":" << json_string(core.get_property(device,ov::device::full_name)) << '}';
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
    ov::genai::WhisperPipeline pipeline(args[2], device);
    const auto started = Clock::now();
    bool is_multilingual = true;
    {
        std::ifstream config_in(args[2] / "config.json");
        if (config_in) {
            std::string content((std::istreambuf_iterator<char>(config_in)), std::istreambuf_iterator<char>());
            const size_t key_pos = content.find("\"is_multilingual\"");
            if (key_pos != std::string::npos) {
                const size_t colon_pos = content.find(':', key_pos);
                if (colon_pos != std::string::npos) {
                    const size_t val_pos = content.find_first_not_of(" \t\r\n", colon_pos + 1);
                    if (val_pos != std::string::npos && content.compare(val_pos, 5, "false") == 0)
                        is_multilingual = false;
                }
            }
        }
    }
    ov::genai::WhisperGenerationConfig config(args[2] / "generation_config.json");
    if (is_multilingual) {
        if (language != "auto") config.language = "<|" + language + "|>";
        config.task = "transcribe";
    } else if (language != "auto" && language != "en") {
        throw std::runtime_error("English-only Whisper model requires en or auto");
    }
    config.return_timestamps = true;
    auto result = pipeline.generate(audio, config);
    const auto ended = Clock::now();
    if (result.texts.empty() || result.texts.front().empty() || !result.chunks || result.chunks->empty())
        throw std::runtime_error("No final transcription");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\"runtimeVersion\":" << json_string(version.buildNumber)
        << ",\"requestedDevice\":" << json_string(device)
        << ",\"deviceName\":" << json_string(core.get_property(device,ov::device::full_name))
        << ",\"executionVerificationLevel\":\"SelectedDeviceOnly\",\"language\":" << json_string(result.language)
        << ",\"initMs\":" << std::chrono::duration<double,std::milli>(started-initialized).count()
        << ",\"inferenceMs\":" << std::chrono::duration<double,std::milli>(ended-started).count()
        << ",\"text\":" << json_string(result.texts.front()) << ",\"segments\":[";
    bool first = true;
    for (const auto& chunk : *result.chunks) {
        if (!std::isfinite(chunk.start_ts) || !std::isfinite(chunk.end_ts) || chunk.start_ts < 0 ||
            chunk.start_ts > duration + .08 || (chunk.end_ts != -1 && chunk.end_ts < chunk.start_ts))
            throw std::runtime_error("Invalid timestamp");
        const double start = std::min(duration,static_cast<double>(chunk.start_ts));
        const double end = chunk.end_ts == -1 ? duration : std::min(duration,static_cast<double>(chunk.end_ts));
        if (!first) out << ',';
        first = false;
        out << "{\"startSeconds\":" << start << ",\"endSeconds\":" << end << ",\"text\":" << json_string(chunk.text) << '}';
    }
    std::cout << out.str() << "]}\n";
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
