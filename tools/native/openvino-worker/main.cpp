#include <openvino/openvino.hpp>
#include <openvino/genai/whisper_pipeline.hpp>
#include "worker-helpers.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using trackdub::openvino_worker::direct_device;
using trackdub::openvino_worker::json_number;
using trackdub::openvino_worker::json_string;
using trackdub::openvino_worker::normalize_timestamp;
using trackdub::openvino_worker::read_pcm;

static bool try_device_name(ov::Core& core, const std::string& device, std::string& name) {
    try {
        name = core.get_property(device, ov::device::full_name).as<std::string>();
        return true;
    } catch (const std::exception& error) {
        name.clear();
        std::cerr << "Could not resolve OpenVINO device name for " << device << ": " << error.what() << '\n';
        return false;
    }
}
static int run(const std::vector<fs::path>& args) {
    if (args.size() < 2) throw std::runtime_error("Usage: probe | transcribe MODEL_DIR WAV DEVICE LANGUAGE");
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
    bool timestamps_adjusted = false;
    for (std::size_t i = 0; i < chunk_count; ++i) {
        const auto& chunk = (*result.chunks)[i];
        const auto timestamp = normalize_timestamp(chunk.start_ts, chunk.end_ts, duration);
        if (!timestamp) {
            timestamps_adjusted = true;
            continue;
        }
        timestamps_adjusted = timestamps_adjusted || timestamp->adjusted;
        if (!first) out << ',';
        first = false;
        out << "{\"startSeconds\":" << json_number(timestamp->start_seconds) << ",\"endSeconds\":"
            << json_number(timestamp->end_seconds) << ",\"text\":" << json_string(chunk.text) << '}';
    }
    if (first && chunk_count != 0) throw std::runtime_error("No usable timestamped segments");
    std::cout << out.str() << "],\"timestampsAdjusted\":" << (timestamps_adjusted ? "true" : "false") << "}\n";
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
