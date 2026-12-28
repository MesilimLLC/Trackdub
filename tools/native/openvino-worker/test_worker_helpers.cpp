#include "worker-helpers.hpp"

#include <chrono>
#include <iostream>
#include <limits>
#include <string>

using namespace trackdub::openvino_worker;

static void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static void append_u16(std::string& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<char>(value & 0xff));
    bytes.push_back(static_cast<char>((value >> 8) & 0xff));
}

static void append_u32(std::string& bytes, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
}

static void append_chunk(std::string& body, const std::string& id, const std::string& data, bool pad = true) {
    body.append(id);
    append_u32(body, static_cast<std::uint32_t>(data.size()));
    body.append(data);
    if (pad && data.size() % 2 != 0) body.push_back('\0');
}

static std::string pcm_wave(const std::string& tail = {}) {
    std::string body = "WAVE";
    std::string format;
    append_u16(format, 1);
    append_u16(format, 1);
    append_u32(format, 16000);
    append_u32(format, 32000);
    append_u16(format, 2);
    append_u16(format, 16);
    append_chunk(body, "fmt ", format);
    std::string samples(4, '\0');
    samples[2] = static_cast<char>(0xff);
    samples[3] = static_cast<char>(0x7f);
    append_chunk(body, "data", samples);
    body += tail;

    std::string file = "RIFF";
    append_u32(file, static_cast<std::uint32_t>(body.size()));
    file += body;
    return file;
}

struct TempWave {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("trackdub-openvino-reader-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".wav");

    ~TempWave() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    void write(const std::string& bytes) const {
        std::ofstream output(path, std::ios::binary);
        check(static_cast<bool>(output), "Could not create WAV fixture");
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        check(static_cast<bool>(output), "Could not write WAV fixture");
    }
};

static std::string read_error(const std::string& bytes) {
    TempWave wave;
    wave.write(bytes);
    try {
        (void)read_pcm(wave.path);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    throw std::runtime_error("Malformed WAV was accepted");
}

static void test_wav_chunks() {
    TempWave valid;
    valid.write(pcm_wave());
    check(read_pcm(valid.path).size() == 2, "Valid PCM WAV was rejected");

    std::string incomplete_header = "JUNK";
    incomplete_header.push_back('\x04');
    incomplete_header.push_back('\0');
    incomplete_header.push_back('\0');
    check(read_error(pcm_wave(incomplete_header)) == "Truncated WAV chunk header",
          "Incomplete final chunk header was not rejected");

    std::string unpadded_chunk = "JUNK";
    append_u32(unpadded_chunk, 1);
    unpadded_chunk.push_back('x');
    check(read_error(pcm_wave(unpadded_chunk)) == "Invalid WAV chunk padding",
          "Odd-sized final chunk without padding was not rejected");

    std::string padded_chunk = "JUNK";
    append_u32(padded_chunk, 1);
    padded_chunk.push_back('x');
    padded_chunk.push_back('\0');
    TempWave padded;
    padded.write(pcm_wave(padded_chunk));
    check(read_pcm(padded.path).size() == 2, "Valid padded odd-sized chunk was rejected");
}

static void test_device_and_timestamp_helpers() {
    check(direct_device("CPU") && direct_device("GPU.12") && direct_device("NPU.0"),
          "Direct device allowlist rejected a valid device");
    check(!direct_device("AUTO") && !direct_device("GPU.any"),
          "Direct device allowlist accepted an invalid device");

    const auto clamped = normalize_timestamp(-0.5f, -0.25f, 5.0);
    check(clamped && clamped->start_seconds == 0 && clamped->end_seconds == 0 && clamped->adjusted,
          "Invalid timestamp was not clamped and flagged");
    const auto sentinel = normalize_timestamp(1.0f, -1.0f, 5.0);
    check(sentinel && sentinel->end_seconds == 5.0, "Open-ended timestamp was not bounded to audio duration");
    check(!normalize_timestamp(std::numeric_limits<float>::quiet_NaN(), 1.0f, 5.0),
          "Non-finite timestamp was not rejected");
    const auto normalized = normalize_segments({{std::numeric_limits<double>::quiet_NaN(), 1.0, "drop"},
                                                {1.0, 2.0, "keep"}}, 5.0);
    check(normalized.adjusted && normalized.segments.size() == 1 && normalized.segments[0].text == "keep",
          "Invalid timestamp did not drop only its segment");
    const auto all_invalid = normalize_segments({{std::numeric_limits<double>::infinity(), 1.0, "kept as text"}}, 5.0);
    check(all_invalid.adjusted && all_invalid.segments.empty(),
          "All-invalid timestamps did not preserve successful empty-segment state");
}

static void test_json_utf8() {
    std::string invalid = "text";
    invalid.push_back(static_cast<char>(0xc3));
    const auto escaped = json_string(invalid);
    check(escaped.find("\xef\xbf\xbd") != std::string::npos, "Invalid UTF-8 was not replaced");
    const std::string valid_multibyte("\xe4\xb8\xad", 3);
    check(json_string(valid_multibyte).find(valid_multibyte) != std::string::npos,
          "Valid UTF-8 was not preserved");
    check(json_string(std::string(1, static_cast<char>(0x7f))).find("\\u007f") != std::string::npos,
          "DEL was not escaped");
}

static void test_json_number_precision() {
    const double timestamp = 1234.567891234567;
    const auto serialized = json_number(timestamp);
    check(serialized.find("1234.567891234") == 0, "Long timestamps lost decimal precision");
    check(std::stod(serialized) == timestamp, "Serialized timestamp did not round-trip");
}

int main() {
    try {
        test_wav_chunks();
        test_device_and_timestamp_helpers();
        test_json_utf8();
        test_json_number_precision();
        std::cout << "OpenVINO worker helper tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
