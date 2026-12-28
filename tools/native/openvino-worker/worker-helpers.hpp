#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace trackdub::openvino_worker {

inline std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (std::size_t i = 0; i < value.size();) {
        const auto c = static_cast<unsigned char>(value[i]);
        if (c == '"' || c == '\\') {
            out << '\\' << static_cast<char>(c);
            ++i;
        } else if (c < 32 || c == 127) {
            out << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                << static_cast<unsigned>(c) << std::dec;
            ++i;
        } else if (c < 128) {
            out << static_cast<char>(c);
            ++i;
        } else {
            std::size_t length = 0;
            unsigned char second_min = 0x80;
            unsigned char second_max = 0xbf;
            if (c >= 0xc2 && c <= 0xdf) length = 2;
            else if (c >= 0xe0 && c <= 0xef) {
                length = 3;
                if (c == 0xe0) second_min = 0xa0;
                if (c == 0xed) second_max = 0x9f;
            } else if (c >= 0xf0 && c <= 0xf4) {
                length = 4;
                if (c == 0xf0) second_min = 0x90;
                if (c == 0xf4) second_max = 0x8f;
            }
            bool valid = length != 0 && i + length <= value.size();
            if (valid) {
                const auto second = static_cast<unsigned char>(value[i + 1]);
                valid = second >= second_min && second <= second_max;
                for (std::size_t j = 2; valid && j < length; ++j) {
                    const auto continuation = static_cast<unsigned char>(value[i + j]);
                    valid = continuation >= 0x80 && continuation <= 0xbf;
                }
            }
            if (valid) {
                out.write(value.data() + i, static_cast<std::streamsize>(length));
                i += length;
            } else {
                out << "\xef\xbf\xbd";
                ++i;
            }
        }
    }
    out << '"';
    return out.str();
}

inline std::string json_number(double value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    return out.str();
}

inline std::uint32_t read_le(const unsigned char* bytes, std::size_t count) {
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < count; ++i) value |= std::uint32_t(bytes[i]) << (8 * i);
    return value;
}

inline void read_exact(std::ifstream& input, unsigned char* bytes, std::size_t count) {
    if (!input.read(reinterpret_cast<char*>(bytes), static_cast<std::streamsize>(count)))
        throw std::runtime_error("Truncated WAV");
}

inline std::string fourcc(const unsigned char* bytes) {
    return std::string(reinterpret_cast<const char*>(bytes), 4);
}

inline std::vector<float> read_pcm(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open WAV");
    const auto size = std::filesystem::file_size(path);
    unsigned char header[12];
    read_exact(input, header, sizeof(header));
    if (fourcc(header) != "RIFF" || fourcc(header + 8) != "WAVE")
        throw std::runtime_error("Expected RIFF/WAVE");
    const std::uint64_t end = std::uint64_t(read_le(header + 4, 4)) + 8;
    if (end > size || end < 12) throw std::runtime_error("Invalid RIFF size");

    bool format_ok = false;
    std::vector<float> samples;
    for (;;) {
        const auto position = input.tellg();
        if (position == std::streampos(-1)) throw std::runtime_error("Invalid WAV chunk boundary");
        const auto current = static_cast<std::uint64_t>(static_cast<std::streamoff>(position));
        if (current == end) break;
        if (current > end || end - current < 8) throw std::runtime_error("Truncated WAV chunk header");

        unsigned char chunk[8];
        read_exact(input, chunk, sizeof(chunk));
        const std::uint32_t count = read_le(chunk + 4, 4);
        const auto data_start_pos = input.tellg();
        if (data_start_pos == std::streampos(-1)) throw std::runtime_error("Invalid WAV chunk boundary");
        const auto data_start = static_cast<std::uint64_t>(static_cast<std::streamoff>(data_start_pos));
        const auto data_end = data_start + count;
        if (data_end > end) throw std::runtime_error("Invalid WAV chunk size");
        const auto next = data_end + (count & 1u);
        if (next > end) throw std::runtime_error("Invalid WAV chunk padding");

        if (fourcc(chunk) == "fmt ") {
            if (count < 16) throw std::runtime_error("Invalid WAV format");
            unsigned char format[16];
            read_exact(input, format, sizeof(format));
            format_ok = read_le(format, 2) == 1 && read_le(format + 2, 2) == 1 &&
                read_le(format + 4, 4) == 16000 && read_le(format + 8, 4) == 32000 &&
                read_le(format + 12, 2) == 2 && read_le(format + 14, 2) == 16;
            if (!format_ok) throw std::runtime_error("Expected mono PCM16 at 16000 Hz");
        } else if (fourcc(chunk) == "data") {
            if (!format_ok || !samples.empty() || count == 0 || count % 2 || count > 115200000u)
                throw std::runtime_error("Invalid or oversized PCM data (max one hour)");
            std::vector<unsigned char> raw(count);
            read_exact(input, raw.data(), raw.size());
            samples.reserve(count / 2);
            for (std::size_t i = 0; i < raw.size(); i += 2) {
                const int value = static_cast<int>(read_le(raw.data() + i, 2));
                samples.push_back(static_cast<float>(value >= 32768 ? value - 65536 : value) / 32768.0f);
            }
        }
        input.seekg(static_cast<std::streamoff>(next), std::ios::beg);
        if (!input) throw std::runtime_error("Invalid WAV chunk boundary");
    }
    if (samples.empty()) throw std::runtime_error("No PCM samples");
    return samples;
}

inline bool direct_device(const std::string& device) {
    if (device == "CPU" || device == "GPU" || device == "NPU") return true;
    if (device.rfind("GPU.", 0) != 0 && device.rfind("NPU.", 0) != 0) return false;
    return device.size() > 4 && std::all_of(device.begin() + 4, device.end(), [](char c) {
        return c >= '0' && c <= '9';
    });
}

struct NormalizedTimestamp {
    double start_seconds;
    double end_seconds;
    bool adjusted;
};

inline std::optional<NormalizedTimestamp> normalize_timestamp(double raw_start, double raw_end, double duration) {
    if (!std::isfinite(raw_start) || !std::isfinite(raw_end) || !std::isfinite(duration) || duration < 0)
        return std::nullopt;
    const double start_value = static_cast<double>(raw_start);
    const double end_value = static_cast<double>(raw_end);
    const double start = std::clamp(start_value, 0.0, duration);
    const double end = end_value == -1 ? duration : std::clamp(end_value, start, duration);
    return NormalizedTimestamp{start, end, start != start_value || (end_value != -1 && end != end_value)};
}

struct TimestampedSegment {
    double start_seconds;
    double end_seconds;
    std::string text;
};

struct NormalizedSegments {
    std::vector<TimestampedSegment> segments;
    bool adjusted = false;
};

inline NormalizedSegments normalize_segments(const std::vector<TimestampedSegment>& raw_segments, double duration) {
    NormalizedSegments result;
    result.segments.reserve(raw_segments.size());
    for (const auto& segment : raw_segments) {
        const auto timestamp = normalize_timestamp(segment.start_seconds, segment.end_seconds, duration);
        if (!timestamp) {
            result.adjusted = true;
            continue;
        }
        result.adjusted = result.adjusted || timestamp->adjusted;
        result.segments.push_back({timestamp->start_seconds, timestamp->end_seconds, segment.text});
    }
    return result;
}

} // namespace trackdub::openvino_worker
