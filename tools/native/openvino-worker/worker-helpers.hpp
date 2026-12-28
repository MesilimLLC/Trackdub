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
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace trackdub::openvino_worker {

// Length of the well-formed UTF-8 sequence starting at i, or 0 when the bytes
// at i are not a valid sequence (truncated, overlong, surrogate, above
// U+10FFFF, or an invalid lead such as 0xF8+).
inline std::size_t utf8_sequence_length(const std::string& v, std::size_t i) {
    const auto b = [&](std::size_t k) { return static_cast<unsigned char>(v[k]); };
    const auto cont = [&](std::size_t k) { return k < v.size() && (b(k) & 0xc0) == 0x80; };
    const unsigned c = b(i);
    if (c >= 0xc2 && c <= 0xdf) return cont(i + 1) ? 2 : 0;
    if (c >= 0xe0 && c <= 0xef) {
        if (!cont(i + 1) || !cont(i + 2)) return 0;
        const unsigned c1 = b(i + 1);
        if (c == 0xe0 && c1 < 0xa0) return 0;
        if (c == 0xed && c1 > 0x9f) return 0;
        return 3;
    }
    if (c >= 0xf0 && c <= 0xf4) {
        if (!cont(i + 1) || !cont(i + 2) || !cont(i + 3)) return 0;
        const unsigned c1 = b(i + 1);
        if (c == 0xf0 && c1 < 0x90) return 0;
        if (c == 0xf4 && c1 > 0x8f) return 0;
        return 4;
    }
    return 0;
}

// Throws unless the whole value is well-formed UTF-8. ASCII bytes are always
// valid; multi-byte sequences are checked by utf8_sequence_length.
inline void require_utf8(const std::string& value, const char* error) {
    for (std::size_t i = 0; i < value.size();) {
        const std::size_t width = static_cast<unsigned char>(value[i]) < 0x80
            ? 1 : utf8_sequence_length(value, i);
        if (width == 0) throw std::runtime_error(error);
        i += width;
    }
}

// Emits model-controlled text as JSON. Invalid UTF-8 (truncated, overlong,
// surrogate, > U+10FFFF, or 0xF8+ leads) is replaced with U+FFFD so output is
// always valid UTF-8.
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
            const std::size_t length = utf8_sequence_length(value, i);
            if (length == 0) {
                out << "\xef\xbf\xbd";
                ++i;
            } else {
                out.write(value.data() + i, static_cast<std::streamsize>(length));
                i += length;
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

// Device and language arguments are ASCII identifiers; reject anything else
// instead of relying on fs::path narrow conversion (which can throw on Windows).
inline std::string ascii_arg(const std::filesystem::path& path) {
    std::string result;
    for (const auto ch : path.native()) {
        const auto code = static_cast<unsigned long>(ch);
        if (code == 0 || code >= 0x80)
            throw std::runtime_error("Device, language and thread-count arguments must be ASCII");
        result.push_back(static_cast<char>(code));
    }
    return result;
}

// Validates the optional Qwen CPU thread count. arg_count is the total worker
// argument count, base_count is the count without the optional thread argument
// (9 for transcribe-qwen, 8 for align-qwen), device is the requested OpenVINO
// device and raw is the optional thread argument (empty when absent).
// Returns nullopt when no thread count was requested.
inline std::optional<int> parse_qwen_cpu_threads(std::size_t arg_count, std::size_t base_count,
                                                 const std::string& device, const std::string& raw) {
    if (arg_count == base_count) return std::nullopt;
    if (arg_count != base_count + 1) throw std::runtime_error("Unexpected extra Qwen arguments");
    if (device != "CPU") throw std::runtime_error("Optional thread count is CPU-only");
    if (raw.empty() || raw.size() > 3 ||
        !std::all_of(raw.begin(), raw.end(), [](char c) { return c >= '0' && c <= '9'; }))
        throw std::runtime_error("Invalid CPU thread count");
    const int threads = std::stoi(raw);
    if (threads < 1 || threads > 256) throw std::runtime_error("CPU threads must be 1-256");
    return threads;
}

inline std::string alignment_language(const std::string& code) {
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

inline bool is_unicode_whitespace(std::uint32_t cp) {
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Unicode punctuation and symbol ranges that the forced aligner drops from
// per-word text (CJK and fullwidth punctuation, General Punctuation, currency
// symbols, emoji and pictographs, and similar).
inline bool is_unicode_punctuation_or_symbol(std::uint32_t cp) {
    if (cp >= 0x80 && cp <= 0xA0) return true;  // C1 controls and no-break space
    // Latin-1 punctuation and symbols; the letter-like AA, B5 and BA stay.
    if (cp >= 0xA1 && cp <= 0xBF && cp != 0xAA && cp != 0xB5 && cp != 0xBA) return true;
    if (cp == 0xD7 || cp == 0xF7) return true;
    if (cp >= 0x2000 && cp <= 0x206F) return true;  // General Punctuation
    if (cp >= 0x20A0 && cp <= 0x20CF) return true;  // Currency Symbols
    // CJK Symbols and Punctuation. Dropped on both sides of the coverage
    // comparison, so letter-like members (e.g. U+3005, U+3007) only reduce
    // sensitivity slightly and can never cause a false rejection.
    if (cp >= 0x3000 && cp <= 0x303F) return true;
    if (cp == 0x309B || cp == 0x309C || cp == 0x30A0 || cp == 0x30FB) return true;
    // Fullwidth forms punctuation; fullwidth letters and digits are kept.
    if ((cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65)) return true;
    if (cp >= 0x2600 && cp <= 0x27BF) return true;  // Misc symbols and dingbats
    if (cp >= 0x1F300 && cp <= 0x1FAFF) return true;  // Emoji and pictographs
    return false;
}

// Normalizes text for the transcript coverage check: ASCII is case-folded and
// stripped to letters and digits; non-ASCII letters are kept while Unicode
// whitespace, punctuation and symbols are dropped, so CJK, Cyrillic and
// accented text is compared on its letters.
inline std::string coverage_normalize(const std::string& text) {
    std::string result;
    for (std::size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            if (c >= 'A' && c <= 'Z') result.push_back(static_cast<char>(c + 32));
            else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) result.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        const std::size_t length = utf8_sequence_length(text, i);
        if (length == 0) { ++i; continue; }
        std::uint32_t cp = c & (0xFFu >> (length + 1));
        for (std::size_t j = 1; j < length; ++j)
            cp = (cp << 6) | (static_cast<unsigned char>(text[i + j]) & 0x3F);
        if (!is_unicode_whitespace(cp) && !is_unicode_punctuation_or_symbol(cp))
            result.append(text, i, length);
        i += length;
    }
    return result;
}

// Validates a transcript for the forced aligner: size bound, no embedded NUL,
// well-formed UTF-8, non-blank text and at least one alignable character.
// Both Qwen routes call this so they apply identical transcript rules, and
// align-qwen calls it before constructing the aligner so unalignable input
// fails fast.
inline void require_aligner_transcript(const std::string& text, std::size_t max_bytes) {
    if (text.empty() || text.size() > max_bytes)
        throw std::runtime_error("Transcript must contain 1-" + std::to_string(max_bytes) + " bytes");
    if (text.find('\0') != std::string::npos)
        throw std::runtime_error("Invalid transcript: embedded NUL byte");
    require_utf8(text, "Invalid UTF-8 in transcript");
    if (text.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::runtime_error("Invalid transcript: blank");
    if (coverage_normalize(text).empty())
        throw std::runtime_error("Transcript has no alignable content");
}

struct WordSpan {
    double start;
    double end;
    bool adjusted;
};

// Validates and bounds one forced-aligned word span: non-finite, negatively
// ordered, non-monotonic (beyond a 1 ms backwards tolerance) or blank-text
// spans are invalid. An end past the audio duration is clamped to it and
// flagged as adjusted; a span starting past the duration is invalid. Missing
// timestamps are never invented.
inline std::optional<WordSpan> word_span(double start, double end, double previous_end,
                                         double duration, const std::string& text) {
    if (!std::isfinite(start) || !std::isfinite(end) || start < 0 || end < start) return std::nullopt;
    if (start + .001 < previous_end) return std::nullopt;
    if (text.find_first_not_of(" \t\r\n") == std::string::npos) return std::nullopt;
    const double bounded_end = std::min(end, duration);
    if (bounded_end < start) return std::nullopt;
    return WordSpan{start, bounded_end, bounded_end != end};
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

inline std::string pcm_data_error(std::uint32_t max_data_bytes) {
    if (max_data_bytes == 115200000u) return "Invalid or oversized PCM data (max one hour)";
    if (max_data_bytes % 32000u == 0)
        return "Invalid or oversized PCM data (max " + std::to_string(max_data_bytes / 32000u) + " seconds)";
    return "Invalid or oversized PCM data (max " + std::to_string(max_data_bytes) + " bytes)";
}

inline std::vector<float> read_pcm(const std::filesystem::path& path,
                                   std::uint32_t max_data_bytes = 115200000u) {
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
            if (!format_ok || !samples.empty() || count == 0 || count % 2 || count > max_data_bytes)
                throw std::runtime_error(pcm_data_error(max_data_bytes));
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
