#include "worker-utils.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

size_t valid_utf8_length(const std::string& v, size_t i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(v[k]); };
    const auto cont = [&](size_t k) { return k < v.size() && (b(k) & 0xC0) == 0x80; };
    const unsigned c = b(i);
    if (c >= 0xC2 && c <= 0xDF) return cont(i+1) ? 2 : 0;
    if (c >= 0xE0 && c <= 0xEF) {
        if (!cont(i+1) || !cont(i+2)) return 0;
        const unsigned c1 = b(i+1);
        if (c == 0xE0 && c1 < 0xA0) return 0;
        if (c == 0xED && c1 > 0x9F) return 0;
        return 3;
    }
    if (c >= 0xF0 && c <= 0xF4) {
        if (!cont(i+1) || !cont(i+2) || !cont(i+3)) return 0;
        const unsigned c1 = b(i+1);
        if (c == 0xF0 && c1 < 0x90) return 0;
        if (c == 0xF4 && c1 > 0x8F) return 0;
        return 4;
    }
    return 0;
}

std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (size_t i = 0; i < value.size();) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        if (c == '"' || c == '\\') { out << '\\' << static_cast<char>(c); ++i; }
        else if (c < 32) { out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(c) << std::dec; ++i; }
        else if (c < 0x80) { out << static_cast<char>(c); ++i; }
        else {
            const size_t len = valid_utf8_length(value, i);
            if (len == 0) { out << "\xEF\xBF\xBD"; ++i; }
            else { out.write(value.data()+i, static_cast<std::streamsize>(len)); i += len; }
        }
    }
    out << '"';
    return out.str();
}

std::string ascii_arg(const fs::path& path) {
    std::string result;
    for (const auto ch : path.native()) {
        const auto code = static_cast<unsigned long>(ch);
        if (code == 0 || code >= 0x80) throw std::runtime_error("Device and language arguments must be ASCII");
        result.push_back(static_cast<char>(code));
    }
    return result;
}

bool is_unicode_whitespace(uint32_t cp) {
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_unicode_punctuation_or_symbol(uint32_t cp) {
    if (cp == 0xA1 || cp == 0xAB || cp == 0xBB || cp == 0xBF || cp == 0xD7 || cp == 0xF7) return true;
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

std::string coverage_normalize(const std::string& text) {
    std::string result;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            if (c >= 'A' && c <= 'Z') result.push_back(static_cast<char>(c + 32));
            else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) result.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        const size_t len = valid_utf8_length(text, i);
        if (len == 0) { ++i; continue; }
        uint32_t cp = c & (0xFFu >> (len + 1));
        for (size_t j = 1; j < len; ++j)
            cp = (cp << 6) | (static_cast<unsigned char>(text[i+j]) & 0x3F);
        if (!is_unicode_whitespace(cp) && !is_unicode_punctuation_or_symbol(cp)) result.append(text, i, len);
        i += len;
    }
    return result;
}

uint32_t le(const unsigned char* b, size_t n) {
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

std::vector<float> read_pcm(const fs::path& path, uint32_t max_data_bytes) {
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
        if (start + n > end) throw std::runtime_error("Invalid WAV chunk size");
        const uint64_t next = start + n + ((n & 1u) && start + n < end ? 1u : 0u);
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

bool direct_device(const std::string& device) {
    if (device == "CPU" || device == "GPU" || device == "NPU") return true;
    if (device.rfind("GPU.",0) != 0 && device.rfind("NPU.",0) != 0) return false;
    return device.size()>4 && std::all_of(device.begin()+4,device.end(),[](char c){return c>='0' && c<='9';});
}

std::string alignment_language(const std::string& code) {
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
