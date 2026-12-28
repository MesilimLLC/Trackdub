// Model-free unit tests for the pure worker helpers in worker-utils.cpp.
// No OpenVINO linkage and no model files are needed; run via ctest.
#include "worker-utils.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <system_error>

namespace fs = std::filesystem;

static int failures = 0;

static void expect(bool condition, const std::string& name) {
    if (condition) std::cout << "PASS " << name << '\n';
    else { std::cerr << "FAIL " << name << '\n'; ++failures; }
}

template <typename F>
static void expect_throw(F&& fn, const std::string& message_part, const std::string& name) {
    try {
        fn();
        expect(false, name + " (did not throw)");
    } catch (const std::exception& e) {
        expect(std::string(e.what()).find(message_part) != std::string::npos,
               name + " (got: " + e.what() + ")");
    }
}

static std::string bytes(std::initializer_list<unsigned int> bs) {
    std::string s;
    for (unsigned int b : bs) s += static_cast<char>(b);
    return s;
}

static const std::string FFFD = "\xEF\xBF\xBD";  // U+FFFD

static void test_json_string() {
    expect(json_string("hello") == "\"hello\"", "json_string ascii");
    expect(json_string("a\"b\\c") == "\"a\\\"b\\\\c\"", "json_string escapes quote and backslash");
    expect(json_string(bytes({0x01})) == "\"\\u0001\"", "json_string escapes control character");
    // Valid sequences are preserved byte for byte, including boundaries.
    expect(json_string(bytes({0xC3, 0xA9})) == "\"" + bytes({0xC3, 0xA9}) + "\"", "json_string keeps 2-byte");
    expect(json_string(bytes({0xDF, 0xBF})) == "\"" + bytes({0xDF, 0xBF}) + "\"", "json_string keeps U+07FF");
    expect(json_string(bytes({0xE0, 0xA0, 0x80})) == "\"" + bytes({0xE0, 0xA0, 0x80}) + "\"", "json_string keeps U+0800");
    expect(json_string(bytes({0xED, 0x9F, 0xBF})) == "\"" + bytes({0xED, 0x9F, 0xBF}) + "\"", "json_string keeps U+D7FF");
    expect(json_string(bytes({0xEE, 0x80, 0x80})) == "\"" + bytes({0xEE, 0x80, 0x80}) + "\"", "json_string keeps U+E000");
    expect(json_string(bytes({0xEF, 0xBF, 0xBF})) == "\"" + bytes({0xEF, 0xBF, 0xBF}) + "\"", "json_string keeps U+FFFF");
    expect(json_string(bytes({0xF0, 0x90, 0x80, 0x80})) == "\"" + bytes({0xF0, 0x90, 0x80, 0x80}) + "\"", "json_string keeps U+10000");
    expect(json_string(bytes({0xF4, 0x8F, 0xBF, 0xBF})) == "\"" + bytes({0xF4, 0x8F, 0xBF, 0xBF}) + "\"", "json_string keeps U+10FFFF");
    // Invalid sequences are replaced one byte at a time with U+FFFD.
    expect(json_string(bytes({0x80})) == "\"" + FFFD + "\"", "json_string replaces lone continuation");
    expect(json_string(bytes({0xC0, 0x80})) == "\"" + FFFD + FFFD + "\"", "json_string replaces overlong C0");
    expect(json_string(bytes({0xC1, 0xBF})) == "\"" + FFFD + FFFD + "\"", "json_string replaces overlong C1");
    expect(json_string(bytes({0xE0, 0x80, 0x80})) == "\"" + FFFD + FFFD + FFFD + "\"", "json_string replaces overlong E0");
    expect(json_string(bytes({0xED, 0xA0, 0x80})) == "\"" + FFFD + FFFD + FFFD + "\"", "json_string replaces surrogate");
    expect(json_string(bytes({0xF0, 0x80, 0x80, 0x80})) == "\"" + FFFD + FFFD + FFFD + FFFD + "\"", "json_string replaces overlong F0");
    expect(json_string(bytes({0xF4, 0x90, 0x80, 0x80})) == "\"" + FFFD + FFFD + FFFD + FFFD + "\"", "json_string replaces above U+10FFFF");
    expect(json_string(bytes({0xF5, 0x80, 0x80, 0x80})) == "\"" + FFFD + FFFD + FFFD + FFFD + "\"", "json_string replaces invalid lead F5");
    expect(json_string(bytes({0xF8})) == "\"" + FFFD + "\"", "json_string replaces invalid lead F8");
    expect(json_string(bytes({0xFF})) == "\"" + FFFD + "\"", "json_string replaces invalid lead FF");
    expect(json_string(bytes({0xE2, 0x82})) == "\"" + FFFD + FFFD + "\"", "json_string replaces truncated sequence");
    expect(json_string(bytes({0xE2, 0x28, 0xA1})) == "\"" + FFFD + "(" + FFFD + "\"", "json_string replaces bad continuation");
}

static void test_coverage_normalize() {
    expect(coverage_normalize("Hello, World!") == "helloworld", "coverage_normalize ascii case and punctuation");
    expect(coverage_normalize("The train leaves at noon.") == "thetrainleavesatnoon", "coverage_normalize sentence");
    expect(coverage_normalize(u8"今天天气很好。") == u8"今天天气很好", "coverage_normalize drops CJK punctuation");
    expect(coverage_normalize(u8"今天天气很好。") == coverage_normalize(u8"今天天气很好"), "coverage_normalize CJK punctuation-insensitive pair");
    expect(coverage_normalize(u8"¿Qué?") == coverage_normalize(u8"Qué"), "coverage_normalize drops inverted and closing punctuation");
    expect(coverage_normalize(u8"El niño viene") == u8"elniñoviene", "coverage_normalize keeps accented letters");
    expect(coverage_normalize(u8"Привет мир") == u8"Приветмир", "coverage_normalize keeps Cyrillic");
    expect(coverage_normalize(u8"hello\u3000world") == "helloworld", "coverage_normalize drops ideographic space");
    expect(coverage_normalize(u8"a\u00A0b") == "ab", "coverage_normalize drops no-break space");
    expect(coverage_normalize("Hello, World!") == coverage_normalize("hello world"), "coverage_normalize equal pair");
    expect(coverage_normalize("The train at noon.") != coverage_normalize("The train leaves at noon."),
           "coverage_normalize detects dropped word");
    expect(coverage_normalize(u8"今天天气。") != coverage_normalize(u8"今天天气很好。"),
           "coverage_normalize detects dropped CJK word");
    expect(coverage_normalize(u8"El nio viene") != coverage_normalize(u8"El niño viene"),
           "coverage_normalize detects dropped accented letter");
    expect(coverage_normalize(u8"Привет") != coverage_normalize(u8"Привет мир"),
           "coverage_normalize detects dropped Cyrillic word");
}

static void test_arguments_and_devices() {
    expect(alignment_language("en") == "English", "alignment_language en");
    expect(alignment_language("zh") == "Chinese", "alignment_language zh");
    expect(alignment_language("es") == "Spanish", "alignment_language es");
    expect(alignment_language("ru") == "Russian", "alignment_language ru");
    expect_throw([] { alignment_language("ar"); }, "Unsupported Qwen forced-alignment language", "alignment_language rejects ar");
    expect_throw([] { alignment_language(""); }, "Unsupported Qwen forced-alignment language", "alignment_language rejects empty");
    expect_throw([] { alignment_language("EN"); }, "Unsupported Qwen forced-alignment language", "alignment_language rejects uppercase");

    expect(ascii_arg(fs::path("CPU")) == "CPU", "ascii_arg accepts ASCII");
#ifdef _WIN32
    const fs::path non_ascii = fs::path(L"n\xE4");
#else
    const fs::path non_ascii = fs::path("n\xC3\xA4");
#endif
    expect_throw([&] { ascii_arg(non_ascii); }, "must be ASCII", "ascii_arg rejects non-ASCII");

    expect(direct_device("CPU") && direct_device("GPU") && direct_device("NPU"), "direct_device named devices");
    expect(direct_device("GPU.0") && direct_device("NPU.12"), "direct_device indexed devices");
    expect(!direct_device("AUTO") && !direct_device("HETERO") && !direct_device("GPU.x") &&
           !direct_device("GPU.") && !direct_device("CPU.0") && !direct_device(""),
           "direct_device rejects others");
}

static void write_wav_header(std::ofstream& out, uint32_t data_bytes) {
    const auto u16 = [&](uint16_t v) { const char b[2] = {static_cast<char>(v & 0xFF), static_cast<char>(v >> 8)}; out.write(b, 2); };
    const auto u32 = [&](uint32_t v) { const char b[4] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF),
        static_cast<char>((v >> 16) & 0xFF), static_cast<char>(v >> 24)}; out.write(b, 4); };
    const uint32_t riff_size = 4 + 24 + 8 + data_bytes;
    out.write("RIFF", 4); u32(riff_size); out.write("WAVE", 4);
    out.write("fmt ", 4); u32(16); u16(1); u16(1); u32(16000); u32(32000); u16(2); u16(16);
    out.write("data", 4); u32(data_bytes);
}

// Removes the test directory even when a test throws.
struct TempDirGuard {
    fs::path dir;
    ~TempDirGuard() { std::error_code ec; fs::remove_all(dir, ec); }
};

static void test_read_pcm() {
    const fs::path dir = fs::temp_directory_path() /
        ("trackdub-worker-utils-tests-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const TempDirGuard guard{dir};

    expect_throw([&] { read_pcm(dir / "missing.wav"); }, "Cannot open WAV", "read_pcm rejects missing file");

    const fs::path valid = dir / "valid.wav";
    {
        std::ofstream out(valid, std::ios::binary);
        write_wav_header(out, 3200);  // 1600 samples
        const char zeros[3200] = {};
        out.write(zeros, sizeof(zeros));
    }
    const auto samples = read_pcm(valid);
    expect(samples.size() == 1600, "read_pcm reads valid WAV sample count");
    bool all_zero = true;
    for (float s : samples) all_zero = all_zero && s == 0.0f;
    expect(all_zero, "read_pcm reads valid WAV samples");

    // A small data limit keeps the fixture tiny while exercising the same
    // max_data_bytes guard the Qwen path uses with its five-minute bound.
    const fs::path oversized = dir / "oversized.wav";
    const uint32_t data_bytes = 1026;
    {
        std::ofstream out(oversized, std::ios::binary);
        write_wav_header(out, data_bytes);
    }
    fs::resize_file(oversized, 44 + data_bytes);  // zero payload
    expect_throw([&] { read_pcm(oversized, 1024); }, "Invalid or oversized PCM data",
                 "read_pcm rejects WAV over the data limit");
}

int main() {
    try {
        test_json_string();
        test_coverage_normalize();
        test_arguments_and_devices();
        test_read_pcm();
    } catch (const std::exception& e) {
        std::cerr << "FAIL unexpected exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures == 0 ? "ALL TESTS PASSED\n" : "FAILURES PRESENT\n");
    return failures == 0 ? 0 : 1;
}
