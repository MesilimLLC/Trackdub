#include "worker-helpers.hpp"
#include "model-verification.hpp"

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

    // Overlong, surrogate, out-of-range and invalid-lead sequences are all
    // replaced rather than passed through as invalid UTF-8.
    const auto replaced = [](std::initializer_list<unsigned int> bytes) {
        std::string input;
        for (unsigned int b : bytes) input.push_back(static_cast<char>(b));
        return json_string(input).find("\xef\xbf\xbd") != std::string::npos;
    };
    check(replaced({0xc0, 0x80}), "Overlong C0 sequence was not replaced");
    check(replaced({0xe0, 0x80, 0x80}), "Overlong E0 sequence was not replaced");
    check(replaced({0xed, 0xa0, 0x80}), "Surrogate sequence was not replaced");
    check(replaced({0xf4, 0x90, 0x80, 0x80}), "Sequence above U+10FFFF was not replaced");
    check(replaced({0xf8}), "Invalid 0xF8 lead was not replaced");
    check(json_string(std::string("\xf4\x8f\xbf\xbf", 4)).find("\xf4\x8f\xbf\xbf") != std::string::npos,
          "Valid U+10FFFF sequence was not preserved");
}

static void test_json_number_precision() {
    const double timestamp = 1234.567891234567;
    const auto serialized = json_number(timestamp);
    check(serialized.find("1234.567891234") == 0, "Long timestamps lost decimal precision");
    check(std::stod(serialized) == timestamp, "Serialized timestamp did not round-trip");
}

static void test_qwen_helpers() {
    // Coverage normalization compares letters across scripts while dropping
    // whitespace, punctuation and symbols the aligner strips from word text.
    // Test strings use UTF-8 byte escapes so this file stays pure ASCII and
    // compiles identically on any source code page (MSVC without /utf-8).
    const std::string cjk = "\xe4\xbb\x8c\xe5\xa4\xa9\xe6\xb0\x94\xe5\xa4\xa9\xe5\xbe\x88";  // "Today the weather is good" in Chinese
    const std::string cjk_sentence = cjk + "\xe3\x80\x82";  // + ideographic full stop
    check(coverage_normalize(cjk_sentence) == coverage_normalize(cjk),
          "CJK punctuation made the coverage check reject a valid transcript");
    check(coverage_normalize("\xc2\xbf" "Qu\xc3\xa9" "?") == coverage_normalize("Qu\xc3\xa9"),
          "Spanish punctuation made the coverage check reject a valid transcript");
    check(coverage_normalize("Hello, World!") == coverage_normalize("hello world"),
          "ASCII case and punctuation were not normalized");
    check(coverage_normalize("El ni\xc3\xb1o") != coverage_normalize("El nio"),
          "Accented letters were dropped from the coverage comparison");
    check(coverage_normalize("20\xc2\xb0" "C") == coverage_normalize("20C"),
          "Degree sign was not dropped from the coverage comparison");
    check(coverage_normalize("\xc2\xa3" "5") == coverage_normalize("5"),
          "Pound sign was not dropped from the coverage comparison");
    check(coverage_normalize("...").empty(),
          "Punctuation-only text did not normalize to empty");
    check(coverage_normalize("The train at noon.") != coverage_normalize("The train leaves at noon."),
          "A dropped word was not detected by the coverage comparison");

    check(alignment_language("en") == "English" && alignment_language("zh") == "Chinese" &&
          alignment_language("ru") == "Russian", "Alignment language mapping rejected a supported code");
    bool language_rejected = false;
    try {
        (void)alignment_language("ar");
    } catch (const std::runtime_error&) {
        language_rejected = true;
    }
    check(language_rejected, "Alignment language mapping accepted an unsupported code");

    check(ascii_arg(std::filesystem::path("CPU")) == "CPU", "ASCII argument was rejected");
#ifdef _WIN32
    const std::filesystem::path non_ascii = std::filesystem::path(L"n\xe4");
#else
    const std::filesystem::path non_ascii = std::filesystem::path("n\xc3\xa4");
#endif
    bool argument_rejected = false;
    try {
        (void)ascii_arg(non_ascii);
    } catch (const std::runtime_error&) {
        argument_rejected = true;
    }
    check(argument_rejected, "Non-ASCII argument was not rejected");

    // The data-chunk bound is configurable; the Qwen path passes a five-minute
    // limit while the Whisper path keeps the one-hour default.
    TempWave wave;
    wave.write(pcm_wave());
    bool size_rejected = false;
    try {
        (void)read_pcm(wave.path, 2);
    } catch (const std::runtime_error& error) {
        size_rejected = std::string(error.what()).find("Invalid or oversized PCM data") != std::string::npos;
    }
    check(size_rejected, "WAV over the data-chunk bound was not rejected");
    check(pcm_data_error(115200000u) == "Invalid or oversized PCM data (max one hour)",
          "Whisper PCM limit diagnostic changed");
    check(pcm_data_error(300u * 32000u) == "Invalid or oversized PCM data (max 300 seconds)",
          "Qwen PCM limit diagnostic is inaccurate");
    check(read_pcm(wave.path).size() == 2, "Valid WAV was rejected by the default bound");
}

static void test_word_span_validation() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto valid = word_span(1.0, 2.0, 0.0, 10.0, "word");
    check(valid && valid->start == 1.0 && valid->end == 2.0 && !valid->adjusted,
          "Valid word span was rejected or altered");
    const auto clamped = word_span(1.0, 10.5, 0.0, 10.0, "w");
    check(clamped && clamped->end == 10.0 && clamped->adjusted,
          "End past the audio duration was not clamped and flagged");
    const auto exact = word_span(1.0, 10.0, 0.0, 10.0, "w");
    check(exact && exact->end == 10.0 && !exact->adjusted, "End at the duration was flagged as adjusted");
    check(!word_span(10.5, 11.0, 0.0, 10.0, "w"), "Span starting past the duration was accepted");
    check(!word_span(nan, 2.0, 0.0, 10.0, "w"), "NaN start was accepted");
    check(!word_span(1.0, std::numeric_limits<double>::infinity(), 0.0, 10.0, "w"),
          "Infinite end was accepted");
    check(!word_span(-0.5, 2.0, 0.0, 10.0, "w"), "Negative start was accepted");
    check(!word_span(3.0, 2.0, 0.0, 10.0, "w"), "End before start was accepted");
    check(!word_span(1.0, 2.0, 1.5, 10.0, "w"), "Overlap beyond 1 ms tolerance was accepted");
    check(word_span(1.499, 2.0, 1.5, 10.0, "w").has_value(), "Overlap within 1 ms tolerance was rejected");
    check(!word_span(1.0, 2.0, 0.0, 10.0, "  "), "Blank word text was accepted");
}

static void test_qwen_input_validation() {
    // UTF-8 validation accepts ASCII and well-formed sequences and rejects
    // truncated, overlong, surrogate, out-of-range and stray-continuation input.
    require_utf8("plain ASCII", "invalid");
    require_utf8(std::string("\xe4\xb8\xad", 3), "invalid");
    require_utf8(std::string("\xf4\x8f\xbf\xbf", 4), "invalid");
    require_utf8("", "invalid");
    require_utf8("ascii \xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80", "invalid");
    const auto utf8_rejected = [](const std::string& value) {
        try {
            require_utf8(value, "invalid UTF-8");
        } catch (const std::runtime_error& error) {
            return std::string(error.what()) == "invalid UTF-8";
        }
        return false;
    };
    check(utf8_rejected(std::string(1, static_cast<char>(0xc3))), "Truncated UTF-8 was accepted");
    check(utf8_rejected(std::string("\xc0\x80", 2)), "Overlong UTF-8 was accepted");
    check(utf8_rejected(std::string("\xed\xa0\x80", 3)), "Surrogate UTF-8 was accepted");
    check(utf8_rejected(std::string("\xf4\x90\x80\x80", 4)), "Out-of-range UTF-8 was accepted");
    check(utf8_rejected(std::string(1, static_cast<char>(0x80))), "Stray continuation byte was accepted");
    check(utf8_rejected(std::string("ok\xe2\x82")), "Truncated sequence after valid text was accepted");

    // Optional CPU thread count: absent, valid, and each rejection path. Both
    // route arities are covered (base_count 8 for align-qwen, 9 for transcribe).
    check(!parse_qwen_cpu_threads(8, 8, "CPU", "").has_value() &&
          !parse_qwen_cpu_threads(9, 9, "CPU", "").has_value(),
          "Missing thread count was not reported as absent");
    const auto four = parse_qwen_cpu_threads(9, 8, "CPU", "4");
    check(four && *four == 4, "Valid thread count was rejected");
    const auto one = parse_qwen_cpu_threads(9, 8, "CPU", "1");
    check(one && *one == 1, "Lower thread bound was rejected");
    const auto max_threads = parse_qwen_cpu_threads(9, 8, "CPU", "256");
    check(max_threads && *max_threads == 256, "Upper thread bound was rejected");
    const auto leading_zero = parse_qwen_cpu_threads(9, 8, "CPU", "008");
    check(leading_zero && *leading_zero == 8, "Leading-zero thread count was rejected");
    const auto threads_error = [](std::size_t count, std::size_t base_count, const std::string& device,
                                  const std::string& raw) {
        try {
            (void)parse_qwen_cpu_threads(count, base_count, device, raw);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string("accepted");
    };
    check(threads_error(10, 8, "CPU", "4") == "Unexpected extra Qwen arguments" &&
          threads_error(11, 9, "CPU", "4") == "Unexpected extra Qwen arguments",
          "Extra arguments were not rejected");
    check(threads_error(9, 8, "GPU", "4") == "Optional thread count is CPU-only",
          "Non-CPU thread count was not rejected");
    check(threads_error(9, 8, "CPU", "abc") == "Invalid CPU thread count",
          "Non-numeric thread count was not rejected");
    check(threads_error(9, 8, "CPU", "") == "Invalid CPU thread count",
          "Empty thread count was not rejected");
    check(threads_error(9, 8, "CPU", "1000") == "Invalid CPU thread count",
          "Overlong thread count was not rejected");
    check(threads_error(9, 8, "CPU", "-1") == "Invalid CPU thread count",
          "Negative thread count was not rejected");
    check(threads_error(9, 8, "CPU", "1 ") == "Invalid CPU thread count",
          "Whitespace-padded thread count was not rejected");
    check(threads_error(9, 8, "CPU", "0") == "CPU threads must be 1-256",
          "Zero thread count was not rejected");
    check(threads_error(9, 8, "CPU", "257") == "CPU threads must be 1-256",
          "Oversized thread count was not rejected");

    // Transcript validation is shared by both Qwen routes and rejects every
    // malformed shape before any model is constructed.
    require_aligner_transcript("The train leaves at noon", 65536);
    require_aligner_transcript(std::string("\xc3\xa9"), 65536);
    const auto transcript_error = [](const std::string& text, std::size_t max_bytes) {
        try {
            require_aligner_transcript(text, max_bytes);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string("accepted");
    };
    check(transcript_error("", 65536).find("1-65536 bytes") != std::string::npos,
          "Empty transcript was accepted");
    check(transcript_error(std::string(65537, 'a'), 65536).find("1-65536 bytes") != std::string::npos,
          "Oversized transcript was accepted");
    check(transcript_error(std::string("ok\0no", 5), 65536).find("embedded NUL") != std::string::npos,
          "NUL transcript was accepted");
    check(transcript_error("   ", 65536).find("blank") != std::string::npos,
          "Blank transcript was accepted");
    check(transcript_error("...", 65536).find("no alignable content") != std::string::npos,
          "Punctuation-only transcript was accepted");
    check(transcript_error(std::string(1, static_cast<char>(0xc3)), 65536).find("Invalid UTF-8") != std::string::npos,
          "Invalid UTF-8 transcript was accepted");
}
struct TempModelDirectory {
    std::filesystem::path root = std::filesystem::temp_directory_path() /
        ("trackdub-openvino-model-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::path model = root / "model";
    std::filesystem::path pins = root / "pins.txt";

    TempModelDirectory() {
        std::filesystem::create_directories(model);
    }

    ~TempModelDirectory() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }

    void write(const std::filesystem::path& relative, const std::string& bytes) const {
        const auto target = root / relative;
        std::filesystem::create_directories(target.parent_path());
        std::ofstream output(target, std::ios::binary);
        check(static_cast<bool>(output), "Could not create model fixture");
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        check(static_cast<bool>(output), "Could not write model fixture");
    }

    void write_pins(const std::string& text) const {
        write("pins.txt", text);
    }
};

static void check_model_error(const TempModelDirectory& fixture, const std::string& expected) {
    try {
        verify_model_directory(fixture.model, fixture.pins);
    } catch (const std::runtime_error& error) {
        check(std::string(error.what()).find(expected) != std::string::npos,
              "Unexpected model verification error: " + std::string(error.what()));
        return;
    }
    throw std::runtime_error("Invalid model directory was accepted");
}

static void test_sha256() {
    TempWave empty;
    empty.write("");
    check(sha256_file(empty.path) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty-input vector failed");
    TempWave abc;
    abc.write("abc");
    check(sha256_file(abc.path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 abc vector failed");
    TempWave million;
    million.write(std::string(1000000, 'a'));
    check(sha256_file(million.path) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
          "SHA-256 streaming vector failed");
}

static void test_model_verification() {
    TempModelDirectory fixture;
    fixture.write("model/model.bin", "abc");
    fixture.write("model/nested/config.json", "{}");
    const std::string valid_pins =
        "# test pins\n"
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\t3\tmodel.bin\n"
        "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a\t2\tnested/config.json\n";
    fixture.write_pins(valid_pins);
    verify_model_directory(fixture.model, fixture.pins);

    fixture.write("model/model.bin", "abd");
    check_model_error(fixture, "SHA-256 mismatch");
    fixture.write("model/model.bin", "abc");
    fixture.write("model/extra.bin", "x");
    check_model_error(fixture, "Unpinned model file");
    std::filesystem::remove(fixture.model / "extra.bin");
    std::filesystem::remove(fixture.model / "nested/config.json");
    check_model_error(fixture, "Missing or non-regular pinned model file");
    fixture.write("model/nested/config.json", "{}");

    fixture.write_pins(valid_pins + valid_pins.substr(valid_pins.find('\n') + 1));
    check_model_error(fixture, "Duplicate path");
    fixture.write_pins("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\t3\t../escape.bin\n");
    check_model_error(fixture, "Unsafe path");
}

int main() {
    try {
        test_wav_chunks();
        test_sha256();
        test_model_verification();
        test_device_and_timestamp_helpers();
        test_json_utf8();
        test_json_number_precision();
        test_qwen_helpers();
        test_word_span_validation();
        test_qwen_input_validation();
        std::cout << "OpenVINO worker helper tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
