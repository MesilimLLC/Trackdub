#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

// Pure helpers shared by the worker and its model-free unit tests
// (worker-utils-tests.cpp). None of these depend on OpenVINO or model files.

// Length of the valid UTF-8 sequence starting at i, or 0 when the bytes at i
// are not a well-formed sequence (truncated, overlong, surrogate, above
// U+10FFFF, or an invalid lead such as 0xF8+).
size_t valid_utf8_length(const std::string& v, size_t i);

// Emits model-controlled text as JSON. Invalid UTF-8 is replaced with U+FFFD
// so output is always valid UTF-8.
std::string json_string(const std::string& value);

// Device and language arguments are ASCII identifiers; reject anything else
// instead of relying on fs::path narrow conversion.
std::string ascii_arg(const std::filesystem::path& path);

bool is_unicode_whitespace(uint32_t cp);

// Unicode punctuation and symbol ranges that the forced aligner drops from
// per-word text (CJK and fullwidth punctuation, General Punctuation, currency
// symbols, emoji and pictographs, and similar).
bool is_unicode_punctuation_or_symbol(uint32_t cp);

// Normalizes text for the transcript coverage check: ASCII is case-folded and
// stripped to letters and digits; non-ASCII letters are kept while Unicode
// whitespace, punctuation and symbols are dropped, so CJK, Cyrillic and
// accented text is compared on its letters.
std::string coverage_normalize(const std::string& text);

uint32_t le(const unsigned char* b, size_t n);

// Reads a verified 16 kHz mono PCM16 WAV. max_data_bytes bounds the data
// chunk; the Qwen path passes 300 * 32000 (five minutes).
std::vector<float> read_pcm(const std::filesystem::path& path,
                            uint32_t max_data_bytes = 115200000u);

bool direct_device(const std::string& device);

std::string alignment_language(const std::string& code);
