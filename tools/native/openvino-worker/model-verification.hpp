#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace trackdub::openvino_worker {
namespace detail {

class Sha256 {
public:
    Sha256() : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

    void update(const std::uint8_t* data, std::size_t size) {
        if (size == 0) return;
        total_bytes_ += size;
        const std::uint8_t* current = data;
        if (buffer_size_ != 0) {
            const std::size_t needed = buffer_.size() - buffer_size_;
            const std::size_t take = std::min(needed, size);
            std::copy_n(current, take, buffer_.begin() + buffer_size_);
            buffer_size_ += take;
            current += take;
            size -= take;
            if (buffer_size_ == buffer_.size()) {
                transform(buffer_.data());
                buffer_size_ = 0;
            } else {
                return;
            }
        }
        while (size >= buffer_.size()) {
            transform(current);
            current += buffer_.size();
            size -= buffer_.size();
        }
        if (size != 0) {
            std::copy_n(current, size, buffer_.begin());
            buffer_size_ = size;
        }
    }

    std::array<std::uint8_t, 32> finish() {
        const std::uint64_t bit_length = total_bytes_ * 8u;
        std::array<std::uint8_t, 64> block{};
        std::copy_n(buffer_.begin(), buffer_size_, block.begin());
        block[buffer_size_] = 0x80;
        if (buffer_size_ > 55) {
            transform(block.data());
            block.fill(0);
        }
        for (unsigned int i = 0; i < 8; ++i)
            block[63 - i] = static_cast<std::uint8_t>(bit_length >> (i * 8));
        transform(block.data());

        std::array<std::uint8_t, 32> digest{};
        for (std::size_t i = 0; i < state_.size(); ++i) {
            for (std::size_t j = 0; j < 4; ++j)
                digest[i * 4 + j] = static_cast<std::uint8_t>(state_[i] >> (24 - j * 8));
        }
        return digest;
    }

private:
    static std::uint32_t rotate_right(std::uint32_t value, unsigned int bits) {
        return (value >> bits) | (value << (32u - bits));
    }

    void transform(const std::uint8_t* block) {
        static constexpr std::uint32_t constants[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        std::uint32_t words[64]{};
        for (std::size_t i = 0; i < 16; ++i) {
            words[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotate_right(words[i - 15], 7) ^
                rotate_right(words[i - 15], 18) ^ (words[i - 15] >> 3);
            const std::uint32_t s1 = rotate_right(words[i - 2], 17) ^
                rotate_right(words[i - 2], 19) ^ (words[i - 2] >> 10);
            words[i] = words[i - 16] + s0 + words[i - 7] + s1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            const std::uint32_t choose = (e & f) ^ (~e & g);
            const std::uint32_t temp1 = h + sum1 + choose + constants[i] + words[i];
            const std::uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffer_size_ = 0;
    std::uint64_t total_bytes_ = 0;
};

inline std::string hex_digest(const std::array<std::uint8_t, 32>& digest) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (const auto byte : digest) {
        result.push_back(digits[byte >> 4]);
        result.push_back(digits[byte & 0x0f]);
    }
    return result;
}

inline bool is_sha256(const std::string& value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    });
}

inline std::string lowercase_sha256(std::string value) {
    for (auto& c : value)
        if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
    return value;
}

} // namespace detail

inline std::string sha256_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open pinned model file");
    detail::Sha256 hash;
    std::array<char, 65536> buffer{};
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0)
            hash.update(reinterpret_cast<const std::uint8_t*>(buffer.data()), static_cast<std::size_t>(count));
    }
    if (!input.eof()) throw std::runtime_error("Could not read pinned model file");
    return detail::hex_digest(hash.finish());
}

struct PinnedArtifact {
    std::string path;
    std::uint64_t size_bytes;
    std::string sha256;
};

inline bool valid_pin_relative_path(const std::string& path) {
    if (path.empty() || path.front() == '/' || path.find('\\') != std::string::npos ||
        path.find(':') != std::string::npos)
        return false;
    std::size_t start = 0;
    for (;;) {
        const auto end = path.find('/', start);
        const auto part = path.substr(start, end == std::string::npos ? end : end - start);
        if (part.empty() || part == "." || part == "..") return false;
        for (const unsigned char c : part)
            if (c < 32 || c > 126) return false;
        if (end == std::string::npos) return true;
        start = end + 1;
    }
}

inline std::vector<PinnedArtifact> read_model_pins(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open model pin file");
    std::vector<PinnedArtifact> artifacts;
    std::set<std::string> seen;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? first : line.find('\t', first + 1);
        if (first != 64 || second == std::string::npos ||
            line.find('\t', second + 1) != std::string::npos)
            throw std::runtime_error("Invalid model pin file format at line " + std::to_string(line_number));
        const std::string hash = detail::lowercase_sha256(line.substr(0, first));
        if (!detail::is_sha256(hash))
            throw std::runtime_error("Invalid SHA-256 in model pin file at line " + std::to_string(line_number));
        const std::string size_text = line.substr(first + 1, second - first - 1);
        std::uint64_t size = 0;
        const auto parsed = std::from_chars(size_text.data(), size_text.data() + size_text.size(), size);
        if (size_text.empty() || parsed.ec != std::errc{} || parsed.ptr != size_text.data() + size_text.size())
            throw std::runtime_error("Invalid byte count in model pin file at line " + std::to_string(line_number));
        const std::string relative = line.substr(second + 1);
        if (!valid_pin_relative_path(relative))
            throw std::runtime_error("Unsafe path in model pin file at line " + std::to_string(line_number));
        if (!seen.insert(relative).second)
            throw std::runtime_error("Duplicate path in model pin file at line " + std::to_string(line_number));
        artifacts.push_back({relative, size, hash});
    }
    if (!input.eof()) throw std::runtime_error("Could not read model pin file");
    if (artifacts.empty()) throw std::runtime_error("Model pin file contains no artifacts");
    return artifacts;
}

inline bool path_is_within(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    auto root_part = root.begin();
    auto candidate_part = candidate.begin();
    for (; root_part != root.end(); ++root_part, ++candidate_part) {
        if (candidate_part == candidate.end() || *root_part != *candidate_part) return false;
    }
    return true;
}

inline void verify_model_directory(const std::filesystem::path& root,
                                   const std::filesystem::path& pin_file) {
    if (!std::filesystem::is_directory(root)) throw std::runtime_error("Model directory not found");
    const auto canonical_root = std::filesystem::canonical(root);
    const auto artifacts = read_model_pins(pin_file);
    std::map<std::string, PinnedArtifact> pinned;
    for (const auto& artifact : artifacts) pinned.emplace(artifact.path, artifact);

    for (const auto& [relative, artifact] : pinned) {
        const auto candidate = canonical_root / std::filesystem::path(relative);
        if (std::filesystem::is_symlink(candidate) || !std::filesystem::is_regular_file(candidate))
            throw std::runtime_error("Missing or non-regular pinned model file: " + relative);
        if (!path_is_within(canonical_root, std::filesystem::canonical(candidate)))
            throw std::runtime_error("Pinned model file escapes model directory: " + relative);
        if (std::filesystem::file_size(candidate) != artifact.size_bytes)
            throw std::runtime_error("Pinned model file size mismatch: " + relative);
        if (sha256_file(candidate) != artifact.sha256)
            throw std::runtime_error("Pinned model file SHA-256 mismatch: " + relative);
    }

    std::set<std::string> actual;
    for (std::filesystem::recursive_directory_iterator it(canonical_root), end; it != end; ++it) {
        const auto& entry = *it;
        if (entry.is_symlink()) throw std::runtime_error("Symbolic link in model directory");
        if (entry.is_directory()) continue;
        if (!entry.is_regular_file()) throw std::runtime_error("Non-regular file in model directory");
        const std::string relative = entry.path().lexically_relative(canonical_root).generic_string();
        if (pinned.find(relative) == pinned.end()) throw std::runtime_error("Unpinned model file: " + relative);
        actual.insert(relative);
    }
    if (actual.size() != pinned.size()) throw std::runtime_error("Pinned model file set is incomplete");
}

} // namespace trackdub::openvino_worker
