// Copyright © 2026 Apple Inc.

#pragma once

#include <cstddef>
#include <span>
#include <string_view>

namespace jaccl {

constexpr size_t TP2_HYBRID_RING_CUTOFF_BYTES = 1024 * 1024;

inline int parse_tp2_hybrid_request(const char* value) {
  if (value == nullptr || std::string_view(value) == "0") {
    return 0;
  }
  if (std::string_view(value) == "1") {
    return 1;
  }
  return -1;
}

inline bool tp2_hybrid_requests_agree(std::span<const int> requests) {
  if (requests.empty()) {
    return false;
  }
  for (int request : requests.subspan(1)) {
    if (request != requests.front()) {
      return false;
    }
  }
  return true;
}

inline bool tp2_hybrid_uses_mesh(bool enabled, size_t n_bytes) {
  return enabled && n_bytes < TP2_HYBRID_RING_CUTOFF_BYTES;
}

} // namespace jaccl
