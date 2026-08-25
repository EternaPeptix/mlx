// Copyright © 2026 Apple Inc.

#pragma once

#include <algorithm>
#include <cstdint>

namespace jaccl {

struct RingWireSlice {
  int64_t begin;
  int64_t end;
};

constexpr int64_t all_gather_extent(int64_t n_bytes, int world_size) {
  return n_bytes * static_cast<int64_t>(world_size);
}

// Partition one rank's all-gather payload across both ring directions and all
// active wires. Direction 0 owns the first n_wires slices and direction 1 owns
// the second n_wires slices. The final slices are clamped for uneven payloads.
inline RingWireSlice all_gather_wire_slice(
    int64_t n_bytes,
    int n_wires,
    int wire,
    int direction,
    int64_t n_bytes_per_wire) {
  int64_t begin = std::min<int64_t>(
      n_bytes,
      (static_cast<int64_t>(direction) * n_wires + wire) *
          n_bytes_per_wire);
  int64_t direction_end = std::min<int64_t>(
      n_bytes,
      static_cast<int64_t>(direction + 1) * n_wires * n_bytes_per_wire);
  return {begin, std::min(direction_end, begin + n_bytes_per_wire)};
}

} // namespace jaccl
