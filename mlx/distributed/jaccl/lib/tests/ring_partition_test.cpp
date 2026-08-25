// Copyright © 2026 Apple Inc.

#include <algorithm>
#include <iostream>
#include <vector>

#include "jaccl/ring_partition.h"

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << std::endl;
    failures++;
  }
}

} // namespace

int main() {
  for (int n_wires = 1; n_wires <= 4; n_wires++) {
    for (int64_t n_bytes = 1; n_bytes <= 4 * 4096 + 17; n_bytes++) {
      int64_t bytes_per_wire =
          (n_bytes + (2 * n_wires) - 1) / (2 * n_wires);
      std::vector<int> coverage(n_bytes, 0);
      for (int direction = 0; direction < 2; direction++) {
        for (int wire = 0; wire < n_wires; wire++) {
          auto slice = jaccl::all_gather_wire_slice(
              n_bytes, n_wires, wire, direction, bytes_per_wire);
          expect(slice.begin >= 0, "slice begins before payload");
          expect(slice.end >= slice.begin, "slice has negative length");
          expect(slice.end <= n_bytes, "slice ends after payload");
          for (int64_t i = slice.begin; i < slice.end; i++) {
            coverage[i]++;
          }
        }
      }
      for (int count : coverage) {
        expect(count == 1, "payload byte is missing or duplicated");
      }
    }
  }

  // Exact live-failure geometry: 4 bytes over 3 wires must assign the fourth
  // byte to direction 1 instead of duplicating the first three bytes.
  constexpr int64_t n_bytes = 4;
  constexpr int n_wires = 3;
  constexpr int64_t bytes_per_wire = 1;
  auto final_byte = jaccl::all_gather_wire_slice(
      n_bytes, n_wires, 0, 1, bytes_per_wire);
  expect(final_byte.begin == 3 && final_byte.end == 4, "four-byte regression");

  // ring_pass offsets are absolute within the gathered output. Both TP2 ranks
  // must therefore clip against eight bytes, not one rank's four-byte input.
  // The old refactor used n_bytes here: rank 0's peer starts at offset 4 and
  // was clipped to a zero-length receive, while rank 1's offset 0 still worked.
  constexpr int world_size = 2;
  constexpr int64_t extent = jaccl::all_gather_extent(n_bytes, world_size);
  expect(extent == 8, "TP2 all-gather extent");
  for (int rank = 0; rank < world_size; rank++) {
    int peer = 1 - rank;
    int64_t peer_offset = peer * n_bytes;
    for (int direction = 0; direction < 2; direction++) {
      for (int wire = 0; wire < n_wires; wire++) {
        auto slice = jaccl::all_gather_wire_slice(
            n_bytes, n_wires, wire, direction, bytes_per_wire);
        int64_t recv_limit =
            std::min(slice.end, std::max<int64_t>(0, extent - peer_offset));
        expect(recv_limit == slice.end, "rank-asymmetric receive clipping");
      }
    }
  }

  return failures == 0 ? 0 : 1;
}
