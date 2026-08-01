// Copyright © 2026 Apple Inc.

#include <array>
#include <iostream>

#include "jaccl/tp2_hybrid_policy.h"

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
  expect(jaccl::parse_tp2_hybrid_request(nullptr) == 0, "unset disables");
  expect(jaccl::parse_tp2_hybrid_request("0") == 0, "zero disables");
  expect(jaccl::parse_tp2_hybrid_request("1") == 1, "one enables");
  expect(jaccl::parse_tp2_hybrid_request("") == -1, "empty is invalid");
  expect(jaccl::parse_tp2_hybrid_request("true") == -1, "text is invalid");

  const std::array disabled{0, 0};
  const std::array enabled{1, 1};
  const std::array mismatched{0, 1};
  const std::array invalid{-1, -1};
  expect(jaccl::tp2_hybrid_requests_agree(disabled), "disabled requests agree");
  expect(jaccl::tp2_hybrid_requests_agree(enabled), "enabled requests agree");
  expect(
      !jaccl::tp2_hybrid_requests_agree(mismatched),
      "mismatched requests disagree");
  expect(
      jaccl::tp2_hybrid_requests_agree(invalid),
      "agreement is distinct from validity");
  expect(
      !jaccl::tp2_hybrid_requests_agree(std::span<const int>{}),
      "empty request set disagrees");

  constexpr size_t cutoff = jaccl::TP2_HYBRID_RING_CUTOFF_BYTES;
  expect(
      !jaccl::tp2_hybrid_uses_mesh(false, cutoff - 1),
      "disabled hybrid stays on ring");
  expect(
      jaccl::tp2_hybrid_uses_mesh(true, cutoff - 1),
      "last byte below cutoff uses mesh");
  expect(
      jaccl::tp2_hybrid_uses_mesh(true, 14336),
      "Kimi K3 14336-byte decode reduction uses mesh");
  expect(
      jaccl::tp2_hybrid_uses_mesh(true, 21504),
      "Kimi K3 21504-byte decode reduction uses mesh");
  expect(
      !jaccl::tp2_hybrid_uses_mesh(true, cutoff), "cutoff uses striped ring");
  expect(
      !jaccl::tp2_hybrid_uses_mesh(true, cutoff + 1),
      "above cutoff uses striped ring");

  return failures == 0 ? 0 : 1;
}
