// Copyright © 2023-2024 Apple Inc.

#include <metal_simdgroup>
#include <metal_stdlib>

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];

using namespace metal;

#define MLX_MTL_CONST static constant constexpr const

MLX_MTL_CONST int SIMD_SIZE = 32;
MLX_MTL_CONST int QUAD_SIZE = 4;

template <int bits, int wsize = 8>
inline constexpr short get_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

template <int bits, int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector(const device T* x, thread U* x_thread) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  U sum = 0;

  if (bits == 2) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (bits == 4) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  return sum;
}

template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector_safe(const device T* x, thread U* x_thread, int N) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  U sum = 0;

  if (bits == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];

      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (bits == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  for (int i = N; i < values_per_thread; i++) {
    x_thread[i] = 0;
  }

  return sum;
}

template <typename U, int values_per_thread, int bits>
inline U qdot(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  U accum = 0;

  if (bits == 2) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

template <typename U, int values_per_thread, int bits>
inline U qdot_safe(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum,
    int N) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  U accum = 0;

  if (bits == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (N / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

template <typename U, int values_per_thread, int bits>
inline void
qouter(const thread uint8_t* w, U x, U scale, U bias, thread U* result) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  if (bits == 2) {
    U s[4] = {scale, scale / 4.0f, scale / 16.0f, scale / 64.0f};
    for (int i = 0; i < (values_per_thread / 4); i++) {
      result[4 * i] += x * (s[0] * (w[i] & 0x03) + bias);
      result[4 * i + 1] += x * (s[1] * (w[i] & 0x0c) + bias);
      result[4 * i + 2] += x * (s[2] * (w[i] & 0x30) + bias);
      result[4 * i + 3] += x * (s[3] * (w[i] & 0xc0) + bias);
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      uint8_t w0 = w[3 * i];
      uint8_t w1 = w[3 * i + 1];
      uint8_t w2 = w[3 * i + 2];

      result[8 * i] += x * ((w0 & 0x7) * scale + bias);
      result[8 * i + 1] += x * (((w0 & 0x38) >> 3) * scale + bias);
      result[8 * i + 2] +=
          x * ((((w0 & 0xc0) >> 6) + ((w1 & 0x1) << 2)) * scale + bias);
      result[8 * i + 3] += x * (((w1 & 0xe) >> 1) * scale + bias);
      result[8 * i + 4] += x * (((w1 & 0x70) >> 4) * scale + bias);
      result[8 * i + 5] +=
          x * ((((w1 & 0x80) >> 7) + ((w2 & 0x3) << 1)) * scale + bias);
      result[8 * i + 6] += x * (((w2 & 0x1c) >> 2) * scale + bias);
      result[8 * i + 7] += x * (((w2 & 0xe0) >> 5) * scale + bias);
    }
  }

  else if (bits == 4) {
    U s[2] = {scale, scale / 16.0f};
    for (int i = 0; i < (values_per_thread / 2); i++) {
      result[2 * i] += x * (s[0] * (w[i] & 0x0f) + bias);
      result[2 * i + 1] += x * (s[1] * (w[i] & 0xf0) + bias);
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      uint8_t w0 = w[5 * i];
      uint8_t w1 = w[5 * i + 1];
      uint8_t w2 = w[5 * i + 2];
      uint8_t w3 = w[5 * i + 3];
      uint8_t w4 = w[5 * i + 4];
      result[8 * i] += x * ((w0 & 0x1f) * scale + bias);
      result[8 * i + 1] +=
          x * ((((w0 & 0xe0) >> 5) + ((w1 & 0x3) << 3)) * scale + bias);
      result[8 * i + 2] += x * (((w1 & 0x7c) >> 2) * scale + bias);
      result[8 * i + 3] +=
          x * ((((w1 & 0x80) >> 7) + ((w2 & 0xf) << 1)) * scale + bias);
      result[8 * i + 4] +=
          x * ((((w2 & 0xf0) >> 4) + ((w3 & 0x1) << 4)) * scale + bias);
      result[8 * i + 5] += x * (((w3 & 0x3e) >> 1) * scale + bias);
      result[8 * i + 6] +=
          x * ((((w3 & 0xc0) >> 6) + ((w4 & 0x7) << 2)) * scale + bias);
      result[8 * i + 7] += x * (((w4 & 0xf8) >> 3) * scale + bias);
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      uint8_t w0 = w[3 * i];
      uint8_t w1 = w[3 * i + 1];
      uint8_t w2 = w[3 * i + 2];

      result[4 * i] += x * ((w0 & 0x3f) * scale + bias);
      result[4 * i + 1] +=
          x * ((((w0 >> 6) & 0x03) + ((w1 & 0x0f) << 2)) * scale + bias);
      result[4 * i + 2] +=
          x * ((((w1 >> 4) & 0x0f) + ((w2 & 0x03) << 4)) * scale + bias);
      result[4 * i + 3] += x * (((w2 >> 2) & 0x3f) * scale + bias);
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      result[i] += x * (scale * w[i] + bias);
    }
  }
}

template <typename U, int N, int bits>
inline void
dequantize(const device uint8_t* w, U scale, U bias, threadgroup U* w_local) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  if (bits == 2) {
    U s[4] = {
        scale,
        scale / static_cast<U>(4.0f),
        scale / static_cast<U>(16.0f),
        scale / static_cast<U>(64.0f)};
    for (int i = 0; i < (N / 4); i++) {
      w_local[4 * i] = s[0] * (w[i] & 0x03) + bias;
      w_local[4 * i + 1] = s[1] * (w[i] & 0x0c) + bias;
      w_local[4 * i + 2] = s[2] * (w[i] & 0x30) + bias;
      w_local[4 * i + 3] = s[3] * (w[i] & 0xc0) + bias;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (N / 8); i++) {
      w_local += 8 * i;
      w += 3 * i;

      w_local[0] = (w[0] & 0x7) * scale + bias;
      w_local[1] = ((w[0] & 0x38) >> 3) * scale + bias;
      w_local[2] = (((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * scale + bias;
      w_local[3] = ((w[1] & 0xe) >> 1) * scale + bias;
      w_local[4] = ((w[1] & 0x70) >> 4) * scale + bias;
      w_local[5] = (((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * scale + bias;
      w_local[6] = ((w[2] & 0x1c) >> 2) * scale + bias;
      w_local[7] = ((w[2] & 0xe0) >> 5) * scale + bias;
    }
  }

  else if (bits == 4) {
    U s[2] = {scale, scale / static_cast<U>(16.0f)};
    for (int i = 0; i < (N / 2); i++) {
      w_local[2 * i] = s[0] * (w[i] & 0x0f) + bias;
      w_local[2 * i + 1] = s[1] * (w[i] & 0xf0) + bias;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (N / 8); i++) {
      w_local += 8 * i;
      w += 5 * i;

      w_local[0] = (w[0] & 0x1f) * scale + bias;
      w_local[1] = (((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * scale + bias;
      w_local[2] = ((w[1] & 0x7c) >> 2) * scale + bias;
      w_local[3] = (((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * scale + bias;
      w_local[4] = (((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * scale + bias;
      w_local[5] = ((w[3] & 0x3e) >> 1) * scale + bias;
      w_local[6] = (((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * scale + bias;
      w_local[7] = ((w[4] & 0xf8) >> 3) * scale + bias;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (N / 4); i++) {
      w_local += 4 * i;
      w += 3 * i;
      w_local[0] = (w[0] & 0x3f) * scale + bias;
      w_local[1] = (((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * scale + bias;
      w_local[2] = (((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * scale + bias;
      w_local[3] = ((w[2] >> 2) & 0x3f) * scale + bias;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < N; i++) {
      w_local[i] = scale * w[i] + bias;
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short group_size,
    short bits,
    bool derive_affine2_bias = false,
    bool cache_group_params = false>
struct QuantizedBlockLoader {
  static_assert(
      BCOLS <= group_size,
      "The group size should be larger than the columns");
  static_assert(
      group_size % BCOLS == 0,
      "The group size should be divisible by the columns");
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");
  static_assert(
      !cache_group_params ||
          (derive_affine2_bias && reduction_dim == 1 && group_size > BCOLS),
      "Cached group parameters require grouped affine2 reduction tiles");

  MLX_MTL_CONST short pack_factor = get_pack_factor<bits, 8>();
  MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short group_steps = group_size / BCOLS;

  const int src_ld;
  const int tile_stride;
  short group_step_cnt;
  const int group_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  const device T* scales;
  const device T* biases;
  T cached_scale;
  T cached_bias;

  QuantizedBlockLoader(
      const device uint8_t* src_,
      const device T* scales_,
      const device T* biases_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]])
      : src_ld(src_ld_),
        tile_stride(
            reduction_dim ? BCOLS_PACKED * bytes_per_pack
                          : BROWS * src_ld * bytes_per_pack / pack_factor),
        group_step_cnt(0),
        group_stride(BROWS * src_ld / group_size),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads * thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + bi * src_ld / group_size),
        biases(biases_ + bi * src_ld / group_size),
        cached_scale(T(0)),
        cached_bias(T(0)) {}

  void load_unsafe() {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    T scale;
    T bias;
    if constexpr (cache_group_params) {
      if (group_step_cnt == 0) {
        cached_scale = *scales;
        cached_bias = static_cast<T>(-2.0f * *biases);
      }
      scale = cached_scale;
      bias = cached_bias;
    } else {
      scale = *scales;
      if constexpr (derive_affine2_bias) {
        bias = static_cast<T>(-2.0f * *biases);
      } else {
        bias = *biases;
      }
    }
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          src + i * bytes_per_pack, scale, bias, dst + i * pack_factor);
    }
  }

  void load_safe(short2 src_tile_dim) {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    if (reduction_dim == 1 && bi >= src_tile_dim.x) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    if (reduction_dim == 0 && bi >= src_tile_dim.y) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    T scale;
    T bias;
    if constexpr (cache_group_params) {
      if (group_step_cnt == 0) {
        cached_scale = *scales;
        cached_bias = static_cast<T>(-2.0f * *biases);
      }
      scale = cached_scale;
      bias = cached_bias;
    } else {
      scale = *scales;
      if constexpr (derive_affine2_bias) {
        bias = static_cast<T>(-2.0f * *biases);
      } else {
        bias = *biases;
      }
    }
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          (device uint8_t*)(src + i * bytes_per_pack),
          scale,
          bias,
          dst + i * pack_factor);
    }
  }

  void next() {
    src += tile_stride;
    if (reduction_dim == 1) {
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          scales++;
          biases++;
        }
      } else {
        scales++;
        biases++;
      }
    } else {
      scales += group_stride;
      biases += group_stride;
    }
  }
};

template <typename T, int group_size, int bits, int D>
METAL_FUNC void qmv_quad_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  constexpr int quads_per_simd = SIMD_SIZE / QUAD_SIZE;
  constexpr int pack_factor = 32 / bits;
  constexpr int values_per_thread = D / QUAD_SIZE;
  constexpr int packs_per_thread = values_per_thread / pack_factor;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  constexpr int results_per_quadgroup = 8;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_quadgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * quads_per_simd * results_per_quadgroup + quad_gid;

  w += out_row * in_vec_size_w + quad_lid * packs_per_thread;
  scales += out_row * in_vec_size_g + quad_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + quad_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + quad_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

  for (int row = 0; row < results_per_quadgroup; row++) {
    auto wl = (const device uint8_t*)(w + row * in_vec_size_w * quads_per_simd);
    const device T* sl = scales + row * in_vec_size_g * quads_per_simd;
    const device T* bl = biases + row * in_vec_size_g * quads_per_simd;

    U s = sl[0];
    U b = bl[0];
    if (row * quads_per_simd + out_row < out_vec_size) {
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }
  }

  for (int row = 0; row < results_per_quadgroup; row++) {
    result[row] = quad_sum(result[row]);
    if (quad_lid == 0 && row * quads_per_simd + out_row < out_vec_size) {
      y[row * quads_per_simd] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool derive_affine2_bias = false>
METAL_FUNC void qmv_fast_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int packs_per_thread = bits == 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device T* sl = scales + row * in_vec_size_g;
      const device T* bl = biases + row * in_vec_size_g;

      U s = sl[0];
      U b;
      if constexpr (derive_affine2_bias) {
        b = -2.0f * s;
      } else {
        b = bl[0];
      }
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}


// Exact affine-8 analogue of qdot_affine6_triplet_block.  Two aligned uchar4
// loads hold the lane's eight packed bytes, then each Q3 input row repeats
// load_vector<bits=8>'s sequential sum and qdot<bits=8>'s sequential accumulate.
template <typename T>
inline float qdot_affine8_triplet_block(
    const device T* x,
    uchar4 packed0,
    uchar4 packed1,
    float scale,
    float bias) {
  float sum = 0.0f;
  float accum = 0.0f;

  const float x0 = x[0];
  const float x1 = x[1];
  const float x2 = x[2];
  const float x3 = x[3];
  const float x4 = x[4];
  const float x5 = x[5];
  const float x6 = x[6];
  const float x7 = x[7];

  sum += x0;
  sum += x1;
  sum += x2;
  sum += x3;
  sum += x4;
  sum += x5;
  sum += x6;
  sum += x7;

  accum += x0 * static_cast<float>(packed0.x);
  accum += x1 * static_cast<float>(packed0.y);
  accum += x2 * static_cast<float>(packed0.z);
  accum += x3 * static_cast<float>(packed0.w);
  accum += x4 * static_cast<float>(packed1.x);
  accum += x5 * static_cast<float>(packed1.y);
  accum += x6 * static_cast<float>(packed1.z);
  accum += x7 * static_cast<float>(packed1.w);

  return scale * accum + sum * bias;
}

template <typename T, int group_size, int results_per_simdgroup = 1>
METAL_FUNC void qmv_affine8_triplet_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int bits = 8;
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int bytes_per_thread = packs_per_thread * bytes_per_pack;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * bytes_per_thread;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

#pragma clang loop unroll(disable)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    const device uint8_t* row_w = ws + row * in_vec_size_w;
    const device T* row_scale = scales + row * in_vec_size_g;
    const device T* row_bias = biases + row * in_vec_size_g;
    const device T* x_block = x;
    float result0 = 0.0f;
    float result1 = 0.0f;
    float result2 = 0.0f;

    for (int k = 0; k < in_vec_size; k += block_size) {
      const device uchar4* packed =
          reinterpret_cast<const device uchar4*>(row_w);
      const uchar4 packed0 = packed[0];
      const uchar4 packed1 = packed[1];
      const float scale = row_scale[0];
      const float bias = row_bias[0];

      result0 +=
          qdot_affine8_triplet_block(x_block, packed0, packed1, scale, bias);
      result1 += qdot_affine8_triplet_block(
          x_block + in_vec_size, packed0, packed1, scale, bias);
      result2 += qdot_affine8_triplet_block(
          x_block + 2 * in_vec_size, packed0, packed1, scale, bias);

      row_w += block_size * bytes_per_pack / pack_factor;
      row_scale += block_size / group_size;
      row_bias += block_size / group_size;
      x_block += block_size;
    }

    result0 = simd_sum(result0);
    result1 = simd_sum(result1);
    result2 = simd_sum(result2);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result0);
      y[out_vec_size + row] = static_cast<T>(result1);
      y[2 * out_vec_size + row] = static_cast<T>(result2);
    }
  }
}

// Preserve one affine-6 qmv_fast K block exactly without retaining its eight
// transformed inputs. Three aligned uchar2 loads hold the lane's two packed
// words, then each Q3 input row independently follows load_vector's sum and
// scaling order plus qdot's twelve scalar additions.
template <typename T>
inline float qdot_affine6_triplet_block(
    const device T* x,
    uchar2 packed0,
    uchar2 packed1,
    uchar2 packed2,
    float scale,
    float bias) {
  float sum = 0.0f;
  float accum = 0.0f;

  sum += x[0] + x[1] + x[2] + x[3];
  float x0 = x[0];
  float x1 = x[1] / 64.0f;
  float x2 = x[2] / 16.0f;
  float x3 = x[3] / 4.0f;
  accum += (packed0.x & 0x3f) * x0;
  accum += (packed0.x & 0xc0) * x1;
  accum += (packed0.y & 0x0f) * (x1 * 256.0f);
  accum += (packed0.y & 0xf0) * x2;
  accum += (packed1.x & 0x03) * (x2 * 256.0f);
  accum += (packed1.x & 0xfc) * x3;

  sum += x[4] + x[5] + x[6] + x[7];
  x0 = x[4];
  x1 = x[5] / 64.0f;
  x2 = x[6] / 16.0f;
  x3 = x[7] / 4.0f;
  accum += (packed1.y & 0x3f) * x0;
  accum += (packed1.y & 0xc0) * x1;
  accum += (packed2.x & 0x0f) * (x1 * 256.0f);
  accum += (packed2.x & 0xf0) * x2;
  accum += (packed2.y & 0x03) * (x2 * 256.0f);
  accum += (packed2.y & 0xfc) * x3;

  return scale * accum + sum * bias;
}

// Bit-exact ALU-lean variant of qdot_affine6_triplet_block.  Every one of
// v2's twelve partial products is an exactly representable fp32 value
// (a <= 8-bit integer times a bf16 input), so computing the SAME values via
// integer shifts on the packed bytes -- instead of masked wide products
// against pre-scaled inputs -- changes no bits as long as the twelve
// accum additions and the x-sum tree keep v2's exact order.  This drops
// the per-row scale-prep multiplies; the twelve weight-part floats are
// hoisted by the caller and shared across the three input rows.
template <typename T>
inline float qdot_affine6_v4_block(
    const device T* x, thread const float* wp, float scale, float bias) {
  float sum = 0.0f;
  float accum = 0.0f;

  sum += x[0] + x[1] + x[2] + x[3];
  accum += wp[0] * static_cast<float>(x[0]);
  accum += wp[1] * static_cast<float>(x[1]);
  accum += wp[2] * static_cast<float>(x[1]);
  accum += wp[3] * static_cast<float>(x[2]);
  accum += wp[4] * static_cast<float>(x[2]);
  accum += wp[5] * static_cast<float>(x[3]);

  sum += x[4] + x[5] + x[6] + x[7];
  accum += wp[6] * static_cast<float>(x[4]);
  accum += wp[7] * static_cast<float>(x[5]);
  accum += wp[8] * static_cast<float>(x[5]);
  accum += wp[9] * static_cast<float>(x[6]);
  accum += wp[10] * static_cast<float>(x[6]);
  accum += wp[11] * static_cast<float>(x[7]);

  return scale * accum + sum * bias;
}

// v2 partial-product identities (value-exact, so bit-exact under v2's add
// order):
//   (p0.x & 0x3f) * x0          == (p0.x & 0x3f)        * x[0]
//   (p0.x & 0xc0) * (x1/64)     == (p0.x >> 6)          * x[1]
//   (p0.y & 0x0f) * (x1*256/64) == ((p0.y & 0x0f) << 2) * x[1]
//   (p0.y & 0xf0) * (x2/16)     == (p0.y >> 4)          * x[2]
//   (p1.x & 0x03) * (x2*256/16) == ((p1.x & 0x03) << 4) * x[2]
//   (p1.x & 0xfc) * (x3/4)      == (p1.x >> 2)          * x[3]
METAL_FUNC void unpack_affine6_v4_parts(
    uchar2 p0, uchar2 p1, uchar2 p2, thread float* wp) {
  wp[0] = p0.x & 0x3f;
  wp[1] = p0.x >> 6;
  wp[2] = (p0.y & 0x0f) << 2;
  wp[3] = p0.y >> 4;
  wp[4] = (p1.x & 0x03) << 4;
  wp[5] = p1.x >> 2;
  wp[6] = p1.y & 0x3f;
  wp[7] = p1.y >> 6;
  wp[8] = (p2.x & 0x0f) << 2;
  wp[9] = p2.x >> 4;
  wp[10] = (p2.y & 0x03) << 4;
  wp[11] = p2.y >> 2;
}

template <typename T, int group_size, int results_per_simdgroup = 4>
METAL_FUNC void qmv_affine6_triplet_v4_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int bits = 6;
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int bytes_per_thread = packs_per_thread * bytes_per_pack;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * bytes_per_thread;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

#pragma clang loop unroll(disable)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    const device uint8_t* row_w = ws + row * in_vec_size_w;
    const device T* row_scale = scales + row * in_vec_size_g;
    const device T* row_bias = biases + row * in_vec_size_g;
    const device T* x_block = x;
    float result0 = 0.0f;
    float result1 = 0.0f;
    float result2 = 0.0f;

    for (int k = 0; k < in_vec_size; k += block_size) {
      const device uchar2* packed =
          reinterpret_cast<const device uchar2*>(row_w);
      const uchar2 packed0 = packed[0];
      const uchar2 packed1 = packed[1];
      const uchar2 packed2 = packed[2];
      const float scale = row_scale[0];
      const float bias = row_bias[0];

      float wp[12];
      unpack_affine6_v4_parts(packed0, packed1, packed2, wp);
      result0 += qdot_affine6_v4_block(x_block, wp, scale, bias);
      result1 +=
          qdot_affine6_v4_block(x_block + in_vec_size, wp, scale, bias);
      result2 +=
          qdot_affine6_v4_block(x_block + 2 * in_vec_size, wp, scale, bias);

      row_w += block_size * bytes_per_pack / pack_factor;
      row_scale += block_size / group_size;
      row_bias += block_size / group_size;
      x_block += block_size;
    }

    result0 = simd_sum(result0);
    result1 = simd_sum(result1);
    result2 = simd_sum(result2);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result0);
      y[out_vec_size + row] = static_cast<T>(result1);
      y[2 * out_vec_size + row] = static_cast<T>(result2);
    }
  }
}

// ALU-lean sibling of qmv_affine6_triplet_impl.  The 6-bit values straddle
// byte boundaries, and the v2 block pays twelve masked partial-product FMAs
// plus ten scale-prep multiplies per input row to avoid shifting.  Here the
// six packed bytes are unpacked ONCE per weight block into eight integral
// float values (every 6-bit int is exact in FP32), then each of the three
// input rows runs the affine-8-style eight-FMA accumulation.  Every product
// w*x is exact (6-bit int times BF16 fits FP32), so only the intermediate
// accumulation grouping differs from v2: eight exact terms instead of twelve.
template <typename T>
inline float qdot_affine6_v3_block(
    const device T* x, thread const float* wf, float scale, float bias) {
  float sum = 0.0f;
  float accum = 0.0f;
  const float x0 = x[0];
  const float x1 = x[1];
  const float x2 = x[2];
  const float x3 = x[3];
  const float x4 = x[4];
  const float x5 = x[5];
  const float x6 = x[6];
  const float x7 = x[7];
  sum += x0;
  sum += x1;
  sum += x2;
  sum += x3;
  sum += x4;
  sum += x5;
  sum += x6;
  sum += x7;
  accum += x0 * wf[0];
  accum += x1 * wf[1];
  accum += x2 * wf[2];
  accum += x3 * wf[3];
  accum += x4 * wf[4];
  accum += x5 * wf[5];
  accum += x6 * wf[6];
  accum += x7 * wf[7];
  return scale * accum + sum * bias;
}

template <typename T, int group_size, int results_per_simdgroup = 4>
METAL_FUNC void qmv_affine6_triplet_v3_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int bits = 6;
  constexpr int packs_per_thread = 4;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int bytes_per_thread = packs_per_thread * bytes_per_pack;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * bytes_per_thread;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

#pragma clang loop unroll(disable)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    const device uint8_t* row_w = ws + row * in_vec_size_w;
    const device T* row_scale = scales + row * in_vec_size_g;
    const device T* row_bias = biases + row * in_vec_size_g;
    const device T* x_block = x;
    float result0 = 0.0f;
    float result1 = 0.0f;
    float result2 = 0.0f;

    for (int k = 0; k < in_vec_size; k += block_size) {
      // Twelve bytes per thread per iteration keep the loads on aligned
      // uchar4 boundaries (lane offset 12 * lid); the 6-byte uchar2 walk of
      // the v2 kernel alternates 2-byte alignment.
      const device uchar4* packed =
          reinterpret_cast<const device uchar4*>(row_w);
      const uchar4 q0 = packed[0];
      const uchar4 q1 = packed[1];
      const uchar4 q2 = packed[2];
      const float scale = row_scale[0];
      const float bias = row_bias[0];

      float wf[16];
      wf[0] = static_cast<float>(q0.x & 0x3f);
      wf[1] = static_cast<float>((q0.x >> 6) | ((q0.y & 0x0f) << 2));
      wf[2] = static_cast<float>((q0.y >> 4) | ((q0.z & 0x03) << 4));
      wf[3] = static_cast<float>(q0.z >> 2);
      wf[4] = static_cast<float>(q0.w & 0x3f);
      wf[5] = static_cast<float>((q0.w >> 6) | ((q1.x & 0x0f) << 2));
      wf[6] = static_cast<float>((q1.x >> 4) | ((q1.y & 0x03) << 4));
      wf[7] = static_cast<float>(q1.y >> 2);
      wf[8] = static_cast<float>(q1.z & 0x3f);
      wf[9] = static_cast<float>((q1.z >> 6) | ((q1.w & 0x0f) << 2));
      wf[10] = static_cast<float>((q1.w >> 4) | ((q2.x & 0x03) << 4));
      wf[11] = static_cast<float>(q2.x >> 2);
      wf[12] = static_cast<float>(q2.y & 0x3f);
      wf[13] = static_cast<float>((q2.y >> 6) | ((q2.z & 0x0f) << 2));
      wf[14] = static_cast<float>((q2.z >> 4) | ((q2.w & 0x03) << 4));
      wf[15] = static_cast<float>(q2.w >> 2);

      result0 += qdot_affine6_v3_block(x_block, wf, scale, bias);
      result0 += qdot_affine6_v3_block(x_block + 8, wf + 8, scale, bias);
      result1 += qdot_affine6_v3_block(x_block + in_vec_size, wf, scale, bias);
      result1 +=
          qdot_affine6_v3_block(x_block + in_vec_size + 8, wf + 8, scale, bias);
      result2 +=
          qdot_affine6_v3_block(x_block + 2 * in_vec_size, wf, scale, bias);
      result2 += qdot_affine6_v3_block(
          x_block + 2 * in_vec_size + 8, wf + 8, scale, bias);

      row_w += block_size * bytes_per_pack / pack_factor;
      row_scale += block_size / group_size;
      row_bias += block_size / group_size;
      x_block += block_size;
    }

    result0 = simd_sum(result0);
    result1 = simd_sum(result1);
    result2 = simd_sum(result2);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result0);
      y[out_vec_size + row] = static_cast<T>(result1);
      y[2 * out_vec_size + row] = static_cast<T>(result2);
    }
  }
}

// Register-prefetch (software-pipelined, depth 2) sibling of
// qmv_affine6_triplet_v3_impl.  The next k-block's twelve packed weight bytes
// and its scale/bias pair are loaded into registers before the current
// block's FMAs are issued, hiding device-memory latency behind the compute.
// Every arithmetic expression and its evaluation order is identical to v3 --
// only load timing changes -- so the output is bit-exact with v3.
template <typename T, int group_size, int results_per_simdgroup = 4>
METAL_FUNC void qmv_affine6_triplet_v3_pf_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int bits = 6;
  constexpr int packs_per_thread = 4;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int bytes_per_thread = packs_per_thread * bytes_per_pack;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * bytes_per_thread;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

#pragma clang loop unroll(disable)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    const device uint8_t* row_w = ws + row * in_vec_size_w;
    const device T* row_scale = scales + row * in_vec_size_g;
    const device T* row_bias = biases + row * in_vec_size_g;
    const device T* x_block = x;
    float result0 = 0.0f;
    float result1 = 0.0f;
    float result2 = 0.0f;

    // Prefetch block 0 into registers before entering the K loop.  The main
    // loop runs over all but the final block and prefetches unconditionally
    // (no branch in the loop body); the final block is peeled below.
    const device uchar4* packed = reinterpret_cast<const device uchar4*>(row_w);
    uchar4 nq0 = packed[0];
    uchar4 nq1 = packed[1];
    uchar4 nq2 = packed[2];
    float nscale = row_scale[0];
    float nbias = row_bias[0];

    for (int k = 0; k < in_vec_size - block_size; k += block_size) {
      const uchar4 q0 = nq0;
      const uchar4 q1 = nq1;
      const uchar4 q2 = nq2;
      const float scale = nscale;
      const float bias = nbias;

      // Issue the next block's loads before this block's unpack/FMAs.
      row_w += block_size * bytes_per_pack / pack_factor;
      row_scale += block_size / group_size;
      row_bias += block_size / group_size;
      packed = reinterpret_cast<const device uchar4*>(row_w);
      nq0 = packed[0];
      nq1 = packed[1];
      nq2 = packed[2];
      nscale = row_scale[0];
      nbias = row_bias[0];

      float wf[16];
      wf[0] = static_cast<float>(q0.x & 0x3f);
      wf[1] = static_cast<float>((q0.x >> 6) | ((q0.y & 0x0f) << 2));
      wf[2] = static_cast<float>((q0.y >> 4) | ((q0.z & 0x03) << 4));
      wf[3] = static_cast<float>(q0.z >> 2);
      wf[4] = static_cast<float>(q0.w & 0x3f);
      wf[5] = static_cast<float>((q0.w >> 6) | ((q1.x & 0x0f) << 2));
      wf[6] = static_cast<float>((q1.x >> 4) | ((q1.y & 0x03) << 4));
      wf[7] = static_cast<float>(q1.y >> 2);
      wf[8] = static_cast<float>(q1.z & 0x3f);
      wf[9] = static_cast<float>((q1.z >> 6) | ((q1.w & 0x0f) << 2));
      wf[10] = static_cast<float>((q1.w >> 4) | ((q2.x & 0x03) << 4));
      wf[11] = static_cast<float>(q2.x >> 2);
      wf[12] = static_cast<float>(q2.y & 0x3f);
      wf[13] = static_cast<float>((q2.y >> 6) | ((q2.z & 0x0f) << 2));
      wf[14] = static_cast<float>((q2.z >> 4) | ((q2.w & 0x03) << 4));
      wf[15] = static_cast<float>(q2.w >> 2);

      result0 += qdot_affine6_v3_block(x_block, wf, scale, bias);
      result0 += qdot_affine6_v3_block(x_block + 8, wf + 8, scale, bias);
      result1 += qdot_affine6_v3_block(x_block + in_vec_size, wf, scale, bias);
      result1 +=
          qdot_affine6_v3_block(x_block + in_vec_size + 8, wf + 8, scale, bias);
      result2 +=
          qdot_affine6_v3_block(x_block + 2 * in_vec_size, wf, scale, bias);
      result2 += qdot_affine6_v3_block(
          x_block + 2 * in_vec_size + 8, wf + 8, scale, bias);

      x_block += block_size;
    }

    // Peeled final block: consume the last prefetched registers.
    {
      const uchar4 q0 = nq0;
      const uchar4 q1 = nq1;
      const uchar4 q2 = nq2;
      const float scale = nscale;
      const float bias = nbias;

      float wf[16];
      wf[0] = static_cast<float>(q0.x & 0x3f);
      wf[1] = static_cast<float>((q0.x >> 6) | ((q0.y & 0x0f) << 2));
      wf[2] = static_cast<float>((q0.y >> 4) | ((q0.z & 0x03) << 4));
      wf[3] = static_cast<float>(q0.z >> 2);
      wf[4] = static_cast<float>(q0.w & 0x3f);
      wf[5] = static_cast<float>((q0.w >> 6) | ((q1.x & 0x0f) << 2));
      wf[6] = static_cast<float>((q1.x >> 4) | ((q1.y & 0x03) << 4));
      wf[7] = static_cast<float>(q1.y >> 2);
      wf[8] = static_cast<float>(q1.z & 0x3f);
      wf[9] = static_cast<float>((q1.z >> 6) | ((q1.w & 0x0f) << 2));
      wf[10] = static_cast<float>((q1.w >> 4) | ((q2.x & 0x03) << 4));
      wf[11] = static_cast<float>(q2.x >> 2);
      wf[12] = static_cast<float>(q2.y & 0x3f);
      wf[13] = static_cast<float>((q2.y >> 6) | ((q2.z & 0x0f) << 2));
      wf[14] = static_cast<float>((q2.z >> 4) | ((q2.w & 0x03) << 4));
      wf[15] = static_cast<float>(q2.w >> 2);

      result0 += qdot_affine6_v3_block(x_block, wf, scale, bias);
      result0 += qdot_affine6_v3_block(x_block + 8, wf + 8, scale, bias);
      result1 += qdot_affine6_v3_block(x_block + in_vec_size, wf, scale, bias);
      result1 +=
          qdot_affine6_v3_block(x_block + in_vec_size + 8, wf + 8, scale, bias);
      result2 +=
          qdot_affine6_v3_block(x_block + 2 * in_vec_size, wf, scale, bias);
      result2 += qdot_affine6_v3_block(
          x_block + 2 * in_vec_size + 8, wf + 8, scale, bias);
    }

    result0 = simd_sum(result0);
    result1 = simd_sum(result1);
    result2 = simd_sum(result2);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result0);
      y[out_vec_size + row] = static_cast<T>(result1);
      y[2 * out_vec_size + row] = static_cast<T>(result2);
    }
  }
}

// v5: row-interleaved sibling of the v3 triplet.  The 6-bit fields are
// cracked straight out of three 32-bit words -- same values as v3's byte
// walk.  Sixteen values per sub-block are unpacked at a time from u0..u2.
METAL_FUNC void unpack_affine6_v5_16(uint u0, uint u1, uint u2, thread float* wf) {
  wf[0] = static_cast<float>(u0 & 63u);
  wf[1] = static_cast<float>((u0 >> 6) & 63u);
  wf[2] = static_cast<float>((u0 >> 12) & 63u);
  wf[3] = static_cast<float>((u0 >> 18) & 63u);
  wf[4] = static_cast<float>((u0 >> 24) & 63u);
  wf[5] = static_cast<float>((u0 >> 30) | ((u1 & 15u) << 2));
  wf[6] = static_cast<float>((u1 >> 4) & 63u);
  wf[7] = static_cast<float>((u1 >> 10) & 63u);
  wf[8] = static_cast<float>((u1 >> 16) & 63u);
  wf[9] = static_cast<float>((u1 >> 22) & 63u);
  wf[10] = static_cast<float>((u1 >> 28) | ((u2 & 3u) << 4));
  wf[11] = static_cast<float>((u2 >> 2) & 63u);
  wf[12] = static_cast<float>((u2 >> 8) & 63u);
  wf[13] = static_cast<float>((u2 >> 14) & 63u);
  wf[14] = static_cast<float>((u2 >> 20) & 63u);
  wf[15] = static_cast<float>(u2 >> 26);
}

// v5 QMV: results_per_simdgroup output rows are processed INTERLEAVED inside
// the K loop (v2/v3 walk them serially in an outer loop), so the three
// speculative x rows are loaded into registers once per iteration and every
// x element (and the bias-side x sums) amortizes across all R weight rows.
// All products remain exact (6-bit int times bf16 in fp32); scale/bias are
// applied once per 16-value sub-block, matching v3's accuracy.
//
// packs_per_thread selects the weight stride per lane per K iteration:
// 4 -> 12 bytes (three aligned uint loads, block 512) which measured fastest
// on M3 Ultra; 8 -> 24 bytes (three aligned uint2 loads, block 1024) was
// consistently slower due to register pressure, as was software-pipelining
// the weight loads and bit-twiddled bf16->f32 x conversions.  Every small
// loop carries an explicit unroll(full) pragma: without them the Metal
// compiler left xf/u/wf indexed dynamically on the stack (5-10x slowdown).
template <
    typename T,
    int group_size,
    int results_per_simdgroup = 1,
    int packs_per_thread = 4>
METAL_FUNC void qmv_affine6_triplet_v5_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int R = results_per_simdgroup;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = 4;
  constexpr int bytes_per_pack = 3;
  constexpr int values_per_thread = pack_factor * packs_per_thread; // 16|32
  constexpr int bytes_per_thread = packs_per_thread * bytes_per_pack; // 12|24
  constexpr int words_per_thread = bytes_per_thread / 4; // 3|6
  constexpr int sub_blocks = values_per_thread / 16; // 1|2
  constexpr int block_size = values_per_thread * SIMD_SIZE; // 512|1024
  constexpr int scale_step_per_thread = group_size / values_per_thread; // 4|2

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row =
      tid.y * (num_simdgroups * R) + simd_gid * R;

  ws += out_row * in_vec_size_w + simd_lid * bytes_per_thread;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

  float results[3 * R];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 3 * R; ++i) {
    results[i] = 0.0f;
  }

  const device T* x_block = x;
  for (int k = 0; k < in_vec_size; k += block_size) {
    uint u[words_per_thread * R];
    float sc[R];
    float bs[R];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
      if constexpr (bytes_per_thread % 8 == 0) {
        const device uint2* packed =
            reinterpret_cast<const device uint2*>(ws + r * in_vec_size_w);
        #pragma clang loop unroll(full)
        for (int p = 0; p < words_per_thread / 2; ++p) {
          const uint2 a = packed[p];
          u[words_per_thread * r + 2 * p] = a.x;
          u[words_per_thread * r + 2 * p + 1] = a.y;
        }
      } else {
        const device uint* packed =
            reinterpret_cast<const device uint*>(ws + r * in_vec_size_w);
        #pragma clang loop unroll(full)
        for (int p = 0; p < words_per_thread; ++p) {
          u[words_per_thread * r + p] = packed[p];
        }
      }
      sc[r] = static_cast<float>(scales[r * in_vec_size_g]);
      bs[r] = static_cast<float>(biases[r * in_vec_size_g]);
    }

    float acc[3 * R];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 3 * R; ++i) {
      acc[i] = 0.0f;
    }
    float sums[3] = {0.0f, 0.0f, 0.0f};

    #pragma clang loop unroll(full)
    for (int sb = 0; sb < sub_blocks; ++sb) {
      float xf[3][16];
      #pragma clang loop unroll(full)
      for (int m = 0; m < 3; ++m) {
        const device vec<T, 4>* xv = reinterpret_cast<const device vec<T, 4>*>(
            x_block + m * in_vec_size + sb * 16);
        const vec<T, 4> v0 = xv[0];
        const vec<T, 4> v1 = xv[1];
        const vec<T, 4> v2 = xv[2];
        const vec<T, 4> v3 = xv[3];
        xf[m][0] = v0.x;
        xf[m][1] = v0.y;
        xf[m][2] = v0.z;
        xf[m][3] = v0.w;
        xf[m][4] = v1.x;
        xf[m][5] = v1.y;
        xf[m][6] = v1.z;
        xf[m][7] = v1.w;
        xf[m][8] = v2.x;
        xf[m][9] = v2.y;
        xf[m][10] = v2.z;
        xf[m][11] = v2.w;
        xf[m][12] = v3.x;
        xf[m][13] = v3.y;
        xf[m][14] = v3.z;
        xf[m][15] = v3.w;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
          s += xf[m][j];
        }
        sums[m] += s;
      }
      #pragma clang loop unroll(full)
      for (int r = 0; r < R; ++r) {
        float wf[16];
        unpack_affine6_v5_16(
            u[words_per_thread * r + 3 * sb],
            u[words_per_thread * r + 3 * sb + 1],
            u[words_per_thread * r + 3 * sb + 2],
            wf);
        #pragma clang loop unroll(full)
        for (int m = 0; m < 3; ++m) {
          float a = 0.0f;
          #pragma clang loop unroll(full)
          for (int j = 0; j < 16; ++j) {
            a += xf[m][j] * wf[j];
          }
          acc[3 * r + m] += a;
        }
      }
    }

    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
      #pragma clang loop unroll(full)
      for (int m = 0; m < 3; ++m) {
        results[3 * r + m] += sc[r] * acc[3 * r + m] + sums[m] * bs[r];
      }
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x_block += block_size;
  }

  #pragma clang loop unroll(full)
  for (int r = 0; r < R; ++r) {
    #pragma clang loop unroll(full)
    for (int m = 0; m < 3; ++m) {
      const float res = simd_sum(results[3 * r + m]);
      if (simd_lid == 0) {
        y[m * out_vec_size + r] = static_cast<T>(res);
      }
    }
  }
}

// Exact low-register M=3 specialization for Kimi K3's affine-6 QKV and
// full-rank gate projections. The stock QMV makes M a grid dimension and
// therefore issues three independent weight streams. Each SIMD group here
// finishes one output row at a time, loading its packed bytes once and keeping
// only three result accumulators live. qdot order, SIMD reduction, and final
// BF16 rounding remain unchanged.
template <typename T, int group_size, int results_per_simdgroup = 4>
METAL_FUNC void qmv_affine6_triplet_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int bits = 6;
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int bytes_per_thread = packs_per_thread * bytes_per_pack;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * bytes_per_thread;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

  // Disabling unrolling is intentional: it prevents the compiler from
  // retaining twelve output accumulators across all four rows.
#pragma clang loop unroll(disable)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    const device uint8_t* row_w = ws + row * in_vec_size_w;
    const device T* row_scale = scales + row * in_vec_size_g;
    const device T* row_bias = biases + row * in_vec_size_g;
    const device T* x_block = x;
    float result0 = 0.0f;
    float result1 = 0.0f;
    float result2 = 0.0f;

    for (int k = 0; k < in_vec_size; k += block_size) {
      const device uchar2* packed =
          reinterpret_cast<const device uchar2*>(row_w);
      const uchar2 packed0 = packed[0];
      const uchar2 packed1 = packed[1];
      const uchar2 packed2 = packed[2];
      const float scale = row_scale[0];
      const float bias = row_bias[0];

      result0 += qdot_affine6_triplet_block(
          x_block, packed0, packed1, packed2, scale, bias);
      result1 += qdot_affine6_triplet_block(
          x_block + in_vec_size, packed0, packed1, packed2, scale, bias);
      result2 += qdot_affine6_triplet_block(
          x_block + 2 * in_vec_size, packed0, packed1, packed2, scale, bias);

      row_w += block_size * bytes_per_pack / pack_factor;
      row_scale += block_size / group_size;
      row_bias += block_size / group_size;
      x_block += block_size;
    }

    result0 = simd_sum(result0);
    result1 = simd_sum(result1);
    result2 = simd_sum(result2);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result0);
      y[out_vec_size + row] = static_cast<T>(result1);
      y[2 * out_vec_size + row] = static_cast<T>(result2);
    }
  }
}

// Width-four counterpart to the exact Q3 triplet specialization. Kimi K3's
// intermediate verifier adds one independent input row; sharing the packed
// affine-6 stream across all four rows avoids issuing a fourth copy of the
// QKV/full-rank-gate weights while preserving each row's stock accumulation,
// SIMD reduction, and BF16 output boundary.
template <typename T, int group_size>
METAL_FUNC void qmv_affine6_k3_quad_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int bits = 6;
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int bytes_per_thread = packs_per_thread * bytes_per_pack;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * bytes_per_thread;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

  // Keep only the four verifier-row accumulators for one output row live.
#pragma clang loop unroll(disable)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    const device uint8_t* row_w = ws + row * in_vec_size_w;
    const device T* row_scale = scales + row * in_vec_size_g;
    const device T* row_bias = biases + row * in_vec_size_g;
    const device T* x_block = x;
    float result0 = 0.0f;
    float result1 = 0.0f;
    float result2 = 0.0f;
    float result3 = 0.0f;

    for (int k = 0; k < in_vec_size; k += block_size) {
      const device uchar2* packed =
          reinterpret_cast<const device uchar2*>(row_w);
      const uchar2 packed0 = packed[0];
      const uchar2 packed1 = packed[1];
      const uchar2 packed2 = packed[2];
      const float scale = row_scale[0];
      const float bias = row_bias[0];

      result0 += qdot_affine6_triplet_block(
          x_block, packed0, packed1, packed2, scale, bias);
      result1 += qdot_affine6_triplet_block(
          x_block + in_vec_size, packed0, packed1, packed2, scale, bias);
      result2 += qdot_affine6_triplet_block(
          x_block + 2 * in_vec_size, packed0, packed1, packed2, scale, bias);
      result3 += qdot_affine6_triplet_block(
          x_block + 3 * in_vec_size, packed0, packed1, packed2, scale, bias);

      row_w += block_size * bytes_per_pack / pack_factor;
      row_scale += block_size / group_size;
      row_bias += block_size / group_size;
      x_block += block_size;
    }

    result0 = simd_sum(result0);
    result1 = simd_sum(result1);
    result2 = simd_sum(result2);
    result3 = simd_sum(result3);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result0);
      y[out_vec_size + row] = static_cast<T>(result1);
      y[2 * out_vec_size + row] = static_cast<T>(result2);
      y[3 * out_vec_size + row] = static_cast<T>(result3);
    }
  }
}

// Small-M QMV tile that reuses each quantized weight value across a fixed
// number of input rows.  The per-output FP32 reduction order is identical to
// qmv_fast_impl: lanes own the same K values, qdot visits the same blocks, and
// simd_sum performs the same final reduction.  Only the independent M rows
// are colocated in one threadgroup.
template <typename T, int group_size, int bits, int rows_per_threadgroup>
METAL_FUNC void qmv_rowtile_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int packs_per_thread = bits == 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;
  typedef float U;

  thread U x_thread[rows_per_threadgroup][values_per_thread];
  thread U result[rows_per_threadgroup][results_per_simdgroup];
  for (int m = 0; m < rows_per_threadgroup; ++m) {
    for (int row = 0; row < results_per_simdgroup; ++row) {
      result[m][row] = 0.0f;
    }
  }

  const int first_m = tid.x * rows_per_threadgroup;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += first_m * in_vec_size + simd_lid * values_per_thread;
  y += first_m * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    U sums[rows_per_threadgroup];
    for (int m = 0; m < rows_per_threadgroup; ++m) {
      if (first_m + m < M) {
        sums[m] = load_vector<T, U, values_per_thread, bits>(
            x + m * in_vec_size, x_thread[m]);
      }
    }

    for (int row = 0; row < results_per_simdgroup; ++row) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device T* sl = scales + row * in_vec_size_g;
      const device T* bl = biases + row * in_vec_size_g;
      U s = sl[0];
      U b = bl[0];
      if (bits == 8) {
        // Make cross-row reuse explicit.  Calling qdot independently for each
        // M row leaves the compiler free to issue the same device loads more
        // than once; this fixed-size register tile reads every byte once.
        U w_thread[values_per_thread];
        for (int i = 0; i < values_per_thread; ++i) {
          w_thread[i] = wl[i];
        }
        for (int m = 0; m < rows_per_threadgroup; ++m) {
          if (first_m + m < M) {
            U accum = 0.0f;
            for (int i = 0; i < values_per_thread; ++i) {
              accum += x_thread[m][i] * w_thread[i];
            }
            result[m][row] += s * accum + sums[m] * b;
          }
        }
      } else {
        for (int m = 0; m < rows_per_threadgroup; ++m) {
          if (first_m + m < M) {
            result[m][row] += qdot<U, values_per_thread, bits>(
                wl, x_thread[m], s, b, sums[m]);
          }
        }
      }
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int m = 0; m < rows_per_threadgroup; ++m) {
    if (first_m + m < M) {
      for (int row = 0; row < results_per_simdgroup; ++row) {
        result[m][row] = simd_sum(result[m][row]);
        if (simd_lid == 0) {
          y[m * out_vec_size + row] = static_cast<T>(result[m][row]);
        }
      }
    }
  }
}


// Register-prefetch (software-pipelined, depth 2) sibling of
// qmv_rowtile_impl, specialized for the 8-bit affine path.  Each k iteration
// first snapshots the prefetched weight bytes / scale / bias registers for
// all four output rows, immediately issues the next block's loads, and only
// then runs this block's FMAs, so device-memory latency hides behind the
// compute.  The per-output float arithmetic and its order are identical to
// qmv_rowtile_impl, keeping the output bit-exact.
template <typename T, int group_size, int bits, int rows_per_threadgroup>
METAL_FUNC void qmv_rowtile_pf_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 8, "K3 rowtile prefetch is specialized for 8 bits");
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;
  typedef float U;

  thread U x_thread[rows_per_threadgroup][values_per_thread];
  thread U result[rows_per_threadgroup][results_per_simdgroup];
  for (int m = 0; m < rows_per_threadgroup; ++m) {
    for (int row = 0; row < results_per_simdgroup; ++row) {
      result[m][row] = 0.0f;
    }
  }

  const int first_m = tid.x * rows_per_threadgroup;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += first_m * in_vec_size + simd_lid * values_per_thread;
  y += first_m * out_vec_size + out_row;

  // Prefetch block 0 for all four output rows.  Each row's eight weight
  // bytes are held as one packed uint2 (two 32-bit words) so the in-flight
  // buffer costs two registers per row instead of eight byte slots; the
  // little-endian byte cracks below reproduce wl[0..7] exactly.
  static_assert(
      values_per_thread == 8, "K3 rowtile prefetch expects 8 values/thread");
  thread uint2 pw[results_per_simdgroup];
  thread U ps[results_per_simdgroup];
  thread U pb[results_per_simdgroup];
#pragma clang loop unroll(full)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    pw[row] = *(const device uint2*)(ws + row * in_vec_size_w);
    ps[row] = *(scales + row * in_vec_size_g);
    pb[row] = *(biases + row * in_vec_size_g);
  }

  // Main loop covers all but the final block and prefetches unconditionally
  // (no branch in the body); the final block is peeled below.
  for (int k = 0; k < in_vec_size - block_size; k += block_size) {
    uint2 cw[results_per_simdgroup];
    U cs[results_per_simdgroup];
    U cb[results_per_simdgroup];
#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      cw[row] = pw[row];
      cs[row] = ps[row];
      cb[row] = pb[row];
    }

    // Issue the next block's loads before this block's FMAs.
    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      pw[row] = *(const device uint2*)(ws + row * in_vec_size_w);
      ps[row] = *(scales + row * in_vec_size_g);
      pb[row] = *(biases + row * in_vec_size_g);
    }

    U sums[rows_per_threadgroup];
#pragma clang loop unroll(full)
    for (int m = 0; m < rows_per_threadgroup; ++m) {
      if (first_m + m < M) {
        sums[m] = load_vector<T, U, values_per_thread, bits>(
            x + m * in_vec_size, x_thread[m]);
      }
    }

#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      U s = cs[row];
      U b = cb[row];
      U w_thread[values_per_thread];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        w_thread[i] = U((cw[row].x >> (8 * i)) & 0xff);
        w_thread[4 + i] = U((cw[row].y >> (8 * i)) & 0xff);
      }
#pragma clang loop unroll(full)
      for (int m = 0; m < rows_per_threadgroup; ++m) {
        if (first_m + m < M) {
          U accum = 0.0f;
#pragma clang loop unroll(full)
          for (int i = 0; i < values_per_thread; ++i) {
            accum += x_thread[m][i] * w_thread[i];
          }
          result[m][row] += s * accum + sums[m] * b;
        }
      }
    }

    x += block_size;
  }

  // Peeled final block: consume the last prefetched registers.
  {
    U sums[rows_per_threadgroup];
#pragma clang loop unroll(full)
    for (int m = 0; m < rows_per_threadgroup; ++m) {
      if (first_m + m < M) {
        sums[m] = load_vector<T, U, values_per_thread, bits>(
            x + m * in_vec_size, x_thread[m]);
      }
    }

#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      U s = ps[row];
      U b = pb[row];
      U w_thread[values_per_thread];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        w_thread[i] = U((pw[row].x >> (8 * i)) & 0xff);
        w_thread[4 + i] = U((pw[row].y >> (8 * i)) & 0xff);
      }
#pragma clang loop unroll(full)
      for (int m = 0; m < rows_per_threadgroup; ++m) {
        if (first_m + m < M) {
          U accum = 0.0f;
#pragma clang loop unroll(full)
          for (int i = 0; i < values_per_thread; ++i) {
            accum += x_thread[m][i] * w_thread[i];
          }
          result[m][row] += s * accum + sums[m] * b;
        }
      }
    }
  }

  for (int m = 0; m < rows_per_threadgroup; ++m) {
    if (first_m + m < M) {
      for (int row = 0; row < results_per_simdgroup; ++row) {
        result[m][row] = simd_sum(result[m][row]);
        if (simd_lid == 0) {
          y[m * out_vec_size + row] = static_cast<T>(result[m][row]);
        }
      }
    }
  }
}

template <typename T, int group_size, int bits, int NA>
METAL_FUNC void qmv_k3_crossrow_wide(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const int first_m,
    const int out_row,
    uint simd_lid) {
  static_assert(bits == 8, "K3 crossrow QMV is specialized for 8-bit affine");
  static_assert(NA >= 2 && NA <= 4, "K3 crossrow QMV covers NA in [2, 4]");
  constexpr int packs_per_thread = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  typedef float U;
  typedef vec<U, NA> VF;

  const device uint8_t* ws = (const device uint8_t*)w;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += first_m * in_vec_size + simd_lid * values_per_thread;
  y += first_m * out_vec_size + out_row;

  VF result[results_per_simdgroup];
  for (int row = 0; row < results_per_simdgroup; ++row) {
    result[row] = VF(0.0f);
  }

  for (int k = 0; k < in_vec_size; k += block_size) {
    // Cross-row sharing (mlxfast qmv_fast_crossrow structure): the NA input
    // rows live in vector lanes, so each weight byte is read once and applied
    // to every row with one vector FMA.  Per-lane float order is identical to
    // qmv_rowtile_impl's scalar path, keeping the output bit-exact.
    VF a[values_per_thread];
    VF sums = VF(0.0f);
    for (int m = 0; m < NA; ++m) {
      const device T* xm = x + m * in_vec_size;
      for (int i = 0; i < values_per_thread; ++i) {
        U v = xm[i];
        a[i][m] = v;
        sums[m] += v;
      }
    }

    for (int row = 0; row < results_per_simdgroup; ++row) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device T* sl = scales + row * in_vec_size_g;
      const device T* bl = biases + row * in_vec_size_g;
      U s = sl[0];
      U b = bl[0];
      VF accum = VF(0.0f);
      for (int i = 0; i < values_per_thread; ++i) {
        accum += a[i] * U(wl[i]);
      }
      result[row] += s * accum + sums * b;
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; ++row) {
    for (int m = 0; m < NA; ++m) {
      const U reduced = simd_sum(result[row][m]);
      if (simd_lid == 0) {
        y[m * out_vec_size + row] = static_cast<T>(reduced);
      }
    }
  }
}

// Register-prefetch (software-pipelined, depth 2) sibling of
// qmv_k3_crossrow_wide.  The next k-block's weight bytes and scale/bias pairs
// for all four output rows are loaded into registers before the current
// block's vector FMAs are issued.  The per-lane float arithmetic and its
// order are identical to qmv_k3_crossrow_wide, keeping the output bit-exact.
template <typename T, int group_size, int bits, int NA>
METAL_FUNC void qmv_k3_crossrow_wide_pf(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const int first_m,
    const int out_row,
    uint simd_lid) {
  static_assert(bits == 8, "K3 crossrow QMV is specialized for 8-bit affine");
  static_assert(NA >= 2 && NA <= 4, "K3 crossrow QMV covers NA in [2, 4]");
  constexpr int packs_per_thread = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  typedef float U;
  typedef vec<U, NA> VF;

  const device uint8_t* ws = (const device uint8_t*)w;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += first_m * in_vec_size + simd_lid * values_per_thread;
  y += first_m * out_vec_size + out_row;

  VF result[results_per_simdgroup];
  for (int row = 0; row < results_per_simdgroup; ++row) {
    result[row] = VF(0.0f);
  }

  // Prefetch block 0 for all four output rows.  Each row's eight weight
  // bytes are held as one packed uint2 (two 32-bit words); the little-endian
  // byte cracks below reproduce wl[0..7] exactly.
  static_assert(
      values_per_thread == 8, "K3 crossrow prefetch expects 8 values/thread");
  thread uint2 pw[results_per_simdgroup];
  thread U ps[results_per_simdgroup];
  thread U pb[results_per_simdgroup];
#pragma clang loop unroll(full)
  for (int row = 0; row < results_per_simdgroup; ++row) {
    pw[row] = *(const device uint2*)(ws + row * in_vec_size_w);
    ps[row] = *(scales + row * in_vec_size_g);
    pb[row] = *(biases + row * in_vec_size_g);
  }

  // Main loop covers all but the final block and prefetches unconditionally
  // (no branch in the body); the final block is peeled below.
  for (int k = 0; k < in_vec_size - block_size; k += block_size) {
    uint2 cw[results_per_simdgroup];
    U cs[results_per_simdgroup];
    U cb[results_per_simdgroup];
#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      cw[row] = pw[row];
      cs[row] = ps[row];
      cb[row] = pb[row];
    }

    // Issue the next block's loads before this block's FMAs.
    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      pw[row] = *(const device uint2*)(ws + row * in_vec_size_w);
      ps[row] = *(scales + row * in_vec_size_g);
      pb[row] = *(biases + row * in_vec_size_g);
    }

    VF a[values_per_thread];
    VF sums = VF(0.0f);
#pragma clang loop unroll(full)
    for (int m = 0; m < NA; ++m) {
      const device T* xm = x + m * in_vec_size;
#pragma clang loop unroll(full)
      for (int i = 0; i < values_per_thread; ++i) {
        U v = xm[i];
        a[i][m] = v;
        sums[m] += v;
      }
    }

#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      U s = cs[row];
      U b = cb[row];
      U w_thread[values_per_thread];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        w_thread[i] = U((cw[row].x >> (8 * i)) & 0xff);
        w_thread[4 + i] = U((cw[row].y >> (8 * i)) & 0xff);
      }
      VF accum = VF(0.0f);
#pragma clang loop unroll(full)
      for (int i = 0; i < values_per_thread; ++i) {
        accum += a[i] * w_thread[i];
      }
      result[row] += s * accum + sums * b;
    }

    x += block_size;
  }

  // Peeled final block: consume the last prefetched registers.
  {
    VF a[values_per_thread];
    VF sums = VF(0.0f);
#pragma clang loop unroll(full)
    for (int m = 0; m < NA; ++m) {
      const device T* xm = x + m * in_vec_size;
#pragma clang loop unroll(full)
      for (int i = 0; i < values_per_thread; ++i) {
        U v = xm[i];
        a[i][m] = v;
        sums[m] += v;
      }
    }

#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      U s = ps[row];
      U b = pb[row];
      U w_thread[values_per_thread];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        w_thread[i] = U((pw[row].x >> (8 * i)) & 0xff);
        w_thread[4 + i] = U((pw[row].y >> (8 * i)) & 0xff);
      }
      VF accum = VF(0.0f);
#pragma clang loop unroll(full)
      for (int i = 0; i < values_per_thread; ++i) {
        accum += a[i] * w_thread[i];
      }
      result[row] += s * accum + sums * b;
    }
  }

  for (int row = 0; row < results_per_simdgroup; ++row) {
    for (int m = 0; m < NA; ++m) {
      const U reduced = simd_sum(result[row][m]);
      if (simd_lid == 0) {
        y[m * out_vec_size + row] = static_cast<T>(reduced);
      }
    }
  }
}

template <typename T, int group_size, int bits>
METAL_FUNC void qmv_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int packs_per_thread = 1;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();

  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

  if (out_row >= out_vec_size) {
    return;
  }

  // In this case we need to properly guard all our reads because there isn't
  // even 1 tile in the matrix
  if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
    ws +=
        out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] +=
            qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      biases += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe<T, U, values_per_thread, bits>(
          x, x_thread, remaining);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] += qdot_safe<U, values_per_thread, bits>(
            wl, x_thread, s, b, sum, remaining);
      }
    }

    for (int row = 0;
         row < results_per_simdgroup && out_row + row < out_vec_size;
         row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }

  // In this case the last tile is moved back to redo some output values
  else {
    ws += used_out_row * in_vec_size_w +
        simd_lid * packs_per_thread * bytes_per_pack;
    scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + used_out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] +=
            qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      biases += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe<T, U, values_per_thread, bits>(
          x, x_thread, remaining);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] += qdot_safe<U, values_per_thread, bits>(
            wl, x_thread, s, b, sum, remaining);
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

template <typename T, const int group_size, const int bits>
METAL_FUNC void qvm_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const int in_vec_size,
    const int out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  constexpr int tn = 32 / pack_factor;
  constexpr int block_size = SIMD_SIZE;

  using W_T =
      typename ConditionalType<power_of_2_bits, uint32_t, uint8_t>::type;
  const device W_T* ws = (const device W_T*)w;

  typedef float U;
  typedef struct {
    W_T wi[tn * bytes_per_pack];
  } vec_w;

  thread vec_w w_local;
  thread U result[tn * pack_factor] = {0};
  thread U scale = 1;
  thread U bias = 0;
  thread U x_local = 0;

  // Adjust positions
  const int out_vec_size_w = out_vec_size * bytes_per_pack / pack_factor;
  const int out_vec_size_g = out_vec_size / group_size;
  int out_col = pack_factor * tn * (tid.y * num_simdgroups + simd_gid);
  ws += out_col * bytes_per_pack / pack_factor + simd_lid * out_vec_size_w;
  scales += out_col / group_size + simd_lid * out_vec_size_g;
  biases += out_col / group_size + simd_lid * out_vec_size_g;
  x += tid.x * in_vec_size + simd_lid;
  y += tid.x * out_vec_size + out_col;

  if (out_col >= out_vec_size) {
    return;
  }

  // Loop over in_vec in blocks of block_size
  int remaining = in_vec_size % block_size;
  if (remaining == 0) {
    for (int i = 0; i < in_vec_size; i += block_size) {
      x_local = *x;
      scale = *scales;
      bias = *biases;
      w_local = *((device vec_w*)ws);
      qouter<U, tn * pack_factor, bits>(
          (thread uint8_t*)&w_local, x_local, scale, bias, result);

      x += block_size;
      scales += block_size * out_vec_size_g;
      biases += block_size * out_vec_size_g;
      ws += block_size * out_vec_size_w;
    }
  } else {
    for (int i = block_size; i < in_vec_size; i += block_size) {
      x_local = *x;
      scale = *scales;
      bias = *biases;
      w_local = *((device vec_w*)ws);

      qouter<U, tn * pack_factor, bits>(
          (thread uint8_t*)&w_local, x_local, scale, bias, result);

      x += block_size;
      scales += block_size * out_vec_size_g;
      biases += block_size * out_vec_size_g;
      ws += block_size * out_vec_size_w;
    }
    if (static_cast<int>(simd_lid) < remaining) {
      x_local = *x;
      scale = *scales;
      bias = *biases;
      w_local = *((device vec_w*)ws);
    } else {
      x_local = 0;
      scale = 0;
      bias = 0;
    }
    qouter<U, tn * pack_factor, bits>(
        (thread uint8_t*)&w_local, x_local, scale, bias, result);
  }

// Accumulate in the simdgroup
#pragma clang loop unroll(full)
  for (int k = 0; k < tn * pack_factor; k++) {
    result[k] = simd_sum(result[k]);
  }

  // Store the result
  if (simd_lid == 0) {
#pragma clang loop unroll(full)
    for (int k = 0; k < tn * pack_factor; k++) {
      y[k] = static_cast<T>(result[k]);
    }
  }
}

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
METAL_FUNC void qmm_t_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& K_eff,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  // Instantiate the appropriate BlockMMA and Loader
  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  // Set the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += y_col * K_g;
  biases += y_col * K_g;
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <
    typename T,
    const int group_size,
    const int bits,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
METAL_FUNC void qmm_n_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  // Instantiate the appropriate BlockMMA and Loader
  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, false, BK_padded, BN_padded>;
  using loader_x_t = mlx::steel::
      BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE, 1, 4>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      0,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  auto wl = (const device uint8_t*)w;

  // Set the block
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  x += y_row * static_cast<int64_t>(K);
  wl += y_col * bytes_per_pack / pack_factor;
  scales += y_col / group_size;
  biases += y_col / group_size;
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  const short num_els = min(BM, M - y_row);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, biases, N, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, num_els));
      loader_w.load_safe(short2(BN, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, BM));
      loader_w.load_safe(short2(BN, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM) {
    mma_op.store_result_safe(y, N, short2(BN, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <typename T>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device T*& scales,
    const device T*& biases,
    device T*& y,
    int output_stride,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int64_t* b_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx = tid.z;
  uint32_t w_idx = tid.z;
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
    biases += w_idx * b_strides[0];
  } else {
    ulong3 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, b_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
    biases += idx.z;
  }
  y += tid.z * output_stride;
}

template <typename T>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device T*& scales,
    const device T*& biases,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    int output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int64_t* b_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx;
  uint32_t w_idx;
  if (batch_ndims == 1) {
    x_idx = lhs_indices[tid.z * lhs_strides[0]];
    w_idx = rhs_indices[tid.z * rhs_strides[0]];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        tid.z, batch_shape, lhs_strides, rhs_strides, batch_ndims);
    x_idx = lhs_indices[idx.x];
    w_idx = rhs_indices[idx.y];
  }
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
    biases += w_idx * b_strides[0];
  } else {
    ulong3 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, b_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
    biases += idx.z;
  }
  y += tid.z * output_stride;
}

template <typename T, int group_size, int bits, int D, bool batched>
[[kernel]] void affine_qmv_quad(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  qmv_quad_impl<T, group_size, bits, D>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      quad_gid,
      quad_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void affine_qmv_fast(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  qmv_fast_impl<T, group_size, bits>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, int rows_per_threadgroup>
[[kernel]] void affine_qmv_rowtile(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  qmv_rowtile_impl<T, group_size, bits, rows_per_threadgroup>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      M,
      tid,
      simd_gid,
      simd_lid);
}


template <typename T, int group_size, int bits, int rows_per_threadgroup>
[[kernel]] void affine_qmv_crossrow(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  const int first_m = int(tid.x) * rows_per_threadgroup;
  if (first_m >= M) {
    return;
  }
  const int out_row = int(tid.y) * (num_simdgroups * results_per_simdgroup) +
      int(simd_gid) * results_per_simdgroup;
  // The host only routes M with a tail of 0 or 2 here, so the ragged group is
  // always a valid two-row call; no in-kernel bounds guard is needed.
  if (M - first_m >= rows_per_threadgroup) {
    qmv_k3_crossrow_wide<T, group_size, bits, rows_per_threadgroup>(
        w, scales, biases, x, y, in_vec_size, out_vec_size,
        first_m, out_row, simd_lid);
  } else {
    qmv_k3_crossrow_wide<T, group_size, bits, 2>(
        w, scales, biases, x, y, in_vec_size, out_vec_size,
        first_m, out_row, simd_lid);
  }
}

template <typename T, int group_size, int bits, int rows_per_threadgroup>
[[kernel]] void affine_qmv_rowtile_pf(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  qmv_rowtile_pf_impl<T, group_size, bits, rows_per_threadgroup>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      M,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, int rows_per_threadgroup>
[[kernel]] void affine_qmv_crossrow_pf(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  const int first_m = int(tid.x) * rows_per_threadgroup;
  if (first_m >= M) {
    return;
  }
  const int out_row = int(tid.y) * (num_simdgroups * results_per_simdgroup) +
      int(simd_gid) * results_per_simdgroup;
  // The host only routes M with a tail of 0 or 2 here, so the ragged group is
  // always a valid two-row call; no in-kernel bounds guard is needed.
  if (M - first_m >= rows_per_threadgroup) {
    qmv_k3_crossrow_wide_pf<T, group_size, bits, rows_per_threadgroup>(
        w, scales, biases, x, y, in_vec_size, out_vec_size,
        first_m, out_row, simd_lid);
  } else {
    qmv_k3_crossrow_wide_pf<T, group_size, bits, 2>(
        w, scales, biases, x, y, in_vec_size, out_vec_size,
        first_m, out_row, simd_lid);
  }
}

template <typename T, int group_size, int bits>
[[kernel]] void affine_qmv_triplet(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet specialization requires 6 bits");
  qmv_affine6_triplet_impl<T, group_size, 4>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

// Narrow-N sibling of affine_qmv_triplet.  One output row per SIMD group
// quadruples the launched threadgroup count, which is what the N=6144 and
// N=7168 projections need; the per-output reduction is unchanged.
template <typename T, const int group_size, const int bits>
[[kernel]] void affine8_qmv_triplet_r1(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 8, "The K3 affine8 Q3 triplet requires 8 bits");
  qmv_affine8_triplet_impl<T, group_size, 1>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet_r2(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet specialization requires 6 bits");
  qmv_affine6_triplet_impl<T, group_size, 2>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet_r1(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet specialization requires 6 bits");
  qmv_affine6_triplet_impl<T, group_size, 1>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet3_r1(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v3 requires 6 bits");
  qmv_affine6_triplet_v3_impl<T, group_size, 1>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet3_r2(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v3 requires 6 bits");
  qmv_affine6_triplet_v3_impl<T, group_size, 2>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet3_r4(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v3 requires 6 bits");
  qmv_affine6_triplet_v3_impl<T, group_size, 4>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet3pf_r1(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v3 prefetch requires 6 bits");
  qmv_affine6_triplet_v3_pf_impl<T, group_size, 1>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet3pf_r2(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v3 prefetch requires 6 bits");
  qmv_affine6_triplet_v3_pf_impl<T, group_size, 2>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet3pf_r4(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v3 prefetch requires 6 bits");
  qmv_affine6_triplet_v3_pf_impl<T, group_size, 4>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet4_r1(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v4 requires 6 bits");
  qmv_affine6_triplet_v4_impl<T, group_size, 1>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet4_r2(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v4 requires 6 bits");
  qmv_affine6_triplet_v4_impl<T, group_size, 2>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet4_r4(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v4 requires 6 bits");
  qmv_affine6_triplet_v4_impl<T, group_size, 4>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet5_r1(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v5 requires 6 bits");
  qmv_affine6_triplet_v5_impl<T, group_size, 1, 4>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet5_r2(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v5 requires 6 bits");
  qmv_affine6_triplet_v5_impl<T, group_size, 2, 4>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_qmv_triplet5_r4(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q3 triplet v5 requires 6 bits");
  qmv_affine6_triplet_v5_impl<T, group_size, 4, 4>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void affine_qmv_k3_quad(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(bits == 6, "The K3 Q4 quad specialization requires 6 bits");
  qmv_affine6_k3_quad_impl<T, group_size>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits, bool batched>
[[kernel]] void affine_qmv(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  qmv_impl<T, group_size, bits>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits, bool batched>
[[kernel]] void affine_qvm(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  qvm_impl<T, group_size, bits>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, const int group_size, const int bits, int split_k = 32>
[[kernel]] void affine_qvm_split_k(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    const constant int& final_block_size [[buffer(15)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      y,
      out_vec_size * M,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);

  // When (in_vec_size % split_k != 0) the final block needs to be smaller
  int in_vec_size_adj =
      tid.z % split_k == split_k - 1 ? final_block_size : in_vec_size;

  qvm_impl<T, group_size, bits>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size_adj,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    const bool batched,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
[[kernel]] void affine_qmm_t(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& x_batch_ndims [[buffer(8)]],
    const constant int* x_shape [[buffer(9)]],
    const constant int64_t* x_strides [[buffer(10)]],
    const constant int& w_batch_ndims [[buffer(11)]],
    const constant int* w_shape [[buffer(12)]],
    const constant int64_t* w_strides [[buffer(13)]],
    const constant int64_t* s_strides [[buffer(14)]],
    const constant int64_t* b_strides [[buffer(15)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  if (batched) {
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  qmm_t_impl<T, group_size, bits, aligned_N, BM, BK, BN>(
      w,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      K,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
[[kernel]] void affine_qmm_t_splitk(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& k_partition_size [[buffer(8)]],
    const constant int& split_k_partition_stride [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  const int k_start = tid.z * k_partition_size;
  x += k_start;

  auto wl = (const device uint8_t*)w;
  wl += k_start * bytes_per_pack / pack_factor;
  scales += k_start / group_size;
  biases += k_start / group_size;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  qmm_t_impl<T, group_size, bits, aligned_N, BM, BK, BN>(
      (const device uint32_t*)wl,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    const int group_size,
    const int bits,
    const bool batched,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
[[kernel]] void affine_qmm_n(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& x_batch_ndims [[buffer(8)]],
    const constant int* x_shape [[buffer(9)]],
    const constant int64_t* x_strides [[buffer(10)]],
    const constant int& w_batch_ndims [[buffer(11)]],
    const constant int* w_shape [[buffer(12)]],
    const constant int64_t* w_strides [[buffer(13)]],
    const constant int64_t* s_strides [[buffer(14)]],
    const constant int64_t* b_strides [[buffer(15)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  if (batched) {
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }

  qmm_n_impl<T, group_size, bits, BM, BK, BN>(
      w, scales, biases, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool derive_affine2_bias = false>
[[kernel]] void affine_gather_qmv_fast(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmv_fast_impl<T, group_size, bits, derive_affine2_bias>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void affine_gather_qmv(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmv_impl<T, group_size, bits>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void affine_gather_qvm(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qvm_impl<T, group_size, bits>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
[[kernel]] void affine_gather_qmm_t(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant int& M [[buffer(9)]],
    const constant int& x_batch_ndims [[buffer(10)]],
    const constant int* x_shape [[buffer(11)]],
    const constant int64_t* x_strides [[buffer(12)]],
    const constant int& w_batch_ndims [[buffer(13)]],
    const constant int* w_shape [[buffer(14)]],
    const constant int64_t* w_strides [[buffer(15)]],
    const constant int64_t* s_strides [[buffer(16)]],
    const constant int64_t* b_strides [[buffer(17)]],
    const constant int& batch_ndims [[buffer(18)]],
    const constant int* batch_shape [[buffer(19)]],
    const constant int64_t* lhs_strides [[buffer(20)]],
    const constant int64_t* rhs_strides [[buffer(21)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmm_t_impl<T, group_size, bits, aligned_N, BM, BK, BN>(
      w,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      K,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    const int group_size,
    const int bits,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
[[kernel]] void affine_gather_qmm_n(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant int& M [[buffer(9)]],
    const constant int& x_batch_ndims [[buffer(10)]],
    const constant int* x_shape [[buffer(11)]],
    const constant int64_t* x_strides [[buffer(12)]],
    const constant int& w_batch_ndims [[buffer(13)]],
    const constant int* w_shape [[buffer(14)]],
    const constant int64_t* w_strides [[buffer(15)]],
    const constant int64_t* s_strides [[buffer(16)]],
    const constant int64_t* b_strides [[buffer(17)]],
    const constant int& batch_ndims [[buffer(18)]],
    const constant int* batch_shape [[buffer(19)]],
    const constant int64_t* lhs_strides [[buffer(20)]],
    const constant int64_t* rhs_strides [[buffer(21)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmm_n_impl<T, group_size, bits, BM, BK, BN>(
      w, scales, biases, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose,
    bool derive_affine2_bias = false>
[[kernel]] void affine_gather_qmm_rhs(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device T* scales [[buffer(2)]],
    const device T* biases [[buffer(3)]],
    const device uint32_t* indices [[buffer(4)]],
    device T* y [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      false,
      transpose,
      BK_padded,
      transpose ? BK_padded : BN_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      derive_affine2_bias>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[transpose ? BN * BK_padded : BK * BN_padded];

  // Compute the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int N_w = N * bytes_per_pack / pack_factor;
  const int N_g = N / group_size;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? N * K_w : K * N_w;
  const size_t stride_s = transpose ? N * K_g : K * N_g;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  // Prepare threadgroup bounds
  const short tgp_bm = align_M ? BM : short(min(BM, M - y_row));
  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  // Calculate the final tiles in the case that K is not aligned
  const int k_remain = K - K_it * BK;
  const short2 tile_x = short2(k_remain, tgp_bm);
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  // Move x and output to the correct block
  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? y_col_long * K_g : y_col / group_size;
  biases += transpose ? y_col_long * K_g : y_col / group_size;

  // Do as many matmuls as necessary
  uint32_t index;
  short offset;
  uint32_t index_next = indices[y_row];
  short offset_next = 0;
  int n = 0;
  while (n < tgp_bm) {
    n++;
    offset = offset_next;
    index = index_next;
    offset_next = tgp_bm;
    for (; n < tgp_bm; n++) {
      if (indices[y_row + n] != index) {
        offset_next = n;
        index_next = indices[y_row + n];
        break;
      }
    }
    threadgroup_barrier(mem_flags::mem_none);

    // Prepare threadgroup mma operation
    thread mma_t mma_op(simd_group_id, simd_lane_id);

    // Prepare threadgroup loading operations
    thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
    thread loader_w_t loader_w(
        wl + index * stride_w,
        scales + index * stride_s,
        biases + index * stride_s,
        transpose ? K : N,
        Ws,
        simd_group_id,
        simd_lane_id);

    // Matrices are all aligned check nothing
    if (align_M && align_N) {
      gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
      if (!align_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
      }

      // Store results to device memory
      if (offset_next - offset == BM) {
        mma_op.store_result(y, N);
      } else {
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(BN, offset_next));
      }
    } else {
      // Tile aligned so check outside of the hot loop
      if ((align_M || tgp_bm == BM) && (align_N || tgp_bn == BN)) {
        gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(
              Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }

        // Store results to device memory
        if (offset_next - offset == BM) {
          mma_op.store_result(y, N);
        } else {
          mma_op.store_result_slice(
              y, N, short2(0, offset), short2(BN, offset_next));
        }
      }

      // Tile partially aligned check rows
      else if (align_N || tgp_bn == BN) {
        gemm_loop_unaligned<false, true, transpose>(
            Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(
              Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(BN, offset_next));
      }

      // Tile partially aligned check cols
      else if (align_M || tgp_bm == BM) {
        gemm_loop_unaligned<true, false, transpose>(
            Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(
              Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(tgp_bn, offset_next));
      }

      // Nothing aligned so check both rows and cols
      else {
        gemm_loop_unaligned<false, false, transpose>(
            Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(
              Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(tgp_bn, offset_next));
      }
    }
  }
}

// Build one compact task for every BM-row block within an expert run.  The
// input indices are already sorted by mlx-lm.  Each expert-run leader scans its
// run and claims a compact task range with one atomic, keeping construction
// parallel while the indirect QMM launch avoids a host readback and empty task
// groups.
[[kernel]] void k3_affine2_build_expert_tasks(
    const device uint32_t* indices [[buffer(0)]],
    device atomic_uint* task_grid [[buffer(1)]],
    device uint32_t* task_starts [[buffer(2)]],
    device uint32_t* task_lengths [[buffer(3)]],
    device uint32_t* task_experts [[buffer(4)]],
    const constant uint32_t& M [[buffer(5)]],
    const constant uint32_t& BM [[buffer(6)]],
    const constant uint32_t& task_capacity [[buffer(7)]],
    const constant uint32_t& groups_x [[buffer(8)]],
    uint32_t row [[thread_position_in_grid]]) {
  if (row >= M) {
    return;
  }
  const uint32_t expert = indices[row];
  if (row > 0 && indices[row - 1] == expert) {
    return;
  }

  uint32_t end = row + 1;
  while (end < M && indices[end] == expert) {
    ++end;
  }
  const uint32_t blocks = (end - row + BM - 1) / BM;
  const uint32_t base =
      atomic_fetch_add_explicit(task_grid + 1, blocks, memory_order_relaxed);
  if (base + blocks > task_capacity) {
    return;
  }
  for (uint32_t block = 0; block < blocks; ++block) {
    const uint32_t start = row + block * BM;
    const uint32_t task = base + block;
    task_starts[task] = start;
    task_lengths[task] = min(BM, end - start);
    task_experts[task] = expert;
  }
  if (row == 0) {
    // Metal's indirect-dispatch argument layout is uint3(x, y, z).
    atomic_store_explicit(task_grid, groups_x, memory_order_relaxed);
    atomic_store_explicit(task_grid + 2, 1, memory_order_relaxed);
  }
}

template <
    typename T,
    int group_size,
    int bits,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose,
    bool derive_affine2_bias = false,
    bool cache_group_params = false>
[[kernel]] void affine_gather_qmm_rhs_tasks(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device T* scales [[buffer(2)]],
    const device T* biases [[buffer(3)]],
    const device uint32_t* task_starts [[buffer(4)]],
    const device uint32_t* task_lengths [[buffer(5)]],
    const device uint32_t* task_experts [[buffer(6)]],
    const device uint32_t* task_grid [[buffer(7)]],
    device T* y [[buffer(8)]],
    const constant int& M [[buffer(9)]],
    const constant int& N [[buffer(10)]],
    const constant int& K [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  const uint32_t task = tid.y;
  if (task >= task_grid[1]) {
    return;
  }

  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      false,
      transpose,
      BK_padded,
      transpose ? BK_padded : BN_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      derive_affine2_bias,
      cache_group_params>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[transpose ? BN * BK_padded : BK * BN_padded];

  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int N_w = N * bytes_per_pack / pack_factor;
  const int N_g = N / group_size;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? N * K_w : K * N_w;
  const size_t stride_s = transpose ? N * K_g : K * N_g;
  const int y_row = task_starts[task];
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);
  const short tgp_bm = short(task_lengths[task]);
  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));
  const uint32_t index = task_experts[task];
  // Rows after an expert's partial block are safe scratch inputs: GEMM rows
  // are independent, and the masked store below writes only this task's rows.
  // This keeps every nonterminal expert block on the aligned loader/MMA path
  // without physically padding or compacting the routed activations.  Only the
  // final physical tail can cross the x allocation and requires checked loads.
  const bool full_x_tile = y_row + BM <= M;

  const int k_remain = K - K_it * BK;
  const short2 tile_x = short2(k_remain, tgp_bm);
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? y_col_long * K_g : y_col / group_size;
  biases += transpose ? y_col_long * K_g : y_col / group_size;

  thread mma_t mma_op(simd_group_id, simd_lane_id);
  thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
  thread loader_w_t loader_w(
      wl + index * stride_w,
      scales + index * stride_s,
      biases + index * stride_s,
      transpose ? K : N,
      Ws,
      simd_group_id,
      simd_lane_id);

  if (full_x_tile && tgp_bn == BN) {
    gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    if (tgp_bm == BM) {
      mma_op.store_result(y, N);
    } else {
      mma_op.store_result_slice(y, N, short2(0, 0), short2(BN, tgp_bm));
    }
  } else if (align_N || tgp_bn == BN) {
    gemm_loop_unaligned<false, true, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_slice(y, N, short2(0, 0), short2(BN, tgp_bm));
  } else {
    gemm_loop_unaligned<false, false, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_slice(y, N, short2(0, 0), short2(tgp_bn, tgp_bm));
  }
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_quantize(
    const device T* w [[buffer(0)]],
    device uint8_t* out [[buffer(1)]],
    device T* scales [[buffer(2)]],
    device T* biases [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  constexpr float eps = 1e-7;
  constexpr int simd_size = 32;
  constexpr float n_bins = (1 << bits) - 1;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int values_per_reduce = group_size / simd_size;
  constexpr int writes_per_reduce = pack_factor / values_per_reduce;
  constexpr int writes_per_pack =
      writes_per_reduce > 1 ? 1 : values_per_reduce / pack_factor;
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;

  static_assert(
      group_size % simd_size == 0,
      "Group size must be divisible by simd size.");

  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t in_index = offset * values_per_reduce;
  size_t out_index = power_of_2_bits
      ? offset * writes_per_pack
      : offset * bytes_per_pack / writes_per_reduce;

  float w_thread[values_per_reduce];
  float w_min = Limits<T>::max;
  float w_max = 0;

#pragma clang loop unroll(full)
  for (int i = 0; i < values_per_reduce; i++) {
    float val = w[in_index + i];
    w_thread[i] = val;
    w_min = min(w_min, val);
    w_max = max(w_max, val);
  }

  w_min = simd_min(w_min);
  w_max = simd_max(w_max);

  float scale = max((w_max - w_min) / n_bins, eps);
  bool side = abs(w_min) > abs(w_max);
  scale = side ? scale : -scale;
  float edge = side ? w_min : w_max;
  float q0 = round(edge / scale);
  bool at_zero = q0 == 0.0f;
  scale = at_zero ? scale : edge / q0;
  float bias = at_zero ? 0 : edge;

  // Write out the scales and biases
  size_t gindex = in_index / group_size;
  if (in_index % group_size == 0) {
    scales[gindex] = static_cast<T>(scale);
    biases[gindex] = static_cast<T>(bias);
  }

  using OutType = metal::conditional_t<bits == 5, uint64_t, uint32_t>;
  OutType output = 0;

#pragma clang loop unroll(full)
  for (int i = 0; i < values_per_reduce; i++) {
    uint8_t val = min(round((w_thread[i] - bias) / scale), n_bins);
    if (bits == 8) {
      output = val;
    } else {
      output |= val << (bits * (i % pack_factor));
    }

    if (pack_factor < values_per_reduce && i % pack_factor == pack_factor - 1) {
      out[out_index + i / pack_factor] = output;
      output = 0;
    } else {
#pragma clang loop unroll(full)
      for (int j = 1; j < writes_per_reduce; j++) {
        uint8_t sval = simd_shuffle_down(val, j);
        output |= static_cast<OutType>(sval)
            << (bits * (j * values_per_reduce + i));
      }
    }
  }
  if (bits == 3 || bits == 6) {
    if (in_index % pack_factor == 0 && out_index % bytes_per_pack == 0) {
      out[out_index] = output & 0xff;
      out[out_index + 1] = (output & 0xff00) >> 8;
      out[out_index + 2] = (output & 0xff0000) >> 16;
    }
  } else if (bits == 5) {
    if (in_index % pack_factor == 0 && out_index % bytes_per_pack == 0) {
      out[out_index] = output & 0xff;
      out[out_index + 1] = (output & 0xff00) >> 8;
      out[out_index + 2] = (output & 0xff0000) >> 16;
      out[out_index + 3] = (output & 0xff000000) >> 24;
      out[out_index + 4] = (output & 0xff00000000) >> 32;
    }
  } else {
    if (writes_per_reduce > 0 && out_index % writes_per_reduce == 0) {
      out[out_index / writes_per_reduce] = output;
    }
  }
}

template <typename T, const int group_size, const int bits>
[[kernel]] void affine_dequantize(
    const device uint8_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t oindex = offset * pack_factor;
  size_t gindex = oindex / group_size;
  T scale = scales[gindex];
  T bias = biases[gindex];

  out += oindex;

  if (bits == 3) {
    w += offset * bytes_per_pack;
    out[0] = (w[0] & 0x7) * scale + bias;
    out[1] = ((w[0] & 0x38) >> 3) * scale + bias;
    out[2] = (((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * scale + bias;
    out[3] = ((w[1] & 0xe) >> 1) * scale + bias;
    out[4] = ((w[1] & 0x70) >> 4) * scale + bias;
    out[5] = (((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * scale + bias;
    out[6] = ((w[2] & 0x1c) >> 2) * scale + bias;
    out[7] = ((w[2] & 0xe0) >> 5) * scale + bias;
  } else if (bits == 5) {
    w += offset * bytes_per_pack;
    out[0] = (w[0] & 0x1f) * scale + bias;
    out[1] = (((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * scale + bias;
    out[2] = ((w[1] & 0x7c) >> 2) * scale + bias;
    out[3] = (((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * scale + bias;
    out[4] = (((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * scale + bias;
    out[5] = ((w[3] & 0x3e) >> 1) * scale + bias;
    out[6] = (((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * scale + bias;
    out[7] = ((w[4] & 0xf8) >> 3) * scale + bias;
  } else if (bits == 6) {
    w += offset * bytes_per_pack;
    out[0] = (w[0] & 0x3f) * scale + bias;
    out[1] = (((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * scale + bias;
    out[2] = (((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * scale + bias;
    out[3] = ((w[2] >> 2) & 0x3f) * scale + bias;
  } else {
    uint val = w[offset];
#pragma clang loop unroll(full)
    for (int i = 0; i < pack_factor; i++) {
      uint8_t d;
      if (bits == 2) {
        d = (val >> (bits * i)) & 0x03;
      } else if (bits == 4) {
        d = (val >> (bits * i)) & 0x0f;
      } else if (bits == 8) {
        d = val;
      }
      out[i] = scale * d + bias;
    }
  }
}
