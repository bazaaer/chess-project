// Build a shared library. The baseline works without AVX2.
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CAPRI_AVX2 1
#endif

static float scalar_dot(const float* a, const float* b, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

#ifdef CAPRI_AVX2
__attribute__((target("avx2")))
static float avx2_dot(const float* a, const float* b, int n) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    float partial[8];
    _mm256_storeu_ps(partial, sum);
    float result = 0;
    for (float value : partial) result += value;
    return result + scalar_dot(a + i, b + i, n - i);
}
#endif

extern "C" int capri_has_avx2() {
#ifdef CAPRI_AVX2
    return __builtin_cpu_supports("avx2") != 0;
#else
    return 0;
#endif
}

extern "C" float capri_predict(
    const float* columns, const int32_t* active, int count,
    const float* const* weights, const float* const* biases,
    float* const* scratch, const int32_t* widths, int layers, int avx2
) {
    const int first = widths[1];
    float* acc = scratch[0];
    for (int i = 0; i < first; ++i) acc[i] = biases[0][i];
    for (int k = 0; k < count; ++k) {
        const float* row = columns + active[k] * first;
        for (int i = 0; i < first; ++i) acc[i] += row[i];
    }
    for (int i = 0; i < first; ++i)
        if (acc[i] < 0) acc[i] = 0;

    auto dot = scalar_dot;
#ifdef CAPRI_AVX2
    if (avx2) dot = avx2_dot;
#endif
    for (int layer = 1; layer < layers; ++layer) {
        int inputs = widths[layer];
        int outputs = widths[layer + 1];
        for (int i = 0; i < outputs; ++i) {
            float value = dot(weights[layer] + i * inputs, scratch[layer - 1], inputs)
                          + biases[layer][i];
            scratch[layer][i] = layer + 1 < layers && value < 0 ? 0 : value;
        }
    }
    return scratch[layers - 1][0];
}

extern "C" float capri_predict_bitboards(
    uint64_t pawns, uint64_t knights, uint64_t bishops, uint64_t rooks,
    uint64_t queens, uint64_t kings, uint64_t white, int flags, int ep,
    const float* columns, const float* const* weights, const float* const* biases,
    float* const* scratch, const int32_t* widths, int layers, int avx2
) {
    const uint64_t masks[] = {pawns, knights, bishops, rooks, queens, kings};
    int32_t active[70];
    int count = 0;
    for (int color = 0; color < 2; ++color) {
        const uint64_t occupied = color == 0 ? white : ~white;
        for (int piece = 0; piece < 6; ++piece) {
            uint64_t bits = masks[piece] & occupied;
            const int offset = (color * 6 + piece) * 64;
            while (bits) {
                active[count++] = offset + __builtin_ctzll(bits);
                bits &= bits - 1;
            }
        }
    }
    for (int bit = 0; bit < 5; ++bit)
        if (flags & (1 << bit)) active[count++] = 768 + bit;
    if (ep < 64) active[count++] = 773 + (ep & 7);
    return capri_predict(columns, active, count, weights, biases, scratch, widths, layers, avx2);
}
