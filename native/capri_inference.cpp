// Build a shared library. The baseline works without AVX2.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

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

static float predict_tail(const float* const* weights, const float* const* biases,
                          float* const* scratch, const int32_t* widths, int layers, int avx2) {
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

    return predict_tail(weights, biases, scratch, widths, layers, avx2);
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

using Boards = std::array<uint64_t, 12>;

struct FeatureState {
    Boards pieces;
    int flags;
    int ep;
};

static FeatureState features(uint64_t pawns, uint64_t knights, uint64_t bishops,
                             uint64_t rooks, uint64_t queens, uint64_t kings,
                             uint64_t white, int flags, int ep) {
    Boards pieces = {pawns, knights, bishops, rooks, queens, kings,
                     pawns, knights, bishops, rooks, queens, kings};
    for (int i = 0; i < 6; ++i) {
        pieces[i] &= white;
        pieces[6 + i] &= ~white;
    }
    return {pieces, flags, ep};
}

template<bool Add>
static void accumulate_scalar(float* destination, const float* column, int width) {
    for (int i = 0; i < width; ++i) {
        if constexpr (Add) destination[i] += column[i];
        else destination[i] -= column[i];
    }
}

#ifdef CAPRI_AVX2
template<bool Add>
__attribute__((target("avx2")))
static void accumulate_avx2(float* destination, const float* column, int width) {
    int i = 0;
    for (; i + 8 <= width; i += 8) {
        const auto old = _mm256_loadu_ps(destination + i);
        const auto delta = _mm256_loadu_ps(column + i);
        _mm256_storeu_ps(destination + i, Add ? _mm256_add_ps(old, delta) : _mm256_sub_ps(old, delta));
    }
    accumulate_scalar<Add>(destination + i, column + i, width - i);
}
#endif

class Accumulator {
public:
    const float* columns;
    const int width;
    const bool avx2;
    size_t depth = 0;
    std::vector<float> values;
    std::vector<FeatureState> states;

    Accumulator(const float* weights, const float* bias, int size, bool simd, FeatureState state)
        : columns(weights), width(size), avx2(simd), values(16 * size), states(16) {
        std::copy_n(bias, width, values.data());
        apply(values.data(), FeatureState{{}, 0, 255}, state);
        states[0] = state;
    }

    void push(FeatureState state) {
        if (depth + 1 == states.size()) {
            values.resize(2 * states.size() * width);
            states.resize(2 * states.size());
        }
        float* previous = values.data() + depth * width;
        float* next = previous + width;
        std::copy_n(previous, width, next);
        apply(next, states[depth], state);
        states[++depth] = state;
    }

    float evaluate(const float* const* weights, const float* const* biases,
                   float* const* scratch, const int32_t* widths, int layers) const {
        const float* current = values.data() + depth * width;
        for (int i = 0; i < width; ++i) scratch[0][i] = current[i] < 0 ? 0 : current[i];
        return predict_tail(weights, biases, scratch, widths, layers, avx2);
    }

private:
    template<bool Add>
    void feature(float* destination, int index) const {
        const float* column = columns + static_cast<size_t>(index) * width;
#ifdef CAPRI_AVX2
        if (avx2) {
            accumulate_avx2<Add>(destination, column, width);
            return;
        }
#endif
        accumulate_scalar<Add>(destination, column, width);
    }

    template<bool Add>
    void plane(float* destination, uint64_t bits, int offset) const {
        while (bits) {
            feature<Add>(destination, offset + __builtin_ctzll(bits));
            bits &= bits - 1;
        }
    }

    void apply(float* destination, const FeatureState& before, const FeatureState& after) const {
        for (int i = 0; i < 12; ++i) {
            plane<false>(destination, before.pieces[i] & ~after.pieces[i], 64 * i);
            plane<true>(destination, after.pieces[i] & ~before.pieces[i], 64 * i);
        }
        plane<false>(destination, before.flags & ~after.flags, 768);
        plane<true>(destination, after.flags & ~before.flags, 768);
        if (before.ep != after.ep) {
            if (before.ep < 64) feature<false>(destination, 773 + (before.ep & 7));
            if (after.ep < 64) feature<true>(destination, 773 + (after.ep & 7));
        }
    }
};

extern "C" Accumulator* capri_acc_new(
    const float* columns, const float* bias, int width, int avx2,
    uint64_t p, uint64_t n, uint64_t b, uint64_t r, uint64_t q, uint64_t k,
    uint64_t white, int flags, int ep
) {
    try {
        return new Accumulator(columns, bias, width, avx2, features(p, n, b, r, q, k, white, flags, ep));
    } catch (...) {
        return nullptr;
    }
}

extern "C" int capri_acc_push(Accumulator* acc, uint64_t p, uint64_t n, uint64_t b,
                              uint64_t r, uint64_t q, uint64_t k, uint64_t white, int flags, int ep) {
    try {
        acc->push(features(p, n, b, r, q, k, white, flags, ep));
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" void capri_acc_pop(Accumulator* acc) {
    if (acc->depth) --acc->depth;
}

extern "C" float capri_acc_evaluate(Accumulator* acc, const float* const* weights,
                                    const float* const* biases, float* const* scratch,
                                    const int32_t* widths, int layers) {
    return acc->evaluate(weights, biases, scratch, widths, layers);
}

extern "C" void capri_acc_free(Accumulator* acc) {
    delete acc;
}
