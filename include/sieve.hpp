#ifndef RATPOINTS_GPU_SIEVE_HPP
#define RATPOINTS_GPU_SIEVE_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "search_types.hpp"

namespace ratpoints_gpu {

struct SieveMetrics {
    float basis_ms = 0.0f;
    float sieve_ms = 0.0f;
    unsigned long long word_count = 0;
    long double initial_mask_bytes = 0.0L;
};

struct SieveResult {
    unsigned long long survivor_count = 0;
    SieveMetrics metrics;
};

struct CandidateBatch {
    std::vector<long long> numerators;
    std::vector<int> denominators;

    std::size_t size() const { return numerators.size(); }
};

using CandidateBatchCallback =
    std::function<void(const CandidateBatch &)>;

// One polynomial and numerator bound; storage is bounded by the largest batch,
// not by the full search range. Calls on an instance are sequential.
class PreparedSieve {
public:
    PreparedSieve(const Coefficients &coefficients, long long numerator_bound,
                  int batch_capacity);
    ~PreparedSieve();
    SieveResult run(DenominatorRange denominators, const CandidateBatchCallback &callback);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The callback consumes each downloaded batch synchronously before GPU work
// resumes, keeping modular-candidate storage bounded.
SieveResult run_modular_sieve(const Coefficients &coefficients,
                               long long numerator_bound,
                               DenominatorRange denominators,
                               const CandidateBatchCallback &callback);

}  // namespace ratpoints_gpu

#endif
