#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <gmpxx.h>

#include "sieve.hpp"
#include "../src/sieve_plan.hpp"

namespace {

constexpr long long kBound = 5000;
constexpr int kLastDenominator = 2;
bool is_prime(int value) {
    for (int divisor = 2; divisor * divisor <= value; ++divisor) {
        if (value % divisor == 0) {
            return false;
        }
    }
    return value >= 2;
}

std::vector<int> candidate_primes() {
    std::vector<int> primes;
    for (int value = 2; value < 512; ++value) {
        if (is_prime(value)) {
            primes.push_back(value);
        }
    }
    return {primes.end() - ratpoints_gpu::sieve_detail::kCandidatePrimeCount, primes.end()};
}

mpz_class product_of(const std::vector<int> &primes) {
    mpz_class product = 1;
    for (int p : primes) product *= p;
    return product;
}

// Only the first spare prime can reject a candidate for f(x) = 1 + M*x.
// It must be used when the largest prime divides b, but not for b = 1.
void check_prime_substitution(const std::vector<int> &primes, const mpz_class &product) {
    int p = primes[primes.size() - ratpoints_gpu::sieve_detail::kPrimeCount - 1];
    mpz_class m = product / p;
    int residue = mpz_fdiv_ui(m.get_mpz_t(), p);
    std::vector<bool> squares(p);
    for (int x = 0; x < p; ++x) squares[x*x % p] = true;
    constexpr int bound = 512;
    for (int b : {1, primes.back()}) {
        std::vector<int> counts(2*bound + 1);
        ratpoints_gpu::run_modular_sieve({"1", m.get_str()}, bound, {b,b},
            [&](const ratpoints_gpu::CandidateBatch &batch) {
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (batch.denominators[i] != b) throw std::runtime_error("wrong denominator");
                    ++counts.at(static_cast<size_t>(bound + batch.numerators[i]));
                }
            });
        for (int a = -bound; a <= bound; ++a) {
            int value = ((b*b + b*residue*a) % p + p) % p;
            if (counts[a + bound] != (b == 1 || squares[value])) {
                throw std::runtime_error("incorrect denominator prime substitution");
            }
        }
    }
}

size_t candidate_index(long long numerator, int denominator) {
    size_t row = static_cast<size_t>(denominator - 1);
    size_t column = static_cast<size_t>(numerator + kBound);
    return row * static_cast<size_t>(2 * kBound + 1) + column;
}

}  // namespace

int main() {
    const size_t expected_count = static_cast<size_t>(kLastDenominator)
        * static_cast<size_t>(2 * kBound + 1);
    std::vector<bool> seen(expected_count, false);
    size_t callback_count = 0;

    const auto primes = candidate_primes();
    const auto product = product_of(primes);
    check_prime_substitution(primes, product);
    ratpoints_gpu::PreparedSieve sieve({"1", product.get_str()}, kBound, kLastDenominator);
    ratpoints_gpu::SieveResult result = sieve.run({1, kLastDenominator},
        [&](const ratpoints_gpu::CandidateBatch &batch) {
            if (batch.denominators.size() != batch.size()) {
                throw std::runtime_error("invalid candidate batch size");
            }
            callback_count += batch.size();
            for (size_t i = 0; i < batch.size(); ++i) {
                long long numerator = batch.numerators[i];
                int denominator = batch.denominators[i];
                if (numerator < -kBound || numerator > kBound
                    || denominator < 1
                    || denominator > kLastDenominator) {
                    throw std::runtime_error("candidate outside search box");
                }
                size_t index = candidate_index(numerator, denominator);
                if (seen[index]) {
                    throw std::runtime_error("duplicate modular candidate");
                }
                seen[index] = true;
            }
        });

    if (result.survivor_count != expected_count
        || callback_count != expected_count
        || !std::all_of(seen.begin(), seen.end(), [](bool value) {
               return value;
           })) {
        throw std::runtime_error("incomplete modular candidate stream");
    }

    // A smaller, non-contiguous batch must not inherit the previous batch's
    // denominator origin, streaming cursors or output counters.
    std::vector<int> counts(2 * kBound + 1);
    auto next = sieve.run({7, 7}, [&](const ratpoints_gpu::CandidateBatch &batch) {
        for (size_t i = 0; i < batch.size(); ++i) {
            if (batch.denominators[i] != 7) throw std::runtime_error("stale denominator");
            ++counts.at(static_cast<size_t>(kBound + batch.numerators[i]));
        }
    });
    if (next.metrics.basis_ms != 0 || next.survivor_count != counts.size()
        || !std::all_of(counts.begin(), counts.end(), [](int n) { return n == 1; })) {
        throw std::runtime_error("incorrect reused sieve batch");
    }
}
