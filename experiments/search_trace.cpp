// Trace the archived frontier search on an exact lookup table of all union counts.
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using Word = std::uint64_t;

struct Trace {
    int calls = 0, first_low = 0, first_high = 0;
    Word low_mask = 0, high_mask = 0;
    void observe(Word state, int value, int low, int high) {
        ++calls;
        if (!first_low && value == low) { first_low = calls; low_mask = state; }
        if (!first_high && value == high) { first_high = calls; high_mask = state; }
    }
};

int main() {
    int bits, seeds;
    while (std::cin >> bits >> seeds) {
        const Word domain = Word(1) << bits;
        std::vector<int> values(domain);
        for (int &v : values) std::cin >> v;
        auto range = std::minmax_element(values.begin(), values.end());
        int low = *range.first, high = *range.second;
        for (int run = 0; run < seeds; ++run) {
            Word seed;
            std::cin >> seed;
            std::mt19937_64 rng(seed);
            Trace hill, uniform;
            std::vector<bool> seen(domain);
            auto evaluate = [&](Word state) {
                if (!seen[state]) {
                    seen[state] = true;
                    hill.observe(state, values[state], low, high);
                }
                return values[state];
            };
            for (int goal : {-1, 1}) {
                for (int restart = 0; restart < 8; ++restart) {
                    Word current = rng() % domain;
                    while (true) {
                        Word best = current;
                        int value = goal * evaluate(current), tied = 0;
                        for (int bit = 0; bit < bits; ++bit) {
                            Word proposed = current ^ (Word(1) << bit);
                            int candidate = goal * evaluate(proposed);
                            if (candidate > value) {
                                best = proposed; value = candidate; tied = 1;
                            } else if (best != current && candidate == value &&
                                       std::uniform_int_distribution<int>(1, ++tied)(rng) == 1) {
                                best = proposed;
                            }
                        }
                        if (best == current) break;
                        current = best;
                    }
                }
            }
            std::mt19937_64 random_rng(seed ^ UINT64_C(0x9e3779b97f4a7c15));
            std::vector<Word> permutation(domain);
            std::iota(permutation.begin(), permutation.end(), Word(0));
            for (Word i = 0; i < Word(hill.calls); ++i) {
                Word j = std::uniform_int_distribution<Word>(i, domain - 1)(random_rng);
                const Word state = permutation[j];
                permutation[j] = permutation[i];
                uniform.observe(state, values[state], low, high);
            }
            std::cout << hill.calls << ' ' << hill.first_low << ' ' << hill.first_high
                      << ' ' << uniform.first_low << ' ' << uniform.first_high
                      << ' ' << hill.low_mask << ' ' << hill.high_mask << ' '
                      << uniform.low_mask << ' ' << uniform.high_mask << '\n';
        }
    }
}
