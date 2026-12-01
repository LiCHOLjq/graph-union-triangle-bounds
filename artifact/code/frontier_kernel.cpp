// Independent objective oracle: rebuild the simple union and count its triangles.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using Word = uint64_t;
using Edge = std::pair<int, int>;
using Clock = std::chrono::steady_clock;

struct Counter {
    int n, words;
    std::vector<Edge> a, b, pairs, edges;
    std::vector<Word> base, upper;
    std::vector<int> permutation;

    Counter(int n_, std::vector<Edge> a_, std::vector<Edge> b_, std::vector<Edge> pairs_)
        : n(n_), words((n + 63) / 64), a(std::move(a_)), b(std::move(b_)),
          pairs(std::move(pairs_)), base(n * words), upper(n * words), permutation(n) {
        for (auto [i, j] : a) base[i * words + j / 64] |= Word(1) << (j % 64);
        edges.reserve(a.size() + b.size());
    }

    int64_t operator()(Word state) {
        std::iota(permutation.begin(), permutation.end(), 0);
        for (size_t k = 0; k < pairs.size(); ++k) {
            if (state & (Word(1) << k)) {
                auto [i, j] = pairs[k];
                std::swap(permutation[i], permutation[j]);
            }
        }
        upper = base;
        edges = a;
        for (auto [u, v] : b) {
            int i = permutation[u], j = permutation[v];
            if (i > j) std::swap(i, j);
            Word mask = Word(1) << (j % 64);
            Word &slot = upper[i * words + j / 64];
            if (!(slot & mask)) {
                slot |= mask;
                edges.emplace_back(i, j);
            }
        }
        int64_t total = 0;
        for (auto [i, j] : edges) {
            for (int w = j / 64; w < words; ++w) {
                total += __builtin_popcountll(upper[i * words + w] & upper[j * words + w]);
            }
        }
        return total;
    }
};

struct Record {
    int64_t low = std::numeric_limits<int64_t>::max(), high = -1;
    Word low_state = 0, high_state = 0, calls = 0;
    void observe(Word state, int64_t value) {
        ++calls;
        if (value < low) { low = value; low_state = state; }
        if (value > high) { high = value; high_state = state; }
    }
    void print(Clock::time_point start) const {
        std::cout << low << ' ' << high << ' ' << low_state << ' ' << high_state << ' '
                  << calls << ' ' << std::chrono::duration<double>(Clock::now() - start).count()
                  << '\n';
    }
};

int main() {
    int n, na, nb, k, exact;
    Word seed;
    if (!(std::cin >> n >> na >> nb >> k >> exact >> seed) || k < 0 || k > 62) return 2;
    auto read_edges = [](int count) {
        std::vector<Edge> out(count);
        for (auto &edge : out) std::cin >> edge.first >> edge.second;
        return out;
    };
    auto a = read_edges(na), b = read_edges(nb), pairs = read_edges(k);
    Counter f(n, std::move(a), std::move(b), std::move(pairs));
    Word domain = Word(1) << k;
    std::mt19937_64 rng(seed);
    std::cout << std::setprecision(12);
    Record hill;
    std::unordered_map<Word, int64_t> cache;
    auto evaluate = [&](Word state) {
        auto it = cache.find(state);
        if (it != cache.end()) return it->second;
        auto value = f(state);
        hill.observe(state, value);
        cache.emplace(state, value);
        return value;
    };
    auto start = Clock::now();
    for (int goal : {-1, 1}) {
        for (int restart = 0; restart < 8; ++restart) {
            Word current = rng() % domain;
            while (true) {
                Word best = current;
                int64_t value = goal * evaluate(current);
                int tied = 0;
                for (int bit = 0; bit < k; ++bit) {
                    Word proposed = current ^ (Word(1) << bit);
                    int64_t candidate = goal * evaluate(proposed);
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
    hill.print(start);
    // Sparse partial Fisher-Yates. Each state is drawn at most once.
    std::mt19937_64 random_rng(seed ^ UINT64_C(0x9e3779b97f4a7c15));
    std::unordered_map<Word, Word> remap;
    Record uniform;
    start = Clock::now();
    for (Word i = 0; i < hill.calls; ++i) {
        Word j = std::uniform_int_distribution<Word>(i, domain - 1)(random_rng);
        auto at = [&](Word position) {
            auto it = remap.find(position);
            return it == remap.end() ? position : it->second;
        };
        Word state = at(j);
        remap[j] = at(i);
        uniform.observe(state, f(state));
    }
    uniform.print(start);
    if (exact) {
        Record full;
        start = Clock::now();
        for (Word state = 0; state < domain; ++state) full.observe(state, f(state));
        full.print(start);
    }
}
