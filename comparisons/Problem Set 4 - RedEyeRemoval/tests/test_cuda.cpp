#include "sort_backend.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void check(int status) { require(status == 0, "CUDA call failed"); }
#ifdef EYE_CUDA_BATCHED
struct Buffer {
    Word* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(Word))); }
    ~Buffer() { if (p) cudaFree(p); }
};
struct Scratch {
    eye_batch::Workspace work;
    ~Scratch() { eye_batch::release(work); }
};
void scan_case(int n, int frames) {
    std::cout << "SCAN n=" << n << " frames=" << frames << std::endl;
    const size_t size = size_t(n) * frames;
    const Word guard = 0xa55a5aa5u;
    std::vector<Word> input(size + 2, guard), expected(size), actual(size), totals(frames);
    for (int b = 0; b < frames; ++b) {
        Word sum = 0;
        for (int i = 0; i < n; ++i) {
            auto j = size_t(b) * n + i;
            Word bit = b % 3 == 0 ? 0u : b % 3 == 1 ? 1u : Word((i * 17 + 3) % 7 < 3);
            input[j + 1] = bit;
            expected[j] = sum;
            sum += bit;
        }
        totals[b] = sum;
    }
    Buffer device(size + 2);
    check(cudaMemcpy(device.p, input.data(), input.size() * sizeof(Word), cudaMemcpyHostToDevice));
    Scratch scratch;
    check(eye_batch::prepare(scratch.work, n, frames));
    check(eye_batch::scan(scratch.work, device.p + 1, 0, frames));
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(actual.data(), scratch.work.levels.front().prefix, size * sizeof(Word), cudaMemcpyDeviceToHost));
    require(actual == expected, "Exclusive scan mismatch");
    std::vector<Word> got_totals(frames), got_input(size + 2);
    check(cudaMemcpy(got_totals.data(), scratch.work.levels.back().totals, frames * sizeof(Word), cudaMemcpyDeviceToHost));
    require(got_totals == totals, "Image total mismatch");
    check(cudaMemcpy(got_input.data(), device.p, got_input.size() * sizeof(Word), cudaMemcpyDeviceToHost));
    require(got_input == input, "Input/guard corruption");
}
#endif
void lifecycle() {
    check(eye_end()); check(eye_end());
    Word keys[] = {3, 1, 1, 0xffffffffu, 0, 0x80000000u};
    Word positions[] = {7, 8, 9, 4, 5, 6};
    Word out_keys[6], out_positions[6];
    require(eye_step() != 0, "Step without begin accepted");
    require(eye_read(out_keys, out_positions) != 0, "Read without begin accepted");
    require(eye_begin(nullptr, positions, 3, 2) != 0, "Null input accepted");
    require(eye_begin(keys, positions, 0, 2) != 0, "Empty image accepted");
    require(eye_begin(keys, positions, 3, 0) != 0, "Empty batch accepted");
    require(eye_begin(keys, positions, 16000001, 1) != 0, "Oversized input accepted");
    for (int begin = 0; begin < 2; ++begin) {
        check(eye_begin(keys, positions, 3, 2)); // Re-begin must release old state.
        require(eye_live() > 0, "Missing workspace");
        require(eye_read(out_keys, out_positions) != 0, "Read before step accepted");
        for (int repeat = 0; repeat < 3; ++repeat) {
            check(eye_step()); check(eye_sync()); check(eye_read(out_keys, out_positions));
            require(std::vector<Word>(out_keys, out_keys + 6) == std::vector<Word>({1,1,3,0,0x80000000u,0xffffffffu}), "Known keys mismatch");
            require(std::vector<Word>(out_positions, out_positions + 6) == std::vector<Word>({8,9,7,5,6,4}), "Stability/payload mismatch");
        }
    }
    check(eye_end()); check(eye_end());
    require(eye_live() == 0, "Workspace leaked");
}
#ifdef EYE_CUDA_BATCHED
void large_sort() {
    // 2,048^2 + 1 forces three scan levels, including a partial parent block.
    const int n = 4194305;
    std::vector<Word> keys(n), positions(n), order(n), out_keys(n), out_positions(n);
    for (int i = 0; i < n; ++i) {
        keys[i] = i % 5 == 0 ? 0xffffffffu : Word(i) * 2654435761u;
        positions[i] = Word(i) * 2246822519u;
    }
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](Word a, Word b) { return keys[a] < keys[b]; });
    check(eye_begin(keys.data(), positions.data(), n, 1));
    check(eye_step()); check(eye_sync()); check(eye_read(out_keys.data(), out_positions.data()));
    for (int i = 0; i < n; ++i)
        require(out_keys[i] == keys[order[i]] && out_positions[i] == positions[order[i]], "Deep-recursion stable sort mismatch");
    check(eye_end());
    require(eye_live() == 0, "Large workspace leaked");
}
#endif
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("--scan|--grid|--lifecycle|--large");
        const std::string mode = argv[1];
        if (mode == "--lifecycle") lifecycle();
#ifdef EYE_CUDA_BATCHED
        else if (mode == "--scan") for (int n : {1,2047,2048,2049}) scan_case(n,3);
        else if (mode == "--grid") scan_case(1,65536);
        else if (mode == "--large") large_sort();
#endif
        else throw std::invalid_argument("Unknown mode");
        std::cout << "PASS: " << mode << '\n';
        return 0;
    } catch (const std::exception& error) {
        eye_end();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
