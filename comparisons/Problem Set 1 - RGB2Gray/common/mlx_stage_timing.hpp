#pragma once
#include "mlx_profile_nvtx.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <numeric>
#include <ostream>
#include <vector>

// Host wall-clock diagnostic. Every stage completes before the next one starts.
// These extra synchronization boundaries change scheduling versus host scope.
template <class Prepare, class Compute, class Readback, class Cleanup, class Sync>
std::array<double, 4> measureMlxStages(Prepare prepare, Compute compute,
                                       Readback readback, Cleanup cleanup, Sync sync)
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    {
        MlxProfileRange range("mlx.input_prepare");
        prepare();
        sync();
    }
    const auto prepared = Clock::now();
    {
        MlxProfileRange range("mlx.compute");
        compute();
        sync();
    }
    const auto computed = Clock::now();
    {
        MlxProfileRange range("mlx.readback");
        readback();
        sync();
    }
    const auto read = Clock::now();
    {
        MlxProfileRange range("mlx.cleanup");
        cleanup();
        sync();
    }
    const auto end = Clock::now();
    return {{std::chrono::duration<double, std::milli>(prepared - start).count(),
             std::chrono::duration<double, std::milli>(computed - prepared).count(),
             std::chrono::duration<double, std::milli>(read - computed).count(),
             std::chrono::duration<double, std::milli>(end - read).count()}};
}

inline double mlxStageTotal(const std::array<double, 4> &sample)
{
    return std::accumulate(sample.begin(), sample.end(), 0.0);
}

inline void writeMlxStageJson(std::ostream &out, const std::vector<std::array<double, 4>> &samples)
{
    const char *names[] = {"input_prepare", "compute", "readback", "cleanup"};
    out << ",\"timing_kind\":\"synchronized_stage_diagnostic\",\"stage_median_ms\":{";
    for (size_t stage = 0; stage < 4; ++stage)
    {
        std::vector<double> ordered;
        for (const auto &sample : samples)
            ordered.push_back(sample[stage]);
        std::sort(ordered.begin(), ordered.end());
        const double median = (ordered[(ordered.size() - 1) / 2] + ordered[ordered.size() / 2]) / 2;
        if (stage)
            out << ',';
        out << '"' << names[stage] << "\":" << median;
    }
    out << "},\"stage_samples_ms\":{";
    for (size_t stage = 0; stage < 4; ++stage)
    {
        if (stage)
            out << ',';
        out << '"' << names[stage] << "\":[";
        for (size_t i = 0; i < samples.size(); ++i)
        {
            if (i)
                out << ',';
            out << samples[i][stage];
        }
        out << ']';
    }
    out << '}';
}
