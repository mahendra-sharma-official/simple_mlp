#pragma once
#include <cstdint>
#include <chrono>


class FRand
{
public:
    FRand(uint64_t seed = static_cast<uint32_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()))
        : state(seed), inc(0xDA3E39CB94B95BDBULL) {
    }

    // Returns a double in [l, h)
    double get_double(double l = 0.0, double h = 1.0)
    {
        uint32_t r = pcg32();
        double normalized = double(r) / double(0xFFFFFFFF); // [0,1)
        return l + normalized * (h - l);
    }

private:
    uint64_t state;
    uint64_t inc;

    // PCG32 core
    uint32_t pcg32()
    {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + (inc | 1);
        uint32_t xorshifted = uint32_t(((oldstate >> 18) ^ oldstate) >> 27);
        uint32_t rot = oldstate >> 59;
        return (xorshifted >> rot) | (xorshifted << ((-int32_t(rot)) & 31));
    }
};
