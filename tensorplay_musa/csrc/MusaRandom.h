#pragma once

#include <cstdint>
#include <utility>

namespace tensorplay {
namespace musa {

// Advance the per-device Philox4x32-10 RNG by ``increment`` 128-bit counter
// steps and return the (seed, offset) pair for the caller's launch.
std::pair<uint64_t, uint64_t> philox_engine_inputs(int index, uint64_t increment);

void manual_seed(int index, uint64_t seed);
void manual_seed_all(uint64_t seed);
uint64_t initial_seed(int index);
void get_rng_state(int index, uint64_t* seed_out, uint64_t* offset_out);
void set_rng_state(int index, uint64_t seed, uint64_t offset);

} // namespace musa
} // namespace tensorplay
