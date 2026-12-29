#pragma once

// Host-fallback auditor and MUSA architecture capability traits.
//
// Every remaining cpu_fallback::Kernel call in the backend routes through
// ``audited_host_fallback`` so:
//   1. Counting mode (tp_musa_set_host_fallback_counting) records per-op counts
//      alongside TensorPlay's core cpu_fallback counter.
//   2. Strict mode (TP_MUSA_FORBID_HOST_FALLBACK=1 or
//      tp_musa_set_forbid_host_fallback(1)) fails fast with the offending op
//      name instead of silently stalling the GPU with a CPU round-trip.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>

#include "CpuFallback.h"
#include "Exception.h"

namespace tensorplay {
namespace musa {

// Runtime architecture capability summary for a MUSA device.
// Distinguishes MTT S4000 (mp_22, warpSize=128) from MTT S5000 / PH1 (mp_31/mp_32,
// warpSize=32, TME, SQMMA, native FP8).
struct ArchCaps {
    int64_t arch_code = 22;   // e.g. 22 (mp_22), 31 (mp_31), 32 (mp_32)
    int64_t warp_size = 128;  // 128 on mp_22, 32 on mp_31+
    bool has_bf16 = true;     // mp_22+
    bool has_tf32 = true;     // mp_22+
    bool has_fp8 = false;     // mp_31+
    bool has_tme = false;     // mp_31+
    bool has_sqmma = false;   // mp_31+
    bool has_vmm = false;     // probed from driver
};

namespace detail {

struct FallbackAuditState {
    std::atomic<bool> counting{false};
    std::atomic<bool> forbid{false};
    std::mutex mutex;
    std::map<std::string, int64_t> op_counts;
    int64_t total = 0;

    FallbackAuditState() {
        const char* env = std::getenv("TP_MUSA_FORBID_HOST_FALLBACK");
        if (env != nullptr && (env[0] == '1' || env[0] == 't' || env[0] == 'T')) {
            forbid.store(true, std::memory_order_relaxed);
        }
    }
};

inline FallbackAuditState& fallback_audit_state() {
    static auto* state = new FallbackAuditState();
    return *state;
}

inline std::string escape_json_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

} // namespace detail

inline void set_host_fallback_counting(bool enabled) {
    detail::fallback_audit_state().counting.store(enabled, std::memory_order_relaxed);
    cpu_fallback::set_host_call_counting(enabled);
}

inline bool host_fallback_counting() noexcept {
    return detail::fallback_audit_state().counting.load(std::memory_order_relaxed);
}

inline void set_forbid_host_fallback(bool forbid) noexcept {
    detail::fallback_audit_state().forbid.store(forbid, std::memory_order_relaxed);
}

inline bool forbid_host_fallback() noexcept {
    return detail::fallback_audit_state().forbid.load(std::memory_order_relaxed);
}

inline void reset_host_fallback_count() {
    auto& st = detail::fallback_audit_state();
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        st.op_counts.clear();
        st.total = 0;
    }
    cpu_fallback::reset_host_call_counts();
}

inline void record_host_fallback(const char* op_name) {
    auto& st = detail::fallback_audit_state();
    if (st.forbid.load(std::memory_order_relaxed)) {
        TP_CHECK(false, "MUSA host fallback is forbidden (TP_MUSA_FORBID_HOST_FALLBACK=1); "
                        "op fell back to CPU: ",
                 op_name);
    }
    if (st.counting.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lock(st.mutex);
        st.op_counts[op_name]++;
        st.total++;
    }
}

inline int64_t host_fallback_count() {
    auto& st = detail::fallback_audit_state();
    int64_t musa_total = 0;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        musa_total = st.total;
    }
    // Also account for any global cpu_fallback registrations invoked directly.
    int64_t core_total = 0;
    for (const auto& kv : cpu_fallback::host_call_counts()) {
        core_total += kv.second;
    }
    return core_total > musa_total ? core_total : musa_total;
}

inline std::string host_fallback_report_json() {
    std::map<std::string, int64_t> merged;
    {
        auto& st = detail::fallback_audit_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        merged = st.op_counts;
    }
    for (const auto& kv : cpu_fallback::host_call_counts()) {
        auto it = merged.find(kv.first);
        if (it == merged.end() || kv.second > it->second) {
            merged[kv.first] = kv.second;
        }
    }
    int64_t total = 0;
    for (const auto& kv : merged) total += kv.second;

    std::ostringstream os;
    os << "{\"total\":" << total << ",\"ops\":{";
    bool first = true;
    for (const auto& kv : merged) {
        if (!first) os << ',';
        first = false;
        os << '"' << detail::escape_json_str(kv.first) << "\":" << kv.second;
    }
    os << "}}";
    return os.str();
}

template <cpu_fallback::OpName Name, typename Sig, typename... Args>
decltype(auto) audited_host_fallback(Args&&... args) {
    record_host_fallback(Name.value);
    return cpu_fallback::Kernel<Name, Sig>::call(std::forward<Args>(args)...);
}

} // namespace musa
} // namespace tensorplay
