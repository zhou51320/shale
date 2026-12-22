// Host-only dispatch policy for the opt-in GDN prefill adapter.
#pragma once
#include <climits>
#include <cstdint>
namespace strata::kernels {
enum class GdnMmaPath { unavailable, whole_head, slice32_one_block, slice32_two_blocks };
// Match the inspected upstream schedule: GA10x, Ada, Blackwell and DGX Spark. Turing (sm_75) is admitted here so the
// FP16 m16n8k8 arm can run; its runtime availability is additionally gated on STRATA_GDN_MMA_TURING=1 (see
// gdn_mma.cu), which keeps the default sm_75 prefill on the stock recurrence.
constexpr bool gdn_mma_arch(int major, int minor) {
#if defined(STRATA_EXPERIMENTAL_SM60)
    // The Volta (sm_70) m8n8k4 arm of the adapter, this experimental build only; the ready-made
    // engine keeps exactly the upstream dispatch.
    if (major == 7 && minor == 0) return true;
#endif
    if (major == 7 && minor == 5) return true;
    return (major == 8 && (minor == 6 || minor == 9)) || (major == 12 && (minor == 0 || minor == 1));
}
// SHALE_V08_TP2_PHASE2A
constexpr bool gdn_mma_shape(int dim, int heads, int key_heads, int rows, bool snapshots) {
    return dim == 128 && (key_heads == 16 || key_heads == 8) && (heads % key_heads == 0) &&
           (heads == 16 || heads == 32 || heads == 48 || heads == 64) &&
           rows >= 64 && rows <= INT_MAX / heads && !snapshots;
}
constexpr GdnMmaPath gdn_mma_schedule(int multiprocessors, int heads) {
    if (multiprocessors <= 0 || heads <= 0) return GdnMmaPath::unavailable;
    if (int64_t(heads) * 2 > multiprocessors) return GdnMmaPath::whole_head;
    return int64_t(heads) * 4 <= multiprocessors ? GdnMmaPath::slice32_one_block : GdnMmaPath::slice32_two_blocks;
}
} // namespace strata::kernels
