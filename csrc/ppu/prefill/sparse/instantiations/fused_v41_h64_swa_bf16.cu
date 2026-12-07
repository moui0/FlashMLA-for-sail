#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH16RaggedSwaPrefillTraits : FusedH32N64SplitDNarrowFixedKPrefillTraits<128> {
    static constexpr bool kSeparateQkPv = false;
    static constexpr bool kSplitPvHeads = true;
    static constexpr bool kGuardedPv = true;
    static constexpr bool kRuntimeTopKLength = true;
};

struct FusedH64ResidentRaggedSwaPrefillTraits : FusedH64ResidentHeadK128PrefillTraits {
    static constexpr bool kRuntimeTopKLength = true;
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_ragged_swa(const Params& p) {
    if (p.s_q <= 9)
        launch_fused_h64_fixed_prefill<FusedH16RaggedSwaPrefillTraits>(p, 4 * p.s_q);
    else
        launch_fused_h64_fixed_prefill<FusedH64ResidentRaggedSwaPrefillTraits>(
            p, FusedH64ResidentRaggedSwaPrefillTraits::kPersistentCtas);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
