#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH64GuardedK1024PrefillTraits : FusedH64ResidentHeadK1024PrefillTraits {
    static constexpr bool kGuardedPv = true;
    static constexpr bool kStageRawSlots = true;
    static constexpr bool kSingleQuery = true;
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k1024_resident(const Params& p) {
    launch_fused_h64_fixed_prefill<FusedH64GuardedK1024PrefillTraits>(p, p.s_q);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
