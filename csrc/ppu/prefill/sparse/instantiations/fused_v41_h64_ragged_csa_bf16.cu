#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH64LengthAwareCsaPrefillTraits : FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits {
    static constexpr bool kRuntimeTopKLength = true;
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_ragged_csa(const Params& p) {
    launch_fused_h64_fixed_prefill<FusedH64LengthAwareCsaPrefillTraits>(p, p.s_q);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
