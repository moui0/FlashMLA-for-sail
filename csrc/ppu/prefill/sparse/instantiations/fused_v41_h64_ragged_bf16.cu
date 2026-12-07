#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH64RaggedSwaPrefillTraits : FusedH64ResidentHeadK128PrefillTraits {
    static constexpr bool kRuntimeTopKLength = true;
    static constexpr bool kSingleQuery = true;
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_ragged(const Params& p) {
    launch_fused_h64_fixed_prefill<FusedH64RaggedSwaPrefillTraits>(p, p.s_q);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
