#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k128(const Params& p) {
    using T = FusedH64ResidentHeadK128PrefillTraits;
    launch_fused_h64_fixed_prefill<T>(p, T::kPersistentCtas);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
