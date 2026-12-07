#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH64ShortResidentRaggedSwaPrefillTraits : FusedH64ResidentHeadK128PrefillTraits {
    static constexpr bool kRuntimeTopKLength = true;
    static constexpr bool kFixedSwaBanks = true;
    static constexpr bool kTrimSwaTail = true;
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_short_resident_swa(const Params& p) {
    using T = FusedH64ShortResidentRaggedSwaPrefillTraits;
    launch_fused_h64_fixed_prefill<T>(p, T::kPersistentCtas);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
