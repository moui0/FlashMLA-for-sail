#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH32RaggedSwaPrefillTraits : FusedH64ResidentHeadK128PrefillTraits {
    static constexpr bool kRuntimeTopKLength = true;
    static constexpr bool kSingleQuery = true;
    static constexpr bool kOneResidentHeadGroup = true;
    static constexpr bool kLimitSwaPanelB = false;
    static constexpr bool kInterleaveSwaPanels = false;
    static constexpr bool kBatchSwaQLoads = false;
    static constexpr size_t kSlotCacheOffset = 3 * kKVBankBytes + kHeadGroupBytes;
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
};

struct FusedH32ShortKvSwaPrefillTraits : FusedH32RaggedSwaPrefillTraits {
    static constexpr bool kLimitSwaPanelB = true;
};

struct FusedH32PackedSwaParams : FusedSmallPrefillParams<true> {
    static constexpr int h_q = 64;
    static constexpr int d_qk = 512;
    static constexpr int stride_q_s_q = h_q * d_qk;
    static constexpr int stride_q_h_q = d_qk;
    static constexpr int stride_kv_s_kv = d_qk;
    static constexpr int stride_indices_s_q = 128;
};

struct FusedH32PackedSwaPrefillTraits : FusedH32RaggedSwaPrefillTraits {
    using PrefillParams = FusedH32PackedSwaParams;
    static constexpr bool kInterleaveSwaPanels = true;
    static constexpr bool kBatchSwaQLoads = true;
    static constexpr bool kLimitSwaPanelB = true;
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_swa_h32(const Params& p) {
    // Small KV pools favor the compact P pack. The kernel still uses each
    // query's effective length, including when indices repeat.
    if (p.s_kv <= FusedH32RaggedSwaPrefillTraits::kBlockN) {
        launch_fused_h64_fixed_prefill<FusedH32ShortKvSwaPrefillTraits>(p, 2 * p.s_q);
    } else if (p.stride_q_s_q == FusedH32PackedSwaParams::stride_q_s_q
               && p.stride_kv_s_kv == FusedH32PackedSwaParams::stride_kv_s_kv
               && p.stride_indices_s_q == FusedH32PackedSwaParams::stride_indices_s_q) {
        launch_fused_h64_fixed_prefill<FusedH32PackedSwaPrefillTraits>(p, 2 * p.s_q);
    } else {
        launch_fused_h64_fixed_prefill<FusedH32RaggedSwaPrefillTraits>(p, 2 * p.s_q);
    }
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
