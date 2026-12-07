// Select the shared device body for this launch template. Other prefill
// translation units compile it directly as their kernel entry.
#define FLASHMLA_SPLIT_HEAD_WI_DEVICE_BODY
#include "prefill/sparse/fused_v41_prefill_small.cuh"
#undef FLASHMLA_SPLIT_HEAD_WI_DEVICE_BODY

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
namespace {

bool has_h32n64_aligned_inputs(const Params& p) {
    const auto addresses = reinterpret_cast<uintptr_t>(p.q)
        | reinterpret_cast<uintptr_t>(p.indices)
        | reinterpret_cast<uintptr_t>(p.cos_sin_cache);
    return (addresses & 15) == 0 && p.stride_q_s_q % 8 == 0 && p.stride_indices_s_q % 4 == 0;
}

bool has_h32n64_narrow_kv_offsets(const Params& p) {
    const int64_t last_offset = (int64_t(p.s_kv) - 1) * p.stride_kv_s_kv;
    return last_offset > std::numeric_limits<int32_t>::min()
        && last_offset <= std::numeric_limits<int32_t>::max();
}

bool has_h64_prefill_u32_kv_byte_offsets(const Params& p) {
    constexpr int64_t max_offset = std::numeric_limits<int32_t>::max();
    constexpr int64_t last_column = 511;
    return p.s_kv > 0 && p.stride_kv_s_kv >= 512 && p.stride_kv_s_kv <= max_offset
        && (int64_t(p.s_kv) - 1) * p.stride_kv_s_kv <= max_offset - last_column;
}

bool has_h32n64_supported_softmax_scale(const Params& p) {
    // The split-D softmax scales masked scores set to negative infinity.
    return p.sm_scale_log2 >= std::numeric_limits<float>::min()
        && p.sm_scale_log2 <= std::numeric_limits<float>::max();
}

bool has_h64_resident_head_prefill_inputs(const Params& p) {
    constexpr int max_stride = std::numeric_limits<int>::max();
    return p.arch == 89 && p.d_qk == 512 && p.h_q == 64
        && !p.enable_q_norm && p.per_token_scale && p.output_format == OutputFormat::FP8
        && has_h32n64_supported_softmax_scale(p)
        && p.s_kv > 0
        && has_h32n64_aligned_inputs(p) && (reinterpret_cast<uintptr_t>(p.kv) & 15) == 0
        && p.stride_q_s_q >= 64 * 512 && p.stride_q_s_q <= max_stride
        && p.stride_kv_s_kv >= 512 && p.stride_kv_s_kv <= max_stride && p.stride_kv_s_kv % 8 == 0
        && p.stride_indices_s_q >= p.topk && p.stride_indices_s_q <= max_stride
        && has_h32n64_narrow_kv_offsets(p);
}

bool use_h32n64_splitd_prefill(const Params& p) {
    // On the 39-SM M890P2, the split-head wave count and HS64's
    // persistent-launch threshold determine where Split-P wins for each TopK.
    int small_q_limit, persistent_q_limit;
    switch (p.topk) {
        case 512: small_q_limit = 19; persistent_q_limit = 58; break;
        case 640: small_q_limit = 19; persistent_q_limit = 56; break;
        case 1024: small_q_limit = 19; persistent_q_limit = 46; break;
        default: return false;
    }
    const bool supported_rows = (p.s_q > 0 && p.s_q <= small_q_limit)
        || (p.s_q >= 40 && p.s_q <= persistent_q_limit);
    constexpr int max_stride = std::numeric_limits<int>::max();
    const bool supported = p.arch == 89 && p.d_qk == 512 && p.h_q == 64
        && supported_rows && p.s_kv > 0
        && !p.enable_q_norm && p.per_token_scale && p.output_format == OutputFormat::FP8
        && has_h32n64_supported_softmax_scale(p)
        && p.topk_length == nullptr && (reinterpret_cast<uintptr_t>(p.kv) & 15) == 0
        && p.stride_kv_s_kv % 8 == 0 && p.stride_q_s_q <= max_stride
        && p.stride_kv_s_kv <= max_stride && p.stride_indices_s_q <= max_stride;
    if (!supported) return false;
    // Keep the wide-offset split-D fallback for K640/Q8.
    if (p.topk == 640 && p.s_q == 8) return true;
    return has_h32n64_narrow_kv_offsets(p) &&
        (has_h32n64_aligned_inputs(p) || (p.topk == 640 && p.s_q <= 19));
}

template<int TopK>
struct FusedH16SplitHeadWiTraits : std::conditional_t<TopK == 640,
    FusedH32N64SplitDNarrowOffsetPrefillTraits, FusedH32N64SplitDNarrowFixedKPrefillTraits<TopK>> {
    static constexpr bool kSeparateQkPv = false;
    static constexpr bool kSplitPvHeads = true;
    static constexpr bool kGuardedPv = true;
    static constexpr bool kRuntimeTopKLength = TopK == 128;
};

struct FusedH32PackedSwaParams : FusedSmallPrefillParams<true> {
    static constexpr int h_q = 64;
    static constexpr int d_qk = 512;
    static constexpr int stride_q_s_q = h_q * d_qk;
    static constexpr int stride_q_h_q = d_qk;
    static constexpr int stride_kv_s_kv = d_qk;
    static constexpr int stride_indices_s_q = 128;
};

template<bool CompactB, bool Packed>
struct FusedH32SplitHeadWiTraits : FusedH64ResidentHeadK128PrefillTraits {
    using PrefillParams = std::conditional_t<Packed, FusedH32PackedSwaParams, FusedSmallPrefillParams<true>>;
    static constexpr bool kRuntimeTopKLength = true;
    static constexpr bool kSingleQuery = true;
    static constexpr bool kOneResidentHeadGroup = true;
    static constexpr bool kLimitSwaPanelB = CompactB;
    static constexpr bool kInterleaveSwaPanels = Packed;
    static constexpr bool kBatchSwaQLoads = Packed;
    static constexpr size_t kSlotCacheOffset = 3 * kKVBankBytes + kHeadGroupBytes;
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
};

template<bool SingleQuery, bool FixedBanks = false, bool TrimTail = false>
struct FusedH64RaggedSwaWiTraits : FusedH64ResidentHeadK128PrefillTraits {
    static constexpr bool kRuntimeTopKLength = true;
    static constexpr bool kSingleQuery = SingleQuery;
    static constexpr bool kFixedSwaBanks = FixedBanks;
    static constexpr bool kTrimSwaTail = TrimTail;
};

template<typename Base, bool SingleQuery, bool StageRawSlots = false, bool LengthAware = false>
struct FusedH64GuardedWiTraits : Base {
    static constexpr bool kGuardedPv = true;
    static constexpr bool kSingleQuery = SingleQuery;
    static constexpr bool kStageRawSlots = StageRawSlots;
    static constexpr bool kRuntimeTopKLength = LengthAware;
};

using K640Wi = FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits;
using K1024Wi = FusedH64GuardedWiTraits<FusedH64ResidentHeadK1024PrefillTraits, true, true>;
using CsaWi = FusedH64GuardedWiTraits<K640Wi, true, false, true>;
using K640PersistentWi = FusedH64GuardedWiTraits<K640Wi, false>;
using K640StagedWi = FusedH64GuardedWiTraits<K640Wi, false, true>;

// Compile the head layout, KV pipeline and launch bounds together. The public
// dispatch selects an instantiation without changing the shared attention body.
template<typename T>
__global__ void __launch_bounds__(flash::SparsePrefillLaunchShape<T>::kThreads, 1, 1)
fused_h64_prefill_split_head_wi_kernel(__grid_constant__ const typename T::PrefillParams params) {
    extern __shared__ char smem[];
    flash::flash_sparse_prefill_fwd<T, true, false, true, false>(params, smem);
}

template<typename T>
bool launch_fused_h64_prefill_split_head_wi(const Params& p, int grid_q) {
    static_assert(T::kPerTokenScale && T::kSplitQD && T::kBlockM == 32);
    constexpr size_t bytes = T::kSmallSmemBytes;
    constexpr int threads = flash::SparsePrefillLaunchShape<T>::kThreads;
    auto kernel = &fused_h64_prefill_split_head_wi_kernel<T>;
    static std::mutex attr_mutex;
    static std::set<int> configured_devices;
    const int device = get_current_device();
    {
        std::lock_guard<std::mutex> lock(attr_mutex);
        if (configured_devices.find(device) == configured_devices.end()) {
            C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
            configured_devices.insert(device);
        }
    }
    const auto params = make_small_prefill_params<true>(
        p, 512, T::kRuntimeTopKLength ? p.topk_length : nullptr);
    kernel<<<grid_q, threads, bytes, p.stream>>>(typename T::PrefillParams{params});
    CHECK_CUDA_KERNEL_LAUNCH();
    return true;
}

bool launch_swa(const Params& p) {
    constexpr int resident_ctas = FusedH64ResidentHeadK128PrefillTraits::kPersistentCtas;
    if (!p.topk_length)
        return launch_fused_h64_prefill_split_head_wi<FusedH64ResidentHeadK128PrefillTraits>(p, resident_ctas);

    // Use more CTAs per query until the query grid fills the device.
    if (p.s_q <= 9)
        return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<128>>(p, 4 * p.s_q);
    if (p.s_q <= 19) {
        constexpr int panel_size = FusedH64ResidentHeadK128PrefillTraits::kBlockN;
        // Use compact B for pools that fit one panel, or one panel plus
        // a 16-row tail when the two-CTA query grid fills at least 32 SMs.
        if (p.s_kv <= panel_size || (p.s_q >= 16 && p.s_kv <= panel_size + 16))
            return launch_fused_h64_prefill_split_head_wi<FusedH32SplitHeadWiTraits<true, false>>(p, 2 * p.s_q);
        if (p.stride_q_s_q == FusedH32PackedSwaParams::stride_q_s_q
            && p.stride_kv_s_kv == FusedH32PackedSwaParams::stride_kv_s_kv
            && p.stride_indices_s_q == FusedH32PackedSwaParams::stride_indices_s_q)
            return launch_fused_h64_prefill_split_head_wi<FusedH32SplitHeadWiTraits<true, true>>(p, 2 * p.s_q);
        return launch_fused_h64_prefill_split_head_wi<FusedH32SplitHeadWiTraits<false, false>>(p, 2 * p.s_q);
    }
    if (p.s_q <= resident_ctas)
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<true>>(p, p.s_q);

    // Use alternating waves for the short-tail windows and fixed banks
    // on long inputs where each CTA can prefetch across many queries.
    if ((p.s_q >= 2 * resident_ctas - 2 && p.s_q <= 2 * resident_ctas)
        || (p.s_q > 9 * resident_ctas / 2 && p.s_q <= 5 * resident_ctas))
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<false, true, true>>(p, resident_ctas);
    if (p.s_q <= 9 * resident_ctas / 2)
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<false>>(p, resident_ctas);
    if (p.s_q <= 32768)
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<false, true>>(p, resident_ctas);
    return false;
}

bool launch_k640(const Params& p, int sm_count) {
    if (p.s_q <= sm_count)
        return launch_fused_h64_prefill_split_head_wi<K640Wi>(p, p.s_q);
    if (p.s_q < 512)
        return launch_fused_h64_prefill_split_head_wi<K640PersistentWi>(p, sm_count);
    return launch_fused_h64_prefill_split_head_wi<K640StagedWi>(p, sm_count);
}

} // namespace

bool try_fused_prefill_hs64_split_head_wi(const Params& p, int sm_count) {
    if (p.s_q <= 0) return false;
    const bool resident_inputs = has_h64_resident_head_prefill_inputs(p);
    const bool guarded_offsets = resident_inputs && has_h64_prefill_u32_kv_byte_offsets(p);
    if (p.topk_length) {
        if (resident_inputs && p.topk == 128 && sm_count == 39) return launch_swa(p);
        if (guarded_offsets && p.topk == 640 && p.s_q > sm_count / 2)
            return launch_fused_h64_prefill_split_head_wi<CsaWi>(p, p.s_q);
        return false;
    }
    if (sm_count != 39) return false;

    if (resident_inputs) {
        if (p.topk == 128) return launch_swa(p);
        if (guarded_offsets && p.s_q <= 9) {
            if (p.topk == 512)
                return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<512>>(p, 4 * p.s_q);
            if (p.topk == 640)
                return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<640>>(p, 4 * p.s_q);
            if (p.topk == 1024)
                return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<1024>>(p, 4 * p.s_q);
        }
        if (p.topk == 1024 && p.s_q == 48) {
            if (guarded_offsets) return launch_fused_h64_prefill_split_head_wi<K1024Wi>(p, p.s_q);
            return launch_fused_h64_prefill_split_head_wi<FusedH64ResidentHeadK1024PrefillTraits>(p, sm_count);
        }
        if (p.topk == 640 && p.s_q >= 20) {
            if (guarded_offsets) return launch_k640(p, sm_count);
            return launch_fused_h64_prefill_split_head_wi<FusedH64ResidentHeadPrefillTraits>(
                p, std::min(p.s_q, sm_count));
        }
    }

    if (!use_h32n64_splitd_prefill(p)) return false;
    const int grid = 2 * p.s_q;
    if (p.topk == 512)
        return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowFixedKPrefillTraits<512>>(p, grid);
    if (p.topk == 1024)
        return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowFixedKPrefillTraits<1024>>(p, grid);
    if (!has_h32n64_narrow_kv_offsets(p)) {
        run_fused_prefill_hs64_wide_offsets(p);
        return true;
    }
    if (!has_h32n64_aligned_inputs(p))
        return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowOffsetUnalignedPrefillTraits>(p, grid);
    return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowOffsetPrefillTraits>(p, grid);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
