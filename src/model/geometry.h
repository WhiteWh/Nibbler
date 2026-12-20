// geometry.h - the sizes of the model the engine is compiled for, in one place. The kernels and the engine take their
// compile-time sizes from fp4::geom::G (today Qwen4-35B-A3B; the build is byte-for-byte the one before this header).
// Next to each kernel's constants a static_assert names what its code assumes beyond the size itself (head pairing,
// tile shapes, shared memory), so a model of the same family with other sizes fails to compile at the exact places
// that need work instead of computing wrong values. Values: config.json text_config of Qwen4-35B-A3B.
#pragma once

namespace fp4::geom {

struct Qwen4 {
    static constexpr const char* name = "qwen4-35b-a3b";
    static constexpr int hidden = 2048;          // hidden_size = ple_embed_dim
    static constexpr int layers = 40;            // num_hidden_layers
    static constexpr int qsa_layers = 10;        // full_attention_interval 4
    static constexpr int gdn_layers = layers - qsa_layers;
    static constexpr int vocab = 248320;
    static constexpr int experts = 256;          // num_experts
    static constexpr int top_k = 8;              // num_experts_per_tok
    static constexpr int moe_inner = 512;        // moe_intermediate_size
    static constexpr int shared_inner = 512;     // shared_expert_intermediate_size
    static constexpr int hc_rank = 256;          // hc_lowrank
    static constexpr int q_heads = 16;           // num_attention_heads
    static constexpr int kv_heads = 2;
    static constexpr int head_dim = 256;
    static constexpr int lin_key_heads = 16;     // linear_num_key_heads
    static constexpr int lin_value_heads = 32;   // linear_num_value_heads
    static constexpr int lin_dim = 128;          // linear_key_head_dim = linear_value_head_dim
    static constexpr int max_positions = 1048576;
    static constexpr int ngram_shard_rows = 1250028;   // rows of each of the 128 n-gram table shards (E4M3, hidden / 16 wide)
    static constexpr bool has_dflash = true;           // a DFlash 2 drafter exists for this model
};

struct FlashNext {
    static constexpr const char* name = "qwen3.8-flash-next";
    static constexpr int hidden = 2560;
    static constexpr int layers = 48;
    static constexpr int qsa_layers = 12;
    static constexpr int gdn_layers = layers - qsa_layers;
    static constexpr int vocab = 248320;
    static constexpr int experts = 512;
    static constexpr int top_k = 10;
    static constexpr int moe_inner = 640;
    static constexpr int shared_inner = 640;
    static constexpr int hc_rank = 320;
    static constexpr int q_heads = 24;
    static constexpr int kv_heads = 2;
    static constexpr int head_dim = 256;
    static constexpr int lin_key_heads = 16;
    static constexpr int lin_value_heads = 48;
    static constexpr int lin_dim = 128;
    static constexpr int max_positions = 262144;
    static constexpr int ngram_shard_rows = 2500012;
    static constexpr bool has_dflash = true;            // incoai/Qwen3.8-Flash-Next-DFlash2
};

// The DFlash 2 drafter of each model (its config.json). taps: the target layers whose rows feed the drafter's fc;
// tap_after: the mean of the four streams after the layer (Flash-Next's drafter), else the layer's attention read (the
// hyper-connection's mixed row, Qwen4's).
struct DraftQwen4 {
    static constexpr int hidden = 2048, heads = 16, kv_heads = 2, ff = 6144;
    static constexpr double rope_theta = 1e7;
    static constexpr int taps[5] = {20, 24, 28, 32, 36};
    static constexpr bool tap_after = false;
};
struct DraftFlashNext {   // incoai/Qwen3.8-Flash-Next-DFlash2
    static constexpr int hidden = 2560, heads = 32, kv_heads = 8, ff = 7680;
    static constexpr double rope_theta = 1e4;
    static constexpr int taps[5] = {5, 15, 25, 35, 45};
    static constexpr bool tap_after = true;
};

#if defined(NIBBLER_MODEL_FLASH_NEXT)
using G = FlashNext;
using DG = DraftFlashNext;
#else
using G = Qwen4;
using DG = DraftQwen4;
#endif
static_assert(DG::hidden == G::hidden, "the drafter reads the target's embedding and head");

static_assert(G::gdn_layers + G::qsa_layers == G::layers);
static_assert(G::layers % 4 == 0, "full_attention_interval 4: every 4th layer is QSA");

}  // namespace fp4::geom
