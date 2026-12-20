// layer_dump: the decode path's debug pass over a list of token ids, one token at a time, from a fresh slot. Writes
// the streams of the last position after the embedding and after every layer (f32 [kLayers + 1][4 * hidden]), its
// routed experts (i32 [kLayers][top-k]) and their weights, the inject weights (f32 [kLayers][2][4]) and logits (f32 [vocab]) to <out>.streams, .experts, .weights, .inject, .logits, for a
// comparison with tools/ref (forward_ref_fn.py dump). Bring-up of a new geometry.
//   layer_dump <out prefix> <id,id,...> [--model-dir D]
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/engine/core.h"

using namespace fp4;

int main(int argc, char** argv) {
    if (argc < 3) return std::printf("usage: layer_dump <out prefix> <id,id,...> [--model-dir D]\n"), 2;
    const std::string out = argv[1];
    std::vector<int> ids;
    for (const char* p = argv[2]; *p;) {
        char* e = nullptr;
        ids.push_back(static_cast<int>(std::strtol(p, &e, 10)));
        p = *e == ',' ? e + 1 : e;
        if (e == p && *p) return std::printf("bad id list\n"), 2;
    }
    engine::CoreOptions o;
    for (int i = 3; i + 1 < argc; i += 2)
        if (std::string(argv[i]) == "--model-dir") o.model_dir = argv[i + 1];
    o.slots = 1;
    o.max_context = 4096;
    o.kv_gib = 2;   // also the scratch of the expert re-layout at load (1.5 GB per layer at 512 experts x 640)
    o.drafter = false;
    o.verbose = false;
    o.debug = true;
    o.stage2 = std::getenv("NIBBLER_STAGE2") ? static_cast<int>(engine::stage2_from_env()) : 0;   // stage 1 unless set
    std::string err;
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    engine::DebugResult dbg;
    std::vector<float> z(engine::kVocab);
    for (size_t p = 0; p < ids.size(); ++p)
        if (!core->step_debug(0, ids[p], nullptr, nullptr, &dbg, &err) || !core->read_logits(z.data(), &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
    auto write = [&](const std::string& ext, const void* d, size_t bytes) {
        FILE* f = std::fopen((out + ext).c_str(), "wb");
        if (!f || std::fwrite(d, 1, bytes, f) != bytes) return false;
        return std::fclose(f) == 0;
    };
    if (!write(".streams", dbg.streams.data(), dbg.streams.size() * 4) ||
        !write(".experts", dbg.experts.data(), dbg.experts.size() * 4) ||
        !write(".inject", dbg.inject.data(), dbg.inject.size() * 4) ||
        !write(".mlpR", dbg.mlp_R.data(), dbg.mlp_R.size() * 4) || !write(".mlpy", dbg.mlp_y.data(), dbg.mlp_y.size() * 4) || !write(".weights", dbg.weights.data(), dbg.weights.size() * 4) || !write(".logits", z.data(), z.size() * 4))
        return std::printf("ERROR: cannot write %s.*\n", out.c_str()), 1;
    int best = 0;
    for (int i = 1; i < engine::kVocab; ++i)
        if (z[static_cast<size_t>(i)] > z[static_cast<size_t>(best)]) best = i;
    std::printf("layer_dump: %zu ids, next token %d, streams %zu floats\n", ids.size(), best, dbg.streams.size());
    return 0;
}
