// The generated cases (cases.json, from gen_cases.py, a second implementation of the format in Python): each
// request must give exactly the segments listed, each segment's ids must be its text tokenized alone, and a second
// encode (segments now from the cache) must give the same ids. Invalid requests must be refused with a sentence.
#include <atomic>
#include <cstdio>
#include <thread>
#include <string>
#include <vector>

#include "tests/chat/check.h"

namespace fp4::chat::test {

void test_cases(const text::Tokenizer& tok, const std::string& repo) {
#ifdef NIBBLER_MODEL_FLASH_NEXT
    // cases.json is gen_cases.py's second implementation of the Qwen4 format; Flash-Next's format is checked against
    // its own template in test_goldens (tests/golden/flash_next)
    (void)tok, (void)repo;
    std::printf("cases: Qwen4's format, not this model's (Flash-Next: goldens)\n");
    return;
#endif
    const double t0 = now_s();
    JsonFile f;
    if (!expect(f.load(repo + "/tests/chat/cases.json"), "cannot read tests/chat/cases.json (run gen_cases.py)")) return;
    EncoderOptions o;
    o.cache_min_bytes = 16;   // most client segments go through the cache
    Encoder basalt_like(tok, o);
    o.late_system_as_user = true;
    Encoder late(tok, o);
    int lates = 0, valid = 0, valid_ok = 0, invalid = 0, invalid_ok = 0, segments = 0, orders = 0;
    Prompt p, again;
    std::vector<TokenId> ids;
    for (const json::Value& c : f.root().items()) {
        const std::string_view name = c["name"].as_string();
        std::string error;
        EncodeOptions eo;
        eo.want_text = true;
        eo.add_generation_prompt = c["generation"].as_bool();
        const Encoder& enc = c["late_system_as_user"].as_bool() ? late : basalt_like;
        lates += c["late_system_as_user"].as_bool();
        const bool ok = enc.encode(c["request"], p, &error, eo);
        if (c["error"].as_bool()) {
            ++invalid;
            const bool good = !ok && !error.empty();
            invalid_ok += good;
            expect(good, "%.*s: accepted", static_cast<int>(name.size()), name.data());
            continue;
        }
        ++valid;
        if (!expect(ok, "%.*s: refused: %s", static_cast<int>(name.size()), name.data(), error.c_str())) continue;
        const json::Value& want = c["segments"];
        bool same = p.segments.size() == want.size();
        size_t bad = 0;
        for (size_t i = 0; same && i < want.size(); ++i) {
            const Segment& s = p.segments[i];
            const std::string_view t = std::string_view(p.text).substr(s.text_begin, s.text_end - s.text_begin);
            ids.clear();
            if (want[i][0].as_bool()) tok.encode_with_special(t, ids);
            else tok.encode(t, ids);
            same = s.special == want[i][0].as_bool() && t == want[i][1].as_string() &&
                   std::equal(ids.begin(), ids.end(), p.ids.begin() + s.token_begin, p.ids.begin() + s.token_end) &&
                   ids.size() == s.token_end - s.token_begin;
            bad = i;
        }
        segments += static_cast<int>(want.size());
        if (!same) {
            std::string ours = "?", theirs = "?";
            if (bad < p.segments.size())
                ours = p.text.substr(p.segments[bad].text_begin, p.segments[bad].text_end - p.segments[bad].text_begin);
            if (bad < want.size()) theirs = want[bad][1].as_string();
            expect(false, "%.*s: segment %zu of %zu/%zu: ours [%s], expected [%s]", static_cast<int>(name.size()),
                   name.data(), bad, p.segments.size(), want.size(), ours.substr(0, 200).c_str(),
                   theirs.substr(0, 200).c_str());
        }
        // the same request again: client segments come from the cache now
        const bool ok2 = enc.encode(c["request"], again, &error, eo);
        same = same && expect(ok2 && again.ids == p.ids && again.text == p.text, "%.*s: second encode differs",
                              static_cast<int>(name.size()), name.data());
        // turns cover the prompt in order, each from its header
        bool turns = !p.turns.empty() && p.turns[0].message == kServerTurn && p.turns[0].token_begin == 0 &&
                     p.turns.back().token_end == p.ids.size();
        for (size_t i = 1; i < p.turns.size(); ++i)
            turns = turns && p.turns[i].token_begin == p.turns[i - 1].token_end &&
                    p.ids[p.turns[i].token_begin] == tok.special_id("<|im_start|>");
        same = same && expect(turns, "%.*s: turns", static_cast<int>(name.size()), name.data());
        // media: the pad token of each part
        for (const Media& m : p.media)
            same = same && expect(m.token < p.ids.size() && (p.ids[m.token] == tok.special_id("<|image_pad|>") ||
                                                             p.ids[m.token] == tok.special_id("<|video_pad|>")),
                                  "%.*s: media token", static_cast<int>(name.size()), name.data());
        orders += c.find("tool_results") != nullptr;
        valid_ok += same;
    }
    const CacheStats cs = basalt_like.cache_stats();
    std::printf("cases: %d/%d generated requests give the expected %d segments (%d tool-order cases, %d with late system "
                "messages as user turns), "
                "%d/%d invalid ones refused; cache %llu hits, %llu misses; %.2f s\n",
                valid_ok, valid, segments, orders, lates, invalid_ok, invalid, static_cast<unsigned long long>(cs.hits),
                static_cast<unsigned long long>(cs.misses), now_s() - t0);

    // One encoder shared by 8 threads, with a cache so small that it evicts all the time: every prompt must still
    // be the one an encoder without a cache makes.
    const double t1 = now_s();
    EncoderOptions none;
    none.cache_bytes = 0;
    Encoder plain(tok, none);
    std::vector<const json::Value*> requests;
    std::vector<std::vector<TokenId>> want;
    for (const json::Value& c : f.root().items()) {
        if (c["error"].as_bool()) continue;
        if (!plain.encode(c["request"], p, nullptr)) continue;
        requests.push_back(&c["request"]);
        want.push_back(p.ids);
    }
    EncoderOptions tiny;
    tiny.cache_bytes = 64 << 10;
    tiny.cache_min_bytes = 1;
    Encoder shared(tok, tiny);
    std::atomic<int> wrong{0}, done{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            Prompt mine;
            for (int round = 0; round < 3; ++round)
                for (size_t i = static_cast<size_t>(t); i < requests.size(); i += 3) {   // overlapping shares
                    if (!shared.encode(*requests[i], mine, nullptr) || mine.ids != want[i]) ++wrong;
                    ++done;
                }
        });
    for (std::thread& th : threads) th.join();
    const CacheStats ts = shared.cache_stats();
    expect(wrong == 0 && ts.evictions > 0, "shared encoder: %d of %d prompts wrong, %llu evictions", wrong.load(),
           done.load(), static_cast<unsigned long long>(ts.evictions));
    expect(ts.bytes <= tiny.cache_bytes, "the cache stays within its budget");
    std::printf("cases: 8 threads, one encoder, 64 KB cache: %d prompts, %d wrong; %llu hits, %llu evictions, "
                "%.1f KB held; %.2f s\n",
                done.load(), wrong.load(), static_cast<unsigned long long>(ts.hits),
                static_cast<unsigned long long>(ts.evictions), ts.bytes / 1024.0, now_s() - t1);
}

}  // namespace fp4::chat::test
