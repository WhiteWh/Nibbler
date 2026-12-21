// media_tests.cpp - expand_media (src/chat/media.h): the pad of each image and video part widened as the checkpoint's
// processor widens it, checked against prompt texts written out by hand from its rules, and every token offset of
// the prompt moved with it. The rules (checkpoint processing_qwen4.py, "PQ"):
//   PQ:164-169  an image's pad becomes prod(grid_thw) / 4 pads (grid_t = 1: gh * gw in the merged grid);
//   PQ:171-201  a video's pad becomes, per temporal group, "<{t:.1f} seconds>" <|vision_start|> + (h*w/4) pads +
//               <|vision_end|>; the template's own markers stay around it, so they nest (spec 16 2.2);
//   PQ:591-617  every pad id is replaced by its replacement string tokenized whole with special tokens allowed.
#include <cstdio>
#include <string>
#include <vector>

#include "src/chat/media.h"
#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

std::string decode(const text::Tokenizer& tok, std::span<const TokenId> ids) {
    std::string s;
    tok.decode(ids, s);
    return s;
}

std::string repeat(std::string_view s, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) out += s;
    return out;
}

// The encoder's prompt for `request`, or an empty prompt after a failed check.
bool encode(const Encoder& enc, std::string_view request, Prompt& p, JsonFile& holder) {
    holder.text.assign(request);
    if (!expect(holder.doc.parse(holder.text), "media: request does not parse: %.80s", holder.text.c_str())) return false;
    std::string err;
    return expect(enc.encode(holder.root(), p, &err, {.want_text = true}), "media: encode failed: %s", err.c_str());
}

// The parts of a prompt expand_media reads and writes (Prompt itself only moves).
Prompt copy(const Prompt& a) {
    Prompt b;
    b.ids = a.ids;
    b.turns = a.turns;
    b.segments = a.segments;
    b.media = a.media;
    b.text = a.text;
    return b;
}

// What a widened prompt must look like beside the prompt before (`old`), with `repl[k]` the replacement text of part
// k: each old segment's ids again, the pad replaced; turns, segments and media moved; spans at their pads.
void check_layout(const text::Tokenizer& tok, const char* what, const Prompt& old, const Prompt& now,
                  const std::vector<std::string>& repl, const std::vector<MediaSpan>& spans) {
    std::vector<TokenId> want;
    std::vector<uint32_t> moved(old.ids.size() + 1);   // old boundary -> new boundary
    size_t k = 0;
    for (size_t i = 0; i < old.ids.size(); ++i) {
        moved[i] = static_cast<uint32_t>(want.size());
        if (k < old.media.size() && old.media[k].token == i) {
            tok.encode_with_special(repl[k], want);
            ++k;
        } else {
            want.push_back(old.ids[i]);
        }
    }
    moved[old.ids.size()] = static_cast<uint32_t>(want.size());
    expect(now.ids == want, "media %s: ids (%zu, want %zu)", what, now.ids.size(), want.size());
    bool seg_ok = now.segments.size() == old.segments.size();
    for (size_t s = 0; seg_ok && s < old.segments.size(); ++s) {
        const Segment &a = old.segments[s], &b = now.segments[s];
        seg_ok = b.token_begin == moved[a.token_begin] && b.token_end == moved[a.token_end] &&
                 b.text_begin == a.text_begin && b.text_end == a.text_end && b.special == a.special;
    }
    expect(seg_ok, "media %s: segments moved with the pads", what);
    bool turn_ok = now.turns.size() == old.turns.size();
    for (size_t t = 0; turn_ok && t < old.turns.size(); ++t)
        turn_ok = now.turns[t].token_begin == moved[old.turns[t].token_begin] &&
                  now.turns[t].token_end == moved[old.turns[t].token_end] && now.turns[t].message == old.turns[t].message;
    expect(turn_ok, "media %s: turns moved with the pads", what);
    expect(now.text == old.text, "media %s: the text keeps the marker form", what);
    // every span: gh*gw pads of its kind from its cell, a vision start before and a vision end after
    bool span_ok = true;
    const TokenId vs = tok.special_id("<|vision_start|>"), ve = tok.special_id("<|vision_end|>");
    for (const MediaSpan& sp : spans) {
        const TokenId pad = tok.special_id(old.media[sp.media].kind == MediaKind::image ? "<|image_pad|>" : "<|video_pad|>");
        const size_t n = static_cast<size_t>(sp.gh) * static_cast<size_t>(sp.gw);
        span_ok = span_ok && sp.cell >= 1 && sp.cell + n < now.ids.size() && now.ids[sp.cell - 1] == vs &&
                  now.ids[sp.cell + n] == ve;
        for (size_t j = 0; span_ok && j < n; ++j) span_ok = now.ids[sp.cell + j] == pad;
    }
    expect(span_ok, "media %s: each span is its pads between vision markers", what);
    bool media_ok = now.media.size() == old.media.size();
    for (size_t m = 0; media_ok && m < now.media.size(); ++m) {
        size_t first = 0;
        while (first < spans.size() && spans[first].media != m) ++first;
        media_ok = first < spans.size() && now.media[m].token == spans[first].cell && now.media[m].kind == old.media[m].kind;
    }
    expect(media_ok, "media %s: media[].token is the first pad", what);
}

}  // namespace

void test_media(const text::Tokenizer& tok) {
    const long long fails0 = g_tally.fails, checks0 = g_tally.checks;
    const double t0 = now_s();
    Encoder enc(tok);
    const TokenId image_pad = tok.special_id("<|image_pad|>"), video_pad = tok.special_id("<|video_pad|>");
    expect(image_pad == 248056 && video_pad == 248057 && tok.special_id("<|vision_start|>") == 248053 &&
               tok.special_id("<|vision_end|>") == 248054,
           "media: vision token ids (spec 16 2.1)");
    constexpr std::string_view kImg = R"({"type": "image_url", "image_url": {"url": "data:,"}})";
    constexpr std::string_view kVid = R"({"type": "video_url", "video_url": {"url": "data:,"}})";
    const std::string I = "<|image_pad|>", V = "<|video_pad|>", S = "<|vision_start|>", E = "<|vision_end|>";
    std::vector<MediaSpan> spans;
    std::string err;

    // 1. One image, gh 2 x gw 3 (spec 16 3.4 example 1): the one pad becomes 6.
    {
        JsonFile j;
        Prompt old;
        Prompt p;
        if (encode(enc, std::string(R"({"messages": [{"role": "user", "content": [)") + std::string(kImg) + "]}]}", old, j)) {
            p = copy(old);
            const MediaShape shape{1, 2, 3, {}};
            expect(expand_media(p, std::span(&shape, 1), tok, spans, &err), "media one image: %s", err.c_str());
            check_layout(tok, "one image", old, p, {repeat(I, 6)}, spans);
            expect(spans.size() == 1 && spans[0].gh == 2 && spans[0].gw == 3 && spans[0].group == 0 && spans[0].media == 0 &&
                       spans[0].cell == old.media[0].token,
                   "media one image: one span 2 x 3 at the old pad");
            // the whole user turn, written out from PQ:164-169
            const Turn& u = p.turns[1];
            expect(decode(tok, std::span(p.ids).subspan(u.token_begin, u.token_end - u.token_begin)) ==
                       "<|im_start|>user\n" + S + repeat(I, 6) + E + "<|im_end|>\n",
                   "media one image: the user turn reads <|vision_start|> + 6 pads + <|vision_end|>");
            expect(p.ids.size() == old.ids.size() + 5, "media one image: 5 tokens added (%zu -> %zu)", old.ids.size(), p.ids.size());
            // a second call refuses: the pad no longer stands alone between the markers
            std::vector<TokenId> before = p.ids;
            expect(!expand_media(p, std::span(&shape, 1), tok, spans, &err) && p.ids == before,
                   "media one image: widening twice is refused and leaves the prompt");
        }
    }

    // 2. Two images in two user turns with text and an assistant turn between: the second moves by the first's rows.
    {
        JsonFile j;
        Prompt old;
        Prompt p;
        const std::string req = std::string(R"({"messages": [{"role": "user", "content": [)") + std::string(kImg) +
                                R"(, {"type": "text", "text": "and"}, )" + std::string(kImg) +
                                R"(]}, {"role": "assistant", "content": "Two cats."}, {"role": "user", "content": [)" +
                                std::string(kImg) + R"(, {"type": "text", "text": "And this one?"}]}]})";
        if (encode(enc, req, old, j)) {
            p = copy(old);
            const MediaShape shapes[3] = {{1, 8, 8, {}}, {1, 4, 16, {}}, {1, 13, 7, {}}};
            expect(old.media.size() == 3, "media three images: %zu parts", old.media.size());
            expect(expand_media(p, shapes, tok, spans, &err), "media three images: %s", err.c_str());
            check_layout(tok, "three images", old, p, {repeat(I, 64), repeat(I, 64), repeat(I, 91)}, spans);
            expect(spans.size() == 3 && spans[0].cell == old.media[0].token && spans[1].cell == old.media[1].token + 63 &&
                       spans[2].cell == old.media[2].token + 63 + 63 && spans[2].gh == 13 && spans[2].gw == 7,
                   "media three images: cells %u %u %u", spans.size() > 0 ? spans[0].cell : 0,
                   spans.size() > 1 ? spans[1].cell : 0, spans.size() > 2 ? spans[2].cell : 0);
            const Turn& u = p.turns[1];
            expect(decode(tok, std::span(p.ids).subspan(u.token_begin, u.token_end - u.token_begin)) ==
                       "<|im_start|>user\n" + S + repeat(I, 64) + E + "and" + S + repeat(I, 64) + E + "<|im_end|>\n",
                   "media three images: the first user turn");
#ifdef NIBBLER_MODEL_FLASH_NEXT
            const std::string gen = "<|im_start|>assistant\n<think>\n";   // its template's generation prompt
#else
            const std::string gen = "<|im_start|>assistant\n<think>";
#endif
            expect(decode(tok, std::span(p.ids).subspan(p.turns.back().token_begin)) == gen,
                   "media three images: the generation prompt moved to the end");
        }
    }

    // 3. An image between texts, in a system and a tool message too (every role can carry media, spec 16 2.1).
    {
        JsonFile j;
        Prompt old;
        Prompt p;
        const std::string req =
            std::string(R"({"messages": [{"role": "system", "content": [{"type": "text", "text": "Rules:"}, )") +
            std::string(kImg) +
            R"(]}, {"role": "user", "content": [{"type": "text", "text": "Look at this:\n"}, )" + std::string(kImg) +
            R"(, {"type": "text", "text": "\nWhat is it?"}]}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": [)" +
            std::string(kImg) + "]}], \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"shot\", \"parameters\": {}}}]}";
        if (encode(enc, req, old, j)) {
            p = copy(old);
            const MediaShape shapes[3] = {{1, 8, 9, {}}, {1, 16, 16, {}}, {1, 9, 8, {}}};
            expect(expand_media(p, shapes, tok, spans, &err), "media between texts: %s", err.c_str());
            check_layout(tok, "between texts", old, p, {repeat(I, 72), repeat(I, 256), repeat(I, 72)}, spans);
            const std::string user = "<|im_start|>user\nLook at this:\n" + S + repeat(I, 256) + E + "\nWhat is it?<|im_end|>\n";
#ifdef NIBBLER_MODEL_FLASH_NEXT   // tool results go into a user turn, each in <tool_response> tags
            const std::string tool = "<|im_start|>user\n<tool_response>\n" + S + repeat(I, 72) + E + "\n</tool_response><|im_end|>\n";
#else
            const std::string tool = "<|im_start|>tool\n" + S + repeat(I, 72) + E + "\n<|im_end|>\n";
#endif
            std::string all = decode(tok, p.ids);
            expect(all.find(user) != std::string::npos, "media between texts: the user turn reads text, image, text");
            expect(all.find(tool) != std::string::npos, "media between texts: the tool turn holds its image");
            expect(all.find("Rules:" + S + repeat(I, 72) + E + "<|im_end|>") != std::string::npos,
                   "media between texts: the system turn holds its image");
            // the text segments after the image hold exactly the ids they held before
            bool same = true;
            for (size_t s = 0; s < old.segments.size(); ++s) {
                const Segment &a = old.segments[s], &b = p.segments[s];
                if (a.special) continue;
                same = same && a.token_end - a.token_begin == b.token_end - b.token_begin &&
                       std::equal(old.ids.begin() + a.token_begin, old.ids.begin() + a.token_end, p.ids.begin() + b.token_begin);
            }
            expect(same, "media between texts: every text segment keeps its ids");
        }
    }

    // 4. A video of 3 groups (2 x 2 merged each) between texts, then an image: nested markers and timestamps
    //    (PQ:171-201). Timestamps as src/media prints them: 30 frames at 10 fps -> 0.3, 1.4, 2.6 s (spec 17 5.2).
    {
        JsonFile j;
        Prompt old;
        Prompt p;
        const std::string req = std::string(R"({"messages": [{"role": "user", "content": [{"type": "text", "text": "Watch:"}, )") +
                                std::string(kVid) + R"(, {"type": "text", "text": "then"}, )" + std::string(kImg) + "]}]}";
        if (encode(enc, req, old, j)) {
            p = copy(old);
            const std::vector<std::string> stamps = {"<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"};
            const MediaShape shapes[2] = {{3, 2, 2, stamps}, {1, 8, 8, {}}};
            expect(expand_media(p, shapes, tok, spans, &err), "media video: %s", err.c_str());
            std::string vrepl;
            for (const std::string& st : stamps) vrepl += st + S + repeat(V, 4) + E;
            check_layout(tok, "video", old, p, {vrepl, repeat(I, 64)}, spans);
            const Turn& u = p.turns[1];
            const std::string want = "<|im_start|>user\nWatch:" + S + "<0.3 seconds>" + S + repeat(V, 4) + E + "<1.4 seconds>" +
                                     S + repeat(V, 4) + E + "<2.6 seconds>" + S + repeat(V, 4) + E + E + "then" + S +
                                     repeat(I, 64) + E + "<|im_end|>\n";
            expect(decode(tok, std::span(p.ids).subspan(u.token_begin, u.token_end - u.token_begin)) == want,
                   "media video: the user turn reads the nested form of spec 16 2.2");
            // the timestamp text tokenizes alone as inside the string (it sits between special tokens, spec 16 2.2)
            std::vector<TokenId> stamp;
            tok.encode(stamps[1], stamp);
            const size_t at = spans.size() > 1 ? spans[1].cell - 1 - stamp.size() : 0;
            expect(spans.size() == 4 && std::equal(stamp.begin(), stamp.end(), p.ids.begin() + static_cast<std::ptrdiff_t>(at)),
                   "media video: the second timestamp's ids equal its text tokenized alone (%zu ids)", stamp.size());
            bool groups = spans.size() == 4;
            for (uint32_t g = 0; groups && g < 3; ++g)
                groups = spans[g].media == 0 && spans[g].group == g && spans[g].gh == 2 && spans[g].gw == 2;
            groups = groups && spans[3].media == 1 && spans[3].group == 0 && spans[1].cell == spans[0].cell + 4 + 1 + stamp.size() + 1;
            expect(groups, "media video: three group spans, then the image's");
            expect(p.media[0].token == spans[0].cell && p.media[1].token == spans[3].cell, "media video: media tokens");
        }
    }

    // 5. Refusals: the prompt stays as it was.
    {
        JsonFile j;
        Prompt p;
        if (encode(enc, std::string(R"({"messages": [{"role": "user", "content": [)") + std::string(kVid) + "]}]}", p, j)) {
            const std::vector<TokenId> before = p.ids;
            const std::vector<std::string> one = {"<0.5 seconds>"};
            const std::vector<std::string> bad = {"<|vision_end|>"};
            struct Case {
                const char* what;
                MediaShape shape;
                size_t count;
            };
            const Case cases[] = {
                {"no shape", {1, 2, 2, {}}, 0},
                {"empty grid", {1, 0, 4, one}, 1},
                {"stamps missing", {2, 2, 2, one}, 1},
                {"video as image (no stamps)", {1, 2, 2, {}}, 1},
                {"a stamp that is a vision token", {1, 2, 2, bad}, 1},
                {"a grid far too large", {1, 1 << 13, 1 << 13, one}, 1},
            };
            for (const Case& c : cases) {
                err.clear();
                const bool ok = expand_media(p, std::span(&c.shape, c.count), tok, spans, &err);
                expect(!ok && !err.empty() && p.ids == before && spans.empty(), "media refusal %s: %s", c.what, err.c_str());
            }
            Prompt none;
            JsonFile k;
            if (encode(enc, R"({"messages": [{"role": "user", "content": "hi"}]})", none, k)) {
                const std::vector<TokenId> ids = none.ids;
                expect(expand_media(none, {}, tok, spans, &err) && none.ids == ids && spans.empty(),
                       "media: a prompt without media stays as it is");
            }
        }
    }

    // 6. Cost: a conversation of 20 images of 4096 rows each.
    {
        JsonFile j;
        Prompt p;
        std::string req = R"({"messages": [)";
        for (int m = 0; m < 20; ++m) {
            if (m) req += ", ";
            req += R"({"role": "user", "content": [{"type": "text", "text": "picture )" + std::to_string(m) + "\"}, " +
                   std::string(kImg) + R"(]}, {"role": "assistant", "content": "ok"})";
        }
        req += "]}";
        if (encode(enc, req, p, j)) {
            std::vector<MediaShape> shapes(20, MediaShape{1, 64, 64, {}});
            const double t = now_s();
            const bool ok = expand_media(p, shapes, tok, spans, &err);
            const double ms = (now_s() - t) * 1000;
            expect(ok && spans.size() == 20 && p.ids.size() > 20 * 4096, "media cost: 20 images widened");
            std::printf("media: 20 images of 4096 rows widened in %.2f ms (%zu tokens)\n", ms, p.ids.size());
        }
    }
    std::printf("media: one image, three images, images in system/user/tool turns between texts, a 3-group video and an "
                "image, 7 refusals: %lld checks, %lld failed (%.2f s)\n",
                g_tally.checks - checks0, g_tally.fails - fails0, now_s() - t0);
}

}  // namespace fp4::chat::test
