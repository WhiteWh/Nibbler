// The Basalt goldens (tests/golden/basalt): every captured chat request must encode to the prompt Basalt fed the
// model, segment by segment and id by id, and every captured reply's token ids must parse to the reasoning, answer
// and tool calls Basalt returned, also piece by piece as its event streams sent them.
#include <cstdio>
#include <string>
#include <vector>

#include "tests/chat/check.h"

#ifndef _WIN32
#include <glob.h>
#endif

namespace fp4::chat::test {

namespace {

std::vector<TokenId> ids_of(const json::Value& list) {
    std::vector<TokenId> out;
    for (const json::Value& v : list.items()) out.push_back(static_cast<TokenId>(v.as_int64()));
    return out;
}

// One chunk of a streamed answer: kind and text.
using Piece = std::pair<EventKind, std::string>;

// The pieces of Basalt's event stream, in order.
bool stream_pieces(const json::Value& lines, std::vector<Piece>& out, std::string& finish) {
    for (const json::Value& l : lines.items()) {
        const std::string_view s = l.as_string();
        if (!s.starts_with("data: {")) continue;
        json::Document d;
        if (!d.parse(s.substr(6))) return false;
        const json::Value& choices = d.root()["choices"];
        if (choices.size() == 0) continue;
        const json::Value& c = choices[0];
        if (c["finish_reason"].is_string()) finish = c["finish_reason"].as_string();
        const json::Value& delta = c["delta"];
        if (!delta["reasoning_content"].as_string().empty())
            out.emplace_back(EventKind::reasoning, std::string(delta["reasoning_content"].as_string()));
        if (!delta["content"].as_string().empty())
            out.emplace_back(EventKind::content, std::string(delta["content"].as_string()));
        for (const json::Value& tc : delta["tool_calls"].items()) {
            const json::Value& fn = tc["function"];
            if (fn.find("name") != nullptr) out.emplace_back(EventKind::tool_start, std::string(fn["name"].as_string()));
            if (!fn["arguments"].as_string().empty())
                out.emplace_back(EventKind::tool_args, std::string(fn["arguments"].as_string()));
        }
    }
    return true;
}

// Every chunk Basalt sent must be one or more whole pieces of ours, of the same kind, in order: we never send a piece
// that Basalt split differently, and joined the two say the same.
bool same_chunks(const std::vector<Piece>& basalt, const std::vector<Piece>& ours, std::string& why) {
    size_t j = 0;
    for (size_t i = 0; i < basalt.size(); ++i) {
        const auto& [kind, text] = basalt[i];
        std::string got;
        while (j < ours.size() && ours[j].second.empty() && ours[j].first != EventKind::tool_start) ++j;
        if (j < ours.size() && ours[j].first == EventKind::tool_start) {
            if (kind != EventKind::tool_start || ours[j].second != text) {
                why = "chunk " + std::to_string(i) + ": expected a call to " + text;
                return false;
            }
            ++j;
            continue;
        }
        while (got.size() < text.size() && j < ours.size() && ours[j].first == kind) got += ours[j++].second;
        if (got != text) {
            why = "chunk " + std::to_string(i) + ": Basalt sent \"" + text + "\", ours \"" + got + "\"";
            return false;
        }
    }
    while (j < ours.size() && ours[j].second.empty() && ours[j].first != EventKind::tool_start) ++j;
    if (j != ours.size()) {
        why = "we sent more: \"" + ours[j].second + "\"";
        return false;
    }
    return true;
}

const char* kDirs[] = {"chat", "score", "copy", "agent"};

}  // namespace

#ifdef NIBBLER_MODEL_FLASH_NEXT
// Flash-Next has its own chat format: tests/golden/flash_next/cases.json (gen_flash_next.py) holds the prompts the
// model's chat_template.jinja renders for the Basalt goldens' chat requests and for the format's own cases, with the
// ids its tokenizer.json gives; the encoder must give the same text and the same ids. (Basalt's replies are Qwen4's
// output ids, so the reply half of the Qwen4 goldens has no Flash-Next counterpart.)
void test_goldens(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_s();
    Encoder enc(tok);
    JsonFile f;
    if (!expect(f.load(repo + "/tests/golden/flash_next/cases.json"), "cannot read tests/golden/flash_next/cases.json "
                                                                         "(run tests/chat/gen_flash_next.py)"))
        return;
    int n = 0, ok = 0, tokens = 0;
    for (const json::Value& c : f.root().items()) {
        ++n;
        const std::string name(c["name"].as_string());
        Prompt p;
        std::string error;
        EncodeOptions eo;
        eo.want_text = true;
        const bool encoded = enc.encode(c["request"], p, &error, eo);
        expect(encoded, "%s: encode failed: %s", name.c_str(), error.c_str());
        const std::vector<TokenId> want = ids_of(c["prompt"]["token_ids"]);
        tokens += static_cast<int>(want.size());
        const bool same = encoded && p.ids == want && p.text == c["prompt"]["text"].as_string();
        if (!same && encoded) {
            size_t d = 0;
            while (d < want.size() && d < p.ids.size() && want[d] == p.ids[d]) ++d;
            expect(false, "%s: prompt differs at token %zu of %zu (ours %zu tokens)", name.c_str(), d, want.size(),
                   p.ids.size());
        }
        ok += same;
        bool turns_ok = !p.turns.empty() && p.turns.front().token_begin == 0 && p.turns.back().token_end == p.ids.size();
        for (size_t i = 1; i < p.turns.size(); ++i) turns_ok = turns_ok && p.turns[i].token_begin == p.turns[i - 1].token_end;
        expect(turns_ok, "%s: turn offsets", name.c_str());
    }
    std::printf("goldens (Flash-Next): %d cases, prompts %d/%d exact (%d tokens) (%.2f s)\n", n, ok, n, tokens,
                now_s() - t0);
}
#else
void test_goldens(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_s();
    Encoder enc(tok);
    Parser parser(tok);
    int files = 0, prompts_ok = 0, segments = 0, segments_ok = 0, tokens = 0;
    int outputs = 0, outputs_ok = 0, streams = 0, streams_ok = 0;
    const std::string base = repo + "/tests/golden/basalt/";
    // the output ids of each logprobs file, for the streamed twin sent without them (03 <- 02 and so on)
    std::vector<std::pair<std::string, std::vector<TokenId>>> outputs_of;
    for (const char* dir : kDirs) {
        for (int n = 1; n <= 14; ++n) {
#ifdef _WIN32
            WIN32_FIND_DATAA fd;
            char pattern[512];
            std::snprintf(pattern, sizeof pattern, "%s%s/%02d_*.json", base.c_str(), dir, n);
            const HANDLE h = FindFirstFileA(pattern, &fd);
            if (h == INVALID_HANDLE_VALUE) continue;
            FindClose(h);
            const std::string name = std::string(dir) + "/" + fd.cFileName;
#else
            char pattern[512];
            std::snprintf(pattern, sizeof pattern, "%s%s/%02d_*.json", base.c_str(), dir, n);
            glob_t found{};
            if (glob(pattern, 0, nullptr, &found) != 0) {  // no file with this number
                globfree(&found);
                continue;
            }
            const std::string path = found.gl_pathv[0];
            globfree(&found);
            const std::string name = std::string(dir) + "/" + path.substr(path.rfind('/') + 1);
#endif
            JsonFile f;
            if (!expect(f.load(base + name), "%s: cannot read", name.c_str())) continue;
            ++files;
            const json::Value& root = f.root();
            const json::Value& body = root["request"]["body"];
            const json::Value& prompt = root["prompt"];

            // ---- the prompt ----
            Prompt p;
            std::string error;
            EncodeOptions eo;
            eo.want_text = true;
            const bool encoded = enc.encode(body, p, &error, eo);
            expect(encoded, "%s: encode failed: %s", name.c_str(), error.c_str());
            const std::vector<TokenId> want = ids_of(prompt["token_ids"]);
            tokens += static_cast<int>(want.size());
            bool same = encoded && p.ids == want && p.text == prompt["text"].as_string();
            const json::Value& segs = prompt["segments"];
            for (size_t i = 0; i < segs.size(); ++i) {
                ++segments;
                const json::Value& s = segs[i];
                bool ok = i < p.segments.size();
                if (ok) {
                    const Segment& m = p.segments[i];
                    const std::vector<TokenId> sid = ids_of(s["token_ids"]);
                    ok = m.special == s["special"].as_bool() &&
                         std::string_view(p.text).substr(m.text_begin, m.text_end - m.text_begin) == s["text"].as_string() &&
                         std::vector<TokenId>(p.ids.begin() + m.token_begin, p.ids.begin() + m.token_end) == sid;
                }
                segments_ok += ok;
                if (!ok && same) expect(false, "%s: segment %zu differs", name.c_str(), i);
                same = same && ok;
            }
            same = same && p.segments.size() == segs.size();
            if (!same && encoded) {
                size_t d = 0;
                while (d < want.size() && d < p.ids.size() && want[d] == p.ids[d]) ++d;
                expect(false, "%s: prompt differs at token %zu of %zu (ours %zu tokens, %zu segments vs %zu)",
                       name.c_str(), d, want.size(), p.ids.size(), p.segments.size(), segs.size());
            } else {
                expect(same, "%s: prompt", name.c_str());
            }
            prompts_ok += same;
            // the turns cover the prompt without gaps
            bool turns_ok = !p.turns.empty() && p.turns.front().token_begin == 0 && p.turns.back().token_end == p.ids.size();
            for (size_t i = 1; i < p.turns.size(); ++i) turns_ok = turns_ok && p.turns[i].token_begin == p.turns[i - 1].token_end;
            expect(turns_ok, "%s: turn offsets", name.c_str());

            // ---- the reply ----
            const json::Value& output = root["output"];
            std::vector<TokenId> out_ids;
            if (output.is_object()) {
                out_ids = ids_of(output["token_ids"]);
                outputs_of.emplace_back(name.substr(0, name.find('_')), out_ids);
            } else if (root["response"]["lines"].is_array()) {
                // the streamed twin of the file before it, sent with the same request: same greedy reply
                char prev[64];
                std::snprintf(prev, sizeof prev, "%s/%02d", dir, n - 1);
                for (const auto& [k, v] : outputs_of)
                    if (k == prev) out_ids = v;
            }
            if (out_ids.empty()) continue;
            const json::Value* message = nullptr;
            std::string_view want_finish;
            if (root["reply"].is_object()) {
                message = &root["reply"]["message"];
                want_finish = root["reply"]["finish_reason"].as_string();
            } else {
                message = &root["response"]["body"]["choices"][0]["message"];
                want_finish = root["response"]["body"]["choices"][0]["finish_reason"].as_string();
            }
            const bool streamed = root["response"]["lines"].is_array();
            // a reply cut by max_tokens has no end token
            const bool cap = want_finish == "length";
            parser.reset(p.thinking(), p.tools);
            Reply r;
            feed(parser, out_ids, r, cap);
            bool ok = r.reasoning == (*message)["reasoning_content"].as_string() &&
                      r.content == (*message)["content"].as_string() && r.finish == want_finish;
            const json::Value& calls = (*message)["tool_calls"];
            ok = ok && calls.size() == r.calls.size();
            for (size_t i = 0; ok && i < calls.size(); ++i) {
                const json::Value& fn = calls[i]["function"];
                // the non-streamed answer carries json.dumps of the arguments, the streamed one the pieces joined
                ok = fn["name"].as_string() == r.calls[i].name &&
                     fn["arguments"].as_string() == (streamed ? r.calls[i].streamed : r.calls[i].args) && r.calls[i].complete;
            }
            ++outputs;
            outputs_ok += ok;
            if (!ok) {
                std::string a, b;
                json::dump(*message, a, {.ensure_ascii = false});
                b = "reasoning=\"" + r.reasoning + "\" content=\"" + r.content + "\" finish=" + r.finish;
                for (const auto& c : r.calls) b += " call " + c.name + " " + c.args + " / " + c.streamed;
                expect(false, "%s: reply differs\n    basalt %s\n    ours   %s", name.c_str(), a.c_str(), b.c_str());
            } else {
                expect(true, "");
            }
            if (streamed) {
                std::vector<Piece> chunks;
                std::string finish;
                ++streams;
                const bool read = stream_pieces(root["response"]["lines"], chunks, finish);
                std::string why;
                const bool sok = read && same_chunks(chunks, r.pieces, why) && finish == r.finish;
                streams_ok += sok;
                expect(sok, "%s: stream: %s (finish %s / %s)", name.c_str(), why.c_str(), finish.c_str(), r.finish.c_str());
            }
        }
    }
    std::printf("goldens: %d files; prompts %d/%d exact (%d tokens), segments %d/%d; replies %d/%d, streams %d/%d "
                "chunk by chunk; %.2f s\n",
                files, prompts_ok, files, tokens, segments_ok, segments, outputs_ok, outputs, streams_ok, streams,
                now_s() - t0);
}
#endif

}  // namespace fp4::chat::test
