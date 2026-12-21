// encoder.cpp - an OpenAI-style chat request to Qwen4 prompt token ids. Reads the request as Basalt 0.7.1's front end
// does, renders the segments of the checkpoint's encoder (encoding_qwen4.py) and tokenizes each segment on its own:
// the fixed parts of the format from precomputed ids, the client's text through a cache keyed by its bytes.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>

#include "src/chat/chat.h"
#include "src/chat/hash.h"
#include "src/chat/pytext.h"

namespace fp4::chat {

using json::Value;

std::string_view effort_name(Effort e) noexcept {
    switch (e) {
        case Effort::off: return "off";
        case Effort::low: return "low";
        case Effort::high: return "high";
        case Effort::xhigh: return "xhigh";
    }
    return "high";
}

namespace {

// The fixed segments of the format. Special ones are tokenized with control tokens recognised; the effort sentences
// and the call example are data (the encoder writes them as message text), constant all the same.
enum Fixed : int16_t {
    kNone = -1,
    kSysHead, kUserHead, kAsstHead, kToolHead, kImEndNl, kNlImEndNl, kImEnd, kNl, kNlNl, kThinkOpen, kThinkClose,
    kToolsHead, kToolsTail, kCallOpen, kCallClose, kImage, kVideo,
    kEffortOff, kEffortLow, kEffortHigh, kEffortXhigh, kCallExample,
    // Qwen3.8-Flash-Next's own format (its chat_template.jinja; render_flash_next)
    kFnXhigh, kFnLow, kFnToolsHead, kFnToolsTail, kFnThinkOpen, kFnThinkClose, kFnThinkEmpty, kFnUserBare,
    kFnRespOpen, kFnRespClose,
    kFixedCount
};

struct FixedText {
    std::string_view text;
    bool special;
};

constexpr FixedText kFixed[kFixedCount] = {
    {"<|im_start|>system\n", true},
    {"<|im_start|>user\n", true},
    {"<|im_start|>assistant\n", true},
    {"<|im_start|>tool\n", true},
    {"<|im_end|>\n", true},
    {"\n<|im_end|>\n", true},
    {"<|im_end|>", true},
    {"\n", true},
    {"\n\n", true},
    {"<think>", true},
    {"</think>", true},
    {"# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
     "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
     true},
    {"</tools>\n\nIf you choose to call a function, use exactly this format:\n", true},
    {"<tool_call>\n", true},
    {"</tool_call>", true},
    {"<|vision_start|><|image_pad|><|vision_end|>", true},
    {"<|vision_start|><|video_pad|><|vision_end|>", true},
    {"Reasoning effort is set to off.", false},
    {"Reasoning effort is set to low.", false},
    {"Reasoning effort is set to high.", false},
    {"Reasoning effort is set to xhigh.", false},
    {"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", false},
    {"Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
     "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
     false},
    {"Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without "
     "unnecessary elaboration.",
     false},
    {"# Tools\n\nYou have access to the following functions:\n\n<tools>", true},
    {"\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
     "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
     "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
     "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
     "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- "
     "Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
     "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
     "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
     true},
    {"<think>\n", true},
    {"\n</think>\n\n", true},
    {"<think>\n\n</think>\n\n", true},
    {"<|im_start|>user", true},
    {"\n<tool_response>\n", true},
    {"\n</tool_response>", true},
};

#ifdef NIBBLER_MODEL_FLASH_NEXT
constexpr bool kFlashNextFormat = true;
#else
constexpr bool kFlashNextFormat = false;
#endif

constexpr Fixed kHeadOf[4] = {kSysHead, kUserHead, kAsstHead, kToolHead};

// The segment cache: client text -> its token ids, least recently used out first. Keyed by a 64-bit hash and
// checked against the stored bytes, so a collision costs a tokenization, never a wrong id.
class SegmentCache {
public:
    explicit SegmentCache(size_t budget) : budget_(budget) {}

    bool lookup(uint64_t hash, std::string_view text, std::vector<TokenId>& out) {
        std::lock_guard lock(mu_);
        const auto it = map_.find(hash);
        if (it == map_.end() || it->second->text != text) {
            ++stats_.misses;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        out.insert(out.end(), it->second->ids.begin(), it->second->ids.end());
        ++stats_.hits;
        return true;
    }

    void insert(uint64_t hash, std::string_view text, std::span<const TokenId> ids) {
        const size_t cost = text.size() + ids.size() * sizeof(TokenId) + 96;
        if (cost > budget_ / 4) return;  // one segment may not take over the cache
        std::lock_guard lock(mu_);
        if (const auto it = map_.find(hash); it != map_.end()) {
            stats_.bytes -= it->second->cost;
            lru_.erase(it->second);
            map_.erase(it);
        }
        lru_.push_front(Entry{hash, std::string(text), std::vector<TokenId>(ids.begin(), ids.end()), cost});
        map_.emplace(hash, lru_.begin());
        stats_.bytes += cost;
        while (stats_.bytes > budget_ && !lru_.empty()) {
            const Entry& old = lru_.back();
            stats_.bytes -= old.cost;
            map_.erase(old.hash);
            lru_.pop_back();
            ++stats_.evictions;
        }
        stats_.entries = map_.size();
    }

    CacheStats stats() {
        std::lock_guard lock(mu_);
        stats_.entries = map_.size();
        return stats_;
    }

    void clear() {
        std::lock_guard lock(mu_);
        map_.clear();
        lru_.clear();
        stats_.bytes = 0;
        stats_.entries = 0;
    }

private:
    struct Entry {
        uint64_t hash;
        std::string text;
        std::vector<TokenId> ids;
        size_t cost;
    };
    std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
    size_t budget_;
    CacheStats stats_;
};

// Owned text that must not move while the segments point at it: blocks that are never reallocated.
class Arena {
public:
    std::string_view copy(std::string_view s) {
        if (s.empty()) return {};
        if (block_ == blocks_.size() || used_ + s.size() > sizes_[block_]) next(s.size());
        char* p = blocks_[block_].get() + used_;
        std::memcpy(p, s.data(), s.size());
        used_ += s.size();
        return {p, s.size()};
    }
    void reset() {
        block_ = 0;
        used_ = 0;
        if (blocks_.size() > 8) {  // keep a few blocks for the next request
            blocks_.resize(8);
            sizes_.resize(8);
        }
    }

private:
    void next(size_t need) {
        if (block_ < blocks_.size()) ++block_;
        while (block_ < blocks_.size() && sizes_[block_] < need) ++block_;
        if (block_ == blocks_.size()) {
            const size_t size = std::max<size_t>(need, size_t{1} << 16);
            blocks_.push_back(std::make_unique<char[]>(size));
            sizes_.push_back(size);
        }
        used_ = 0;
    }
    std::vector<std::unique_ptr<char[]>> blocks_;
    std::vector<size_t> sizes_;
    size_t block_ = 0, used_ = 0;
};

enum class PartKind : uint8_t { text, image, video };

struct Part {
    PartKind kind;
    std::string_view text;
    uint32_t index;
    const Value* value;
};

struct Call {
    std::string_view body;   // "<function=NAME>\n...</function>\n"
    std::string_view id;     // the call's id when it is a non-empty string
};

struct Msg {
    Role role;
    int32_t source;
    uint32_t parts_begin, parts_end;
    uint32_t calls_begin, calls_end;
    std::string_view reasoning;   // assistant: the thinking, before its outer white space is stripped
    std::string_view call_id;     // tool: tool_call_id when it is a non-empty string
};

struct Seg {
    const char* p;
    uint32_t n;
    int16_t fixed;
    bool special;
    int32_t turn;    // index into Prompt::turns of the turn it belongs to
    int32_t media;   // index into Prompt::media, or -1
};

bool truthy(const Value& v) {
    switch (v.type()) {
        case json::Type::null: return false;
        case json::Type::boolean: return v.as_bool();
        case json::Type::number: return v.is_integer() ? (v.as_int64() != 0 || !v.integer_text().empty())
                                                       : v.as_double() != 0.0;
        case json::Type::string: return !v.as_string().empty();
        case json::Type::array:
        case json::Type::object: return v.size() != 0;
    }
    return false;
}

std::string brief(const Value& v) {  // a value for an error sentence, cut short
    std::string s;
    if (v.is_string()) {
        s = "'";
        s += v.as_string().substr(0, 80);
        s += "'";
    } else if (json::dump(v, s, {.ensure_ascii = false}) != json::Errc::ok) {
        s = "?";
    }
    if (s.size() > 120) s.resize(120);
    return s;
}

std::string_view lower_ascii(std::string_view s, char (&buf)[16]) {
    if (s.size() > sizeof buf) return {};
    for (size_t i = 0; i < s.size(); ++i) buf[i] = (s[i] >= 'A' && s[i] <= 'Z') ? static_cast<char>(s[i] + 32) : s[i];
    return {buf, s.size()};
}

// Basalt's thinking levels: what a client's word means before the model's own level is chosen.
enum Level : uint8_t { kUnset, kOff, kMinimal, kLow, kMedium, kHigh, kMax };

struct Thinking {
    bool off = false;
    Level level = kUnset;
};

// One client value for the effort (reasoning_effort and its other spellings).
bool read_effort(const Value& v, Thinking& t, std::string* error) {
    if (v.is_null() || (v.is_string() && v.as_string().empty())) return true;
    if (v.is_bool() && !v.as_bool()) {
        t.off = true;
        return true;
    }
    char buf[16];
    const std::string_view key = v.is_string() ? lower_ascii(py::strip(v.as_string()), buf) : std::string_view();
    static constexpr struct {
        std::string_view word;
        Level level;
    } kWords[] = {{"none", kOff},   {"off", kOff},     {"minimal", kMinimal}, {"disabled", kOff}, {"false", kOff},
                  {"no_think", kOff}, {"low", kLow},   {"medium", kMedium},   {"high", kHigh},    {"xhigh", kMax},
                  {"max", kMax},    {"maximum", kMax}};
    for (const auto& w : kWords) {
        if (w.word != key) continue;
        if (w.level == kOff) t.off = true;
        else t.level = w.level;
        return true;
    }
    *error = "unknown reasoning effort " + brief(v) + ": use none, low, medium, high or max";
    return false;
}

bool resolve_thinking(const Value& req, Effort default_effort, Effort& effort, bool& preserve, std::string* error) {
    Thinking t;
    if (const Value& b = req["reasoning_budget"]; !b.is_null()) {   // llama.cpp's reasoning_budget
        const bool whole = b.is_integer() || (b.is_real() && std::floor(b.as_double()) == b.as_double());
        if (!whole) {
            *error = "reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not " + brief(b);
            return false;
        }
        const double n = b.as_double();
        if (n == 0) t.off = true;
        else t.level = n < 0 ? kMax : n <= 2048 ? kLow : n <= 8192 ? kMedium : kHigh;
    }
    const Value& reasoning = req["reasoning"];   // the Responses-style {"effort", "enabled"}, an object or nothing
    const Value& word = truthy(req["reasoning_effort"]) ? req["reasoning_effort"] : reasoning["effort"];
    if (!read_effort(word, t, error)) return false;
    const Value& enabled = reasoning["enabled"];
    if (enabled.is_bool() && !enabled.as_bool()) t.off = true;
    const Value& top = req["enable_thinking"];
    if (top.is_bool() && !top.as_bool()) t.off = true;
    const Value& kw = req["chat_template_kwargs"];
    if (!kw.is_null() && !kw.is_object()) {
        *error = "chat_template_kwargs must be an object";
        return false;
    }
    if (const Value* e = kw.find("reasoning_effort")) {
        if (!read_effort(*e, t, error)) return false;
    }
    if (const Value* e = kw.find("enable_thinking"); e && !kw.find("thinking") && !truthy(*e)) t.off = true;
    else if (const Value* th = kw.find("thinking"); th && !truthy(*th)) t.off = true;
    preserve = true;
    for (std::string_view name : {"preserve_reasoning", "preserve_thinking"}) {
        const Value* p = kw.find(name);
        if (p == nullptr || p->is_null()) continue;
        if (!p->is_bool()) {
            *error = std::string(name) + ": expected true or false, not " + brief(*p);
            return false;
        }
        preserve = p->as_bool();
    }
    if (t.off || t.level == kMinimal) effort = Effort::off;   // the model has no minimal level
    else if (t.level == kLow) effort = Effort::low;
    else if (t.level == kMedium || t.level == kHigh) effort = Effort::high;
    else if (t.level == kMax) effort = Effort::xhigh;
    else effort = default_effort;
    return true;
}

}  // namespace

struct Prompt::Scratch {
    Arena arena;
    std::string tmp;
    json::Document args_doc;
    std::vector<Msg> msgs;
    std::vector<Part> parts;
    std::vector<Call> calls;
    std::vector<Seg> segs;
    std::vector<uint32_t> order;
};

Prompt::Prompt() = default;
Prompt::~Prompt() = default;
Prompt::Prompt(Prompt&&) noexcept = default;
Prompt& Prompt::operator=(Prompt&&) noexcept = default;

struct Encoder::Impl {
    const text::Tokenizer& tok;
    EncoderOptions opt;
    std::vector<TokenId> fixed_ids[kFixedCount];
    mutable SegmentCache cache;

    Impl(const text::Tokenizer& t, const EncoderOptions& o) : tok(t), opt(o), cache(o.cache_bytes) {
        for (int i = 0; i < kFixedCount; ++i) {
            if (kFixed[i].special) tok.encode_with_special(kFixed[i].text, fixed_ids[i]);
            else tok.encode(kFixed[i].text, fixed_ids[i]);
        }
    }

    bool read_request(const Value& req, Prompt& out, std::string* error) const;
    bool read_message(const Value& m, int32_t index, Prompt& out, std::string* error) const;
    bool read_content(const Value& content, Prompt::Scratch& s, std::string* error) const;
    bool read_calls(const Value& calls, Prompt::Scratch& s, std::string* error) const;
    bool read_tools(const Value& req, Prompt& out, std::string* error) const;
    void render(Prompt& out, const EncodeOptions& eo) const;
    void render_flash_next(Prompt& out, const EncodeOptions& eo) const;
    void tokenize(Prompt& out, const EncodeOptions& eo) const;
};

Encoder::Encoder(const text::Tokenizer& tok, const EncoderOptions& options)
    : impl_(std::make_unique<Impl>(tok, options)) {}
Encoder::~Encoder() = default;

CacheStats Encoder::cache_stats() const { return impl_->cache.stats(); }
void Encoder::clear_cache() { impl_->cache.clear(); }

std::string Encoder::forced_opening(std::string_view name) {
    if (name.empty()) return "<tool_call>\n<function";   // the model goes on with "=name>" (chat.h)
    std::string s = "<tool_call>\n<function=";
    s += name;
    s += ">\n";
    return s;
}

// Content as Basalt reads it: a string; a list of parts (text parts, each its own segment; image and video parts
// as placeholders; other kinds dropped); one part object; null. A number or boolean is written as JSON, as the
// checkpoint's encoder does.
bool Encoder::Impl::read_content(const Value& content, Prompt::Scratch& s, std::string* error) const {
    if (content.is_null()) return true;
    if (content.is_string()) {
        s.parts.push_back({PartKind::text, content.as_string(), 0, &content});
        return true;
    }
    if (content.is_bool() || content.is_number()) {
        s.tmp.clear();
        json::dump(content, s.tmp, {.ensure_ascii = false});
        s.parts.push_back({PartKind::text, s.arena.copy(s.tmp), 0, &content});
        return true;
    }
    std::span<const Value> items = content.items();
    if (content.is_object()) items = {&content, 1};
    for (uint32_t i = 0; i < items.size(); ++i) {
        const Value& part = items[i];
        if (part.is_string()) {   // a bare string part is text to the checkpoint's encoder
            s.parts.push_back({PartKind::text, part.as_string(), i, &part});
            continue;
        }
        if (!part.is_object()) continue;
        const Value& type = part["type"];
        const std::string_view t = type.as_string();
        if (type.is_null() || t == "text" || t == "input_text") {
            const Value& text = part["text"];
            if (!text.is_null() && !text.is_string()) {
                *error = "content text must be a string";
                return false;
            }
            s.parts.push_back({PartKind::text, text.as_string(), i, &part});
        } else if (t == "image_url" || t == "input_image" || t == "image") {
            s.parts.push_back({PartKind::image, {}, i, &part});
        } else if (t == "video_url" || t == "input_video" || t == "video") {
            s.parts.push_back({PartKind::video, {}, i, &part});
        }
    }
    return true;
}

// An earlier reply's calls, each rendered to the body the model writes between <tool_call> and </tool_call>.
// Arguments as Basalt reads them: JSON text (blank: none; not JSON: one parameter "arguments" with the text), an
// object, or any other value as the one parameter "arguments".
bool Encoder::Impl::read_calls(const Value& calls, Prompt::Scratch& s, std::string* error) const {
    if (!truthy(calls)) return true;
    if (!calls.is_array()) {
        *error = "tool_calls must be a list of objects";
        return false;
    }
    for (const Value& c : calls.items()) {
        if (!c.is_object()) {
            *error = "tool_calls must be a list of objects";
            return false;
        }
        const Value* fn = c.find("function");
        if (fn == nullptr) fn = &c;
        if (!fn->is_object()) {
            *error = "tool_calls must be a list of objects (each with a \"function\" object)";
            return false;
        }
        const Value& name = (*fn)["name"];
        if (!name.is_string() || name.as_string().empty()) {
            *error = "each tool call must have a string name";
            return false;
        }
        const Value* args = fn->find("arguments");
        Value parsed;
        if (args != nullptr && args->is_string()) {
            const std::string_view text = args->as_string();
            if (py::strip(text).empty()) args = nullptr;
            else if (s.args_doc.parse(text)) args = &(parsed = s.args_doc.root());
            // text that is not JSON stays a string: the history goes to the model as written
        }
        std::string& b = s.tmp;
        b.clear();
        b += "<function=";
        b += name.as_string();
        b += ">\n";
        const auto parameter = [&](std::string_view key, const Value& v) {
            b += "<parameter=";
            b += key;
            b += ">\n";
            if (v.is_string()) b += v.as_string();
            else json::dump(v, b, {.ensure_ascii = false});
            b += "\n</parameter>\n";
        };
        if (args == nullptr || args->is_null()) {
        } else if (args->is_object()) {
            for (const json::Member& m : args->members()) parameter(m.key, m.value);
        } else {
            parameter("arguments", *args);
        }
        b += "</function>\n";
        const Value& id = c["id"];
        s.calls.push_back({s.arena.copy(b), id.as_string()});
    }
    return true;
}

bool Encoder::Impl::read_message(const Value& m, int32_t index, Prompt& out, std::string* error) const {
    Prompt::Scratch& s = *out.scratch;
    if (!m.is_object()) {
        *error = "messages must be a list of objects";
        return false;
    }
    const std::string_view role = m["role"].as_string();
    Msg msg{};
    msg.source = index;
    if (role == "system" || role == "developer") msg.role = Role::system;
    else if (role == "user") msg.role = Role::user;
    else if (role == "assistant") msg.role = Role::assistant;
    else if (role == "tool") msg.role = Role::tool;
    else {
        *error = role.empty() ? std::string("each message must have a string role")
                              : "unsupported message role: '" + std::string(role.substr(0, 40)) +
                                    "', expected ('system', 'user', 'assistant', 'tool')";
        return false;
    }
    msg.parts_begin = static_cast<uint32_t>(s.parts.size());
    if (!read_content(m["content"], s, error)) return false;
    msg.parts_end = static_cast<uint32_t>(s.parts.size());
    msg.calls_begin = msg.calls_end = static_cast<uint32_t>(s.calls.size());
    if (msg.role == Role::assistant) {
        // The thinking: reasoning_content, else reasoning (the checkpoint encoder's second name); a string, a list
        // of text parts, or any other value as JSON.
        const Value* r = m.find("reasoning_content");
        if (r == nullptr) r = m.find("reasoning");
        if (r != nullptr && r->is_string()) {
            msg.reasoning = r->as_string();
        } else if (r != nullptr && r->is_array()) {
            s.tmp.clear();
            for (const Value& p : r->items()) {
                if (p.is_string()) s.tmp += p.as_string();
                else if (p.is_object() && (p["type"].is_null() || p["type"].as_string() == "text")) {
                    const Value& t = p["text"];
                    if (!t.is_null() && !t.is_string()) {
                        *error = "reasoning_content text must be a string";
                        return false;
                    }
                    s.tmp += t.as_string();
                } else {
                    json::dump(p, s.tmp, {.ensure_ascii = false});
                }
            }
            msg.reasoning = s.arena.copy(s.tmp);
        } else if (r != nullptr && !r->is_null()) {
            s.tmp.clear();
            json::dump(*r, s.tmp, {.ensure_ascii = false});
            msg.reasoning = s.arena.copy(s.tmp);
        }
        if (!read_calls(m["tool_calls"], s, error)) return false;
        msg.calls_end = static_cast<uint32_t>(s.calls.size());
    }
    if (msg.role == Role::tool) msg.call_id = m["tool_call_id"].as_string();
    s.msgs.push_back(msg);
    return true;
}

// Tools as Basalt checks them; each is shown to the model as {"type": "function", "function": {...}}.
bool Encoder::Impl::read_tools(const Value& req, Prompt& out, std::string* error) const {
    const Value& tools = req["tools"];
    if (!truthy(tools)) return true;
    static constexpr std::string_view kShape =
        "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}";
    if (!tools.is_array()) {
        *error = "tools must be a list of tool objects, each " + std::string(kShape);
        return false;
    }
    for (size_t i = 0; i < tools.size(); ++i) {
        const Value& t = tools[i];
        if (!t.is_object()) {
            *error = "tools must be a list of tool objects, each " + std::string(kShape);
            return false;
        }
        const bool wrapped = t["type"].as_string() == "function";
        const Value* fn = wrapped ? t.find("function") : nullptr;
        if (fn == nullptr) fn = &t;
        const Value& name = (*fn)["name"];
        if (!fn->is_object() || !name.is_string() || name.as_string().empty()) {
            *error = "tools[" + std::to_string(i) + "] has no name: each tool must be " + std::string(kShape);
            return false;
        }
        const Value* params = fn->find("parameters");
        if (params != nullptr && !params->is_null() && !params->is_object()) {
            *error = "tools[" + std::to_string(i) + "] (" + std::string(name.as_string().substr(0, 60)) +
                     "): \"parameters\" must be an object (the JSON schema of its parameters)";
            return false;
        }
        out.tools.push_back({name.as_string(), *fn});
    }
    return true;
}

bool Encoder::Impl::read_request(const Value& req, Prompt& out, std::string* error) const {
    Prompt::Scratch& s = *out.scratch;
    if (!req.is_object()) {
        *error = "send a JSON object";
        return false;
    }
    if (!resolve_thinking(req, opt.default_effort, out.effort, out.preserve_thinking, error)) return false;
    if (!read_tools(req, out, error)) return false;

    // tool_choice: "none" takes the tools out of the prompt; "required" and a named tool are checked here, the
    // server writes the opening of the forced call (forced_opening).
    const Value& choice = req["tool_choice"];
    std::string_view name;
    bool ok = true;
    if (choice.is_null() || choice.as_string() == "auto") out.tool_choice = ToolChoice::automatic;
    else if (choice.as_string() == "none") out.tool_choice = ToolChoice::none;
    else if (choice.as_string() == "required") out.tool_choice = ToolChoice::required;
    else if (choice.is_object()) {
        const std::string_view kind = choice["type"].as_string();
        if (kind == "auto") out.tool_choice = ToolChoice::automatic;
        else if (kind == "none") out.tool_choice = ToolChoice::none;
        else if (kind == "any" || kind == "required") out.tool_choice = ToolChoice::required;
        else if (kind == "function" || kind == "tool" || kind == "custom") {
            name = choice["function"]["name"].as_string();
            if (name.empty()) name = choice["name"].as_string();
            if (name.empty()) {
                *error = "tool_choice: a named choice needs the tool's name";
                return false;
            }
            if (const std::string_view space = choice["namespace"].as_string(); !space.empty()) {
                s.tmp.assign(space).append(".").append(name);
                name = s.arena.copy(s.tmp);
            }
            out.tool_choice = ToolChoice::named;
        } else ok = false;
    } else ok = false;
    if (!ok) {
        *error = "tool_choice: unsupported value " + brief(choice) +
                 "; use auto, none, required (Anthropic: any) or a named tool";
        return false;
    }
    if (out.tool_choice == ToolChoice::none) out.tools.clear();
    if (out.tool_choice == ToolChoice::required) {
        if (out.tools.empty()) {
            *error = "tool_choice: required needs at least one tool in the request";
            return false;
        }
        if (out.tools.size() == 1) out.forced_tool = out.tools[0].name;
    } else if (out.tool_choice == ToolChoice::named) {
        if (std::none_of(out.tools.begin(), out.tools.end(), [&](const ToolSpec& t) { return t.name == name; })) {
            *error = "tool_choice: the request has no tool named '" + std::string(name.substr(0, 80)) + "'";
            return false;
        }
        out.forced_tool = name;
    }

    const Value& messages = req["messages"];
    if (!messages.is_array()) {
        *error = "messages must be a list of objects";
        return false;
    }
    for (size_t i = 0; i < messages.size(); ++i)
        if (!read_message(messages[i], static_cast<int32_t>(i), out, error)) return false;

    // Tool results that answer the calls of the assistant message right before them go into the order of those
    // calls, only for a complete, unambiguous run (as many results as calls, every id a non-empty string, no id
    // twice, the same ids on both sides). Basalt's rule (frontend._order_chat_tool_results).
    std::vector<Msg>& msgs = s.msgs;
    for (size_t i = 0; i < msgs.size();) {
        if (msgs[i].role != Role::tool) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < msgs.size() && msgs[j].role == Role::tool) ++j;
        if (i > 0 && msgs[i - 1].role == Role::assistant) {
            const Msg& a = msgs[i - 1];
            const size_t n = a.calls_end - a.calls_begin;
            bool complete = n == j - i;
            for (size_t k = 0; complete && k < n; ++k) {
                const std::string_view id = s.calls[a.calls_begin + k].id;
                complete = !id.empty() && !msgs[i + k].call_id.empty();
                for (size_t l = 0; complete && l < k; ++l)
                    complete = s.calls[a.calls_begin + l].id != id && msgs[i + l].call_id != msgs[i + k].call_id;
            }
            // same sets: with unique ids on both sides, every result must name one of the calls
            auto rank = [&](std::string_view id) -> size_t {
                for (size_t k = 0; k < n; ++k)
                    if (s.calls[a.calls_begin + k].id == id) return k;
                return n;
            };
            for (size_t k = i; complete && k < j; ++k) complete = rank(msgs[k].call_id) < n;
            if (complete)
                std::stable_sort(msgs.begin() + static_cast<ptrdiff_t>(i), msgs.begin() + static_cast<ptrdiff_t>(j),
                                 [&](const Msg& x, const Msg& y) { return rank(x.call_id) < rank(y.call_id); });
        }
        i = j;
    }
    if (opt.late_system_as_user)
        for (size_t i = 0; i < msgs.size(); ++i)
            if (msgs[i].role == Role::system && msgs[i].source > 0) msgs[i].role = Role::user;
    if (!out.preserve_thinking) {
        // thinking survives only on and after the last user turn; without a user turn all of it stays
        ptrdiff_t last_user = -1;
        for (size_t i = 0; i < msgs.size(); ++i)
            if (msgs[i].role == Role::user) last_user = static_cast<ptrdiff_t>(i);
        for (ptrdiff_t i = 0; i < last_user; ++i)
            if (msgs[static_cast<size_t>(i)].role == Role::assistant) msgs[static_cast<size_t>(i)].reasoning = {};
    }
    return true;
}

// Qwen3.8-Flash-Next: the segments of its chat_template.jinja (add_vision_id off), in order. Efforts: off = the
// template's enable_thinking false; low and xhigh its sentences; high = its medium (no sentence). Contents are trimmed
// as the template's render_content|trim does; consecutive tool results share one user turn.
void Encoder::Impl::render_flash_next(Prompt& out, const EncodeOptions& eo) const {
    Prompt::Scratch& s = *out.scratch;
    std::vector<Seg>& segs = s.segs;
    int32_t turn = -1;
    const auto fixed = [&](Fixed f) {
        segs.push_back({kFixed[f].text.data(), static_cast<uint32_t>(kFixed[f].text.size()), f, kFixed[f].special,
                        turn, -1});
    };
    const auto data = [&](std::string_view t) {
        if (!t.empty()) segs.push_back({t.data(), static_cast<uint32_t>(t.size()), kNone, false, turn, -1});
    };
    const auto open_turn = [&](int32_t message, Role role) {
        out.turns.push_back({message, role, 0, 0});
        turn = static_cast<int32_t>(out.turns.size()) - 1;
    };
    const auto media = [&](const Part& p, const Msg& m) {
        fixed(p.kind == PartKind::image ? kImage : kVideo);
        segs.back().media = static_cast<int32_t>(out.media.size());
        out.media.push_back({p.kind == PartKind::image ? MediaKind::image : MediaKind::video,
                             static_cast<uint32_t>(m.source), p.index, 0, *p.value});
    };
    // a message's content, its outer white space gone up to the first and from the last media part
    const auto content = [&](const Msg& m) -> bool {
        const size_t begin = segs.size();
        for (uint32_t p = m.parts_begin; p < m.parts_end; ++p) {
            const Part& part = s.parts[p];
            if (part.kind == PartKind::text) data(part.text);
            else media(part, m);
        }
        for (size_t k = begin; k < segs.size(); ++k) {
            if (segs[k].special) break;
            const std::string_view t = py::lstrip({segs[k].p, segs[k].n});
            segs[k].p = t.data();
            segs[k].n = static_cast<uint32_t>(t.size());
            if (!t.empty()) break;
        }
        for (size_t k = segs.size(); k > begin; --k) {
            Seg& g = segs[k - 1];
            if (g.n == 0) continue;
            if (g.special) break;
            const std::string_view t = py::rstrip({g.p, g.n});
            g.n = static_cast<uint32_t>(t.size());
            if (!t.empty()) break;
        }
        for (size_t k = begin; k < segs.size(); ++k)
            if (segs[k].n) return true;
        return false;
    };

    const std::vector<Msg>& msgs = s.msgs;
    const bool lead_system = !msgs.empty() && msgs[0].role == Role::system;
    const Fixed effort = out.effort == Effort::low ? kFnLow : out.effort == Effort::xhigh ? kFnXhigh : kNone;
    open_turn(kServerTurn, Role::system);
    if (!out.tools.empty()) {
        fixed(kSysHead);
        if (effort != kNone) {
            fixed(effort);
            fixed(kNlNl);
        }
        fixed(kFnToolsHead);
        for (const ToolSpec& t : out.tools) {
            const Value* inner = t.function.find("function");
            const json::Member wrap[2] = {{"type", Value::string("function")},
                                          {"function", inner ? *inner : t.function}};
            const bool as_is = inner && t.function["type"].as_string() == "function";
            s.tmp.clear();
            json::dump(as_is ? t.function : Value::object(wrap), s.tmp, {.ensure_ascii = false});
            fixed(kNl);
            data(s.arena.copy(s.tmp));
        }
        fixed(kFnToolsTail);
        if (lead_system) {
            const size_t at = segs.size();
            fixed(kNlNl);
            if (!content(msgs[0])) segs.resize(at);
        }
        fixed(kImEndNl);
    } else {
        const size_t at = segs.size();
        fixed(kSysHead);
        if (effort != kNone) fixed(effort);
        const size_t sep = segs.size();
        if (effort != kNone) fixed(kNlNl);
        const bool has = lead_system && content(msgs[0]);
        if (!has) segs.resize(sep);
        if (has || effort != kNone) fixed(kImEndNl);
        else segs.resize(at);
    }

    ptrdiff_t last_user = -1;
    for (size_t i = 0; i < msgs.size(); ++i)
        if (msgs[i].role == Role::user) last_user = static_cast<ptrdiff_t>(i);
    for (size_t i = lead_system ? 1 : 0; i < msgs.size(); ++i) {
        const Msg& m = msgs[i];
        open_turn(m.source, m.role);
        if (m.role == Role::tool) {
            if (i > 0 && msgs[i - 1].role != Role::tool) fixed(kFnUserBare);
            fixed(kFnRespOpen);
            content(m);
            fixed(kFnRespClose);
            if (i + 1 == msgs.size() || msgs[i + 1].role != Role::tool) fixed(kImEndNl);
            continue;
        }
        fixed(kHeadOf[static_cast<int>(m.role)]);
        if (m.role != Role::assistant) {
            content(m);
            fixed(kImEndNl);
            continue;
        }
        if (out.preserve_thinking || static_cast<ptrdiff_t>(i) > last_user) {
            const std::string_view r = py::strip(m.reasoning);
            if (r.empty()) fixed(kFnThinkEmpty);   // one segment: its "\n\n" is one token in the template's text
            else {
                fixed(kFnThinkOpen);
                data(r);
                fixed(kFnThinkClose);
            }
        }
        const bool has = content(m);
        for (uint32_t c = m.calls_begin; c < m.calls_end; ++c) {
            if (c > m.calls_begin) fixed(kNl);
            else if (has) fixed(kNlNl);
            fixed(kCallOpen);
            data(s.calls[c].body);
            fixed(kCallClose);
        }
        fixed(kImEndNl);
    }
    if (eo.add_generation_prompt) {
        out.turns.push_back({kGenerationPrompt, Role::assistant, 0, 0});
        turn = static_cast<int32_t>(out.turns.size()) - 1;
        fixed(kAsstHead);
        fixed(out.effort == Effort::off ? kFnThinkEmpty : kFnThinkOpen);
    }
}

// The segments of encoding_qwen4.py's Qwen4ChatEncoder.encode, in order; empty ones are left out.
void Encoder::Impl::render(Prompt& out, const EncodeOptions& eo) const {
    Prompt::Scratch& s = *out.scratch;
    std::vector<Seg>& segs = s.segs;
    int32_t turn = -1;
    const auto fixed = [&](Fixed f) {
        segs.push_back({kFixed[f].text.data(), static_cast<uint32_t>(kFixed[f].text.size()), f, kFixed[f].special,
                        turn, -1});
    };
    const auto data = [&](std::string_view t) {
        if (!t.empty()) segs.push_back({t.data(), static_cast<uint32_t>(t.size()), kNone, false, turn, -1});
    };
    const auto begin_turn = [&](int32_t message, Role role) {
        out.turns.push_back({message, role, 0, 0});
        turn = static_cast<int32_t>(out.turns.size()) - 1;
        fixed(kHeadOf[static_cast<int>(role)]);
    };
    if constexpr (kFlashNextFormat) return render_flash_next(out, eo);
    const auto media = [&](const Part& p, const Msg& m) {
        fixed(p.kind == PartKind::image ? kImage : kVideo);
        segs.back().media = static_cast<int32_t>(out.media.size());
        out.media.push_back({p.kind == PartKind::image ? MediaKind::image : MediaKind::video,
                             static_cast<uint32_t>(m.source), p.index, 0, *p.value});
    };

    begin_turn(kServerTurn, Role::system);
    fixed(static_cast<Fixed>(kEffortOff + static_cast<int>(out.effort)));
    if (!out.tools.empty()) {
        fixed(kNlNl);
        fixed(kToolsHead);
        for (const ToolSpec& t : out.tools) {
            // encoding_qwen4._normalize_tools on the function object Basalt hands it: one that is itself
            // {"type": "function", "function": ...} is shown as it is, one with a "function" member shows that
            // member, any other is wrapped
            const Value* inner = t.function.find("function");
            const json::Member wrap[2] = {{"type", Value::string("function")},
                                          {"function", inner ? *inner : t.function}};
            const bool as_is = inner && t.function["type"].as_string() == "function";
            s.tmp.clear();
            json::dump(as_is ? t.function : Value::object(wrap), s.tmp, {.ensure_ascii = false});
            data(s.arena.copy(s.tmp));
            fixed(kNl);
        }
        fixed(kToolsTail);
        fixed(kCallOpen);
        fixed(kCallExample);
        fixed(kCallClose);
    }
    fixed(kImEndNl);

    for (const Msg& m : s.msgs) {
        begin_turn(m.source, m.role);
        if (m.role != Role::assistant) {
            for (uint32_t p = m.parts_begin; p < m.parts_end; ++p) {
                const Part& part = s.parts[p];
                if (part.kind == PartKind::text) data(part.text);
                else media(part, m);
            }
            fixed(m.role == Role::tool ? kNlImEndNl : kImEndNl);
            continue;
        }
        fixed(kThinkOpen);
        data(py::strip(m.reasoning));
        fixed(kThinkClose);
        // the content's outer white space goes, up to the first and from the last media part
        const size_t content_begin = segs.size();
        for (uint32_t p = m.parts_begin; p < m.parts_end; ++p) {
            const Part& part = s.parts[p];
            if (part.kind == PartKind::text) data(part.text);
            else media(part, m);
        }
        for (size_t k = content_begin; k < segs.size(); ++k) {
            if (segs[k].special) break;
            const std::string_view t = py::lstrip({segs[k].p, segs[k].n});
            segs[k].p = t.data();
            segs[k].n = static_cast<uint32_t>(t.size());
            if (!t.empty()) break;
        }
        for (size_t k = segs.size(); k > content_begin; --k) {
            Seg& g = segs[k - 1];
            if (g.n == 0) continue;
            if (g.special) break;
            const std::string_view t = py::rstrip({g.p, g.n});
            g.n = static_cast<uint32_t>(t.size());
            if (!t.empty()) break;
        }
        for (uint32_t c = m.calls_begin; c < m.calls_end; ++c) {
            fixed(kCallOpen);
            data(s.calls[c].body);
            fixed(kCallClose);
        }
        fixed(kImEnd);
        fixed(kNl);
    }
    if (eo.add_generation_prompt) {
        out.turns.push_back({kGenerationPrompt, Role::assistant, 0, 0});
        turn = static_cast<int32_t>(out.turns.size()) - 1;
        fixed(kAsstHead);
        fixed(kThinkOpen);
        if (out.effort == Effort::off) fixed(kThinkClose);
    }
}

void Encoder::Impl::tokenize(Prompt& out, const EncodeOptions& eo) const {
    const Prompt::Scratch& s = *out.scratch;
    size_t text_bytes = 0;
    for (const Seg& g : s.segs) text_bytes += g.n;
    if (eo.want_text) out.text.reserve(text_bytes);
    uint32_t at = 0;
    for (const Seg& g : s.segs) {
        if (g.n == 0) continue;   // emptied by the strip of an earlier reply's content
        const std::string_view t(g.p, g.n);
        const uint32_t begin = static_cast<uint32_t>(out.ids.size());
        if (g.fixed != kNone) {
            const std::vector<TokenId>& f = fixed_ids[g.fixed];
            out.ids.insert(out.ids.end(), f.begin(), f.end());
        } else if (t.size() < opt.cache_min_bytes) {
            tok.encode(t, out.ids);
        } else {
            const uint64_t h = hash64(t.data(), t.size());
            if (cache.lookup(h, t, out.ids)) {
                out.cached_bytes += g.n;
            } else {
                tok.encode(t, out.ids);
                cache.insert(h, t, std::span<const TokenId>(out.ids).subspan(begin));
            }
        }
        const uint32_t end = static_cast<uint32_t>(out.ids.size());
        out.segments.push_back({begin, end, at, at + g.n, g.special});
        at += g.n;
        if (eo.want_text) out.text.append(t);
        Turn& turn = out.turns[static_cast<size_t>(g.turn)];
        if (turn.token_end == 0) turn.token_begin = begin;
        turn.token_end = end;
        if (g.media >= 0) out.media[static_cast<size_t>(g.media)].token = begin + 1;   // the pad
    }
}

bool Encoder::encode(const json::Value& request, Prompt& out, std::string* error, const EncodeOptions& eo) const {
    if (!out.scratch) out.scratch = std::make_unique<Prompt::Scratch>();
    Prompt::Scratch& s = *out.scratch;
    s.arena.reset();
    s.msgs.clear();
    s.parts.clear();
    s.calls.clear();
    s.segs.clear();
    out.ids.clear();
    out.turns.clear();
    out.segments.clear();
    out.media.clear();
    out.tools.clear();
    out.text.clear();
    out.effort = impl_->opt.default_effort;
    out.preserve_thinking = true;
    out.tool_choice = ToolChoice::automatic;
    out.forced_tool = {};
    out.cached_bytes = 0;
    std::string dummy;
    if (!impl_->read_request(request, out, error ? error : &dummy)) return false;
    impl_->render(out, eo);
    impl_->tokenize(out, eo);
    return true;
}

}  // namespace fp4::chat
