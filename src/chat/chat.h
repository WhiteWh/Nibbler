// chat.h - the Qwen4 chat format: from an OpenAI-style chat request (a parsed JSON tree) to the exact prompt token
// ids the model was trained on, segment by segment as the checkpoint's encoder cuts them. The reply side (reading
// what the model writes) is in parser.h. Interface, rules and measurements: src/chat/README.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"
#include "src/text/tokenizer.h"

namespace fp4::chat {

using text::TokenId;

// The thinking levels the model knows. Every other spelling a client sends is mapped onto these (README).
enum class Effort : uint8_t { off, low, high, xhigh };
std::string_view effort_name(Effort e) noexcept;

enum class Role : uint8_t { system, user, assistant, tool };

enum class ToolChoice : uint8_t { automatic, none, required, named };

// A tool the request offers: its name and its function object ({"name", "description", "parameters"}), a view into
// the request's tree. The output parser reads the parameter schemas from it.
struct ToolSpec {
    std::string_view name;
    json::Value function;
};

// One rendered turn. `message` is the index in the request's messages, or one of the two values below.
struct Turn {
    int32_t message = 0;
    Role role = Role::system;
    uint32_t token_begin = 0, token_end = 0;
};
inline constexpr int32_t kServerTurn = -1;        // the first system turn: effort sentence and tools
inline constexpr int32_t kGenerationPrompt = -2;  // the assistant header and <think> the prompt ends with

// One segment: tokenized on its own, so no token spans two segments. `special`: fixed text of the format, in which
// control-token text is a control token; otherwise text of the client, in which it is ordinary text.
struct Segment {
    uint32_t token_begin = 0, token_end = 0;
    uint32_t text_begin = 0, text_end = 0;   // bytes of Prompt::text (counted also when the text is not kept)
    bool special = false;
};

// An image or video part: its placeholder <|vision_start|><|image_pad|><|vision_end|> (or <|video_pad|>) is in the
// prompt; `token` is the index of the pad token, which the vision side widens to the picture's rows.
enum class MediaKind : uint8_t { image, video };
struct Media {
    MediaKind kind = MediaKind::image;
    uint32_t message = 0, part = 0;
    uint32_t token = 0;
    json::Value value;   // the content part as the client sent it
};

struct Prompt {
    Prompt();
    ~Prompt();
    Prompt(Prompt&&) noexcept;
    Prompt& operator=(Prompt&&) noexcept;

    std::vector<TokenId> ids;
    std::vector<Turn> turns;
    std::vector<Segment> segments;
    std::vector<Media> media;
    std::vector<ToolSpec> tools;        // the tools offered to the model (none with tool_choice "none")
    std::string text;                   // the prompt as text, if EncodeOptions::want_text
    Effort effort = Effort::high;
    bool thinking() const noexcept { return effort != Effort::off; }
    bool preserve_thinking = true;
    ToolChoice tool_choice = ToolChoice::automatic;
    std::string_view forced_tool;       // ToolChoice::named, or required with exactly one tool
    uint32_t cached_bytes = 0;          // bytes of client text whose ids came from the segment cache

    struct Scratch;                     // reused between calls: no allocation once warm
    std::unique_ptr<Scratch> scratch;
};

struct EncoderOptions {
#ifdef NIBBLER_MODEL_FLASH_NEXT
    Effort default_effort = Effort::xhigh;   // when a request says nothing about thinking (Flash-Next's template: xhigh)
#else
    Effort default_effort = Effort::high;   // when a request says nothing about thinking
#endif
    // System messages after the first message: false renders them as system turns (the checkpoint's encoder and
    // template), true as user turns (Basalt 0.7.1's front end).
    bool late_system_as_user = false;
    size_t cache_bytes = size_t{256} << 20;  // budget of the segment cache: text plus ids
    size_t cache_min_bytes = 256;            // shorter client segments are tokenized every time
};

struct EncodeOptions {
    bool want_text = false;             // fill Prompt::text (for /apply-template and tests)
    bool add_generation_prompt = true;  // end with "<|im_start|>assistant\n<think>" (+ "</think>" when off)
};

struct CacheStats {
    uint64_t hits = 0, misses = 0, entries = 0, bytes = 0, evictions = 0;
};

class Encoder {
public:
    // `tok` must outlive the encoder. Precomputes the ids of the fixed parts of the format.
    explicit Encoder(const text::Tokenizer& tok, const EncoderOptions& options = {});
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    // The prompt of a chat request (`request`: the root object of the body). False, with a sentence for the client
    // (an HTTP 400) in *error, if the request cannot be rendered. Views in `out` (tools, media) point into the
    // request's tree. Thread-safe: any number of threads may encode at once, each with its own Prompt.
    bool encode(const json::Value& request, Prompt& out, std::string* error, const EncodeOptions& options = {}) const;

    // The text that opens a call the server forces (tool_choice required or named): the parser must be fed its
    // tokens as if the model had written them. An empty name opens a call to any tool and ends at "<function", so the
    // model writes "=name>" itself: "=" and the name's start are one token for it ("=read"), and a prompt that ends
    // with a lone "=" pushed it to other tools (the call guard's finding, src/server README "Call guard").
    static std::string forced_opening(std::string_view name);

    CacheStats cache_stats() const;
    void clear_cache();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::chat
