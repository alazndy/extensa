#include "extensa/server/responses_protocol.hpp"

#include "extensa/core/json.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/tool_calling.hpp"

#include <cstdio>

namespace extensa::server {
namespace {

std::string quote(std::string_view s) {
    std::string out = "\"";
    for (const unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += static_cast<char>(c);
        }
    }
    out += '"';
    return out;
}

std::string str_field(const json::Value& obj, std::string_view key) {
    const auto* v = obj.get(key);
    return v && v->is_string() ? v->as_string() : std::string{};
}

void add(std::string& list, const std::string& item) {
    if (!list.empty()) list += ',';
    list += item;
}

std::string text_block(std::string_view text) {
    return "{\"type\":\"text\",\"text\":" + quote(text) + "}";
}

// Message content (string or parts) as Anthropic content blocks.
bool content_blocks(const json::Value* content, std::string& blocks, std::string& err) {
    if (content && content->is_string()) {
        add(blocks, text_block(content->as_string()));
        return true;
    }
    if (!content || !content->is_array()) {
        err = "message content must be a string or an array";
        return false;
    }
    for (const auto& part : content->as_array()) {
        const std::string type = part.is_object() ? str_field(part, "type") : std::string{};
        if (type == "input_text" || type == "output_text" || type == "text") {
            add(blocks, text_block(str_field(part, "text")));
        } else if (type == "input_image") {
            const std::string url = str_field(part, "image_url");
            const size_t semi = url.find(";base64,");
            if (url.rfind("data:", 0) != 0 || semi == std::string::npos) {
                err = "input_image needs a data:...;base64 image_url";
                return false;
            }
            add(blocks, "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":" +
                            quote(url.substr(5, semi - 5)) + ",\"data\":" + quote(url.substr(semi + 8)) + "}}");
        } else {
            err = "unsupported content part: " + type;
            return false;
        }
    }
    return true;
}

std::string flat_name(const std::string& name_space, const std::string& name) {
    return name_space.empty() ? name : name_space + "__" + name;
}

bool add_tool(const json::Value& tool, const std::string& raw, const std::string& name_space,
              std::string& tools, ResponsesRequest& out, std::string& err) {
    const std::string name = str_field(tool, "name");
    if (name.empty()) {
        err = "function tool needs a name";
        return false;
    }
    std::string schema;
    if (!find_raw_member(raw, "parameters", schema) || schema.empty() || schema.front() != '{') {
        schema = "{\"type\":\"object\",\"properties\":{}}";
    }
    const std::string flat = flat_name(name_space, name);
    if (!name_space.empty()) out.namespaced[flat] = {name_space, name};
    add(tools, "{\"name\":" + quote(flat) + ",\"description\":" + quote(str_field(tool, "description")) +
                   ",\"input_schema\":" + schema + "}");
    return true;
}

}  // namespace

bool translate_responses_request(std::string_view body, uint32_t default_max_tokens,
                                 ResponsesRequest& out, std::string& err) {
    out = ResponsesRequest{};
    err.clear();
    auto fail = [&err](std::string msg) {
        err = std::move(msg);
        return false;
    };
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) return fail("invalid JSON body");
    const auto& root = parsed.value;

    for (const char* key : {"previous_response_id", "conversation"}) {
        if (const auto* v = root.get(key); v && !v->is_null()) {
            return fail(std::string(key) + " is not supported; send the full history in input");
        }
    }
    if (const auto* b = root.get("background"); b && b->is_bool() && b->as_bool()) {
        return fail("background is not supported");
    }
    if (const auto* t = root.get("text"); t && t->is_object()) {
        if (const auto* f = t->get("format"); f && f->is_object() && str_field(*f, "type") != "text") {
            return fail("text.format other than \"text\" is not supported");
        }
    }

    std::string system = str_field(root, "instructions");
    std::string messages;
    std::string role;
    std::string blocks;
    auto flush = [&] {
        if (!blocks.empty()) add(messages, "{\"role\":" + quote(role) + ",\"content\":[" + blocks + "]}");
        blocks.clear();
    };
    auto turn = [&](const char* next) {
        if (role != next) flush();
        role = next;
    };

    const auto* input = root.get("input");
    if (input && input->is_string()) {
        turn("user");
        add(blocks, text_block(input->as_string()));
    } else if (input && input->is_array()) {
        for (const auto& item : input->as_array()) {
            if (!item.is_object()) return fail("input items must be objects");
            std::string type = str_field(item, "type");
            if (type.empty()) type = "message";
            if (type == "reasoning") continue;
            if (type == "message") {
                const std::string from = str_field(item, "role");
                const auto* content = item.get("content");
                if (from == "system" || from == "developer") {
                    std::string text;
                    if (content && content->is_string()) {
                        text = content->as_string();
                    } else if (content && content->is_array()) {
                        for (const auto& part : content->as_array()) {
                            if (part.is_object()) text += str_field(part, "text");
                        }
                    }
                    if (!system.empty() && !text.empty()) system += "\n\n";
                    system += text;
                } else if (from == "user" || from == "assistant") {
                    turn(from == "user" ? "user" : "assistant");
                    if (!content_blocks(content, blocks, err)) return false;
                } else {
                    return fail("unsupported message role: " + from);
                }
            } else if (type == "function_call") {
                const std::string args = str_field(item, "arguments");
                const auto args_json = json::parse(args);
                if (!args_json.ok || !args_json.value.is_object()) {
                    return fail("function_call.arguments must be a JSON object string");
                }
                turn("assistant");
                add(blocks, "{\"type\":\"tool_use\",\"id\":" + quote(str_field(item, "call_id")) + ",\"name\":" +
                                quote(flat_name(str_field(item, "namespace"), str_field(item, "name"))) +
                                ",\"input\":" + args + "}");
            } else if (type == "function_call_output") {
                std::string text;
                const auto* output = item.get("output");
                if (output && output->is_string()) {
                    text = output->as_string();
                } else if (output && output->is_array()) {
                    for (const auto& part : output->as_array()) {
                        if (!part.is_object()) continue;
                        text += str_field(part, "type") == "input_image" ? "[image omitted]" : str_field(part, "text");
                    }
                }
                turn("user");
                add(blocks, "{\"type\":\"tool_result\",\"tool_use_id\":" + quote(str_field(item, "call_id")) +
                                ",\"content\":" + quote(text) + "}");
            } else {
                return fail("unsupported input item: " + type);
            }
        }
    }
    flush();
    if (messages.empty()) return fail("input must be a non-empty string or array");

    // Hosted tools (web_search and the like) have no local implementation, so they are not declared.
    std::string tools;
    if (const auto* list = root.get("tools"); list && list->is_array()) {
        std::vector<std::string> raw;
        if (!list->as_array().empty() &&
            (!raw_top_level_array(body, "tools", raw) || raw.size() != list->as_array().size())) {
            return fail("invalid tools array");
        }
        for (size_t i = 0; i < raw.size(); ++i) {
            const auto& tool = list->as_array()[i];
            if (!tool.is_object()) return fail("tools entries must be objects");
            const std::string type = str_field(tool, "type");
            if (type == "function") {
                if (!add_tool(tool, raw[i], "", tools, out, err)) return false;
            } else if (type == "namespace") {
                const auto* inner = tool.get("tools");
                std::vector<std::string> inner_raw;
                if (!inner || !inner->is_array() || !raw_top_level_array(raw[i], "tools", inner_raw) ||
                    inner_raw.size() != inner->as_array().size()) {
                    return fail("namespace tool needs a tools array");
                }
                for (size_t j = 0; j < inner_raw.size(); ++j) {
                    const auto& sub = inner->as_array()[j];
                    if (!sub.is_object() || str_field(sub, "type") != "function") continue;
                    if (!add_tool(sub, inner_raw[j], str_field(tool, "name"), tools, out, err)) return false;
                }
            }
        }
    }

    std::string result = "{\"messages\":[" + messages + "]";
    int64_t max_tokens = default_max_tokens;
    if (const auto* m = root.get("max_output_tokens"); m && m->is_int() && m->as_i64() > 0) max_tokens = m->as_i64();
    result += ",\"max_tokens\":" + std::to_string(max_tokens);
    if (!system.empty()) result += ",\"system\":" + quote(system);
    for (const char* key : {"model", "temperature", "top_p", "top_k", "stream"}) {
        std::string raw_value;
        if (find_raw_member(body, key, raw_value) && raw_value != "null") {
            result += std::string(",\"") + key + "\":" + raw_value;
        }
    }
    if (const auto* r = root.get("reasoning"); r && r->is_object()) {
        const std::string effort = str_field(*r, "effort");
        if (effort == "none") {
            result += ",\"thinking\":{\"type\":\"disabled\"}";
        } else if (!effort.empty()) {
            result += ",\"output_config\":{\"effort\":" + quote(effort) + "}";
        }
    }
    if (!tools.empty()) {
        result += ",\"tools\":[" + tools + "]";
        std::string choice = "\"type\":\"auto\"";
        if (const auto* c = root.get("tool_choice"); c && !c->is_null()) {
            if (c->is_string() && c->as_string() == "none") {
                choice = "\"type\":\"none\"";
            } else if (c->is_string() && c->as_string() == "required") {
                choice = "\"type\":\"any\"";
            } else if (c->is_object() && str_field(*c, "type") == "function") {
                choice = "\"type\":\"tool\",\"name\":" +
                         quote(flat_name(str_field(*c, "namespace"), str_field(*c, "name")));
            } else if (!c->is_string() || c->as_string() != "auto") {
                return fail("unsupported tool_choice");
            }
        }
        const auto* parallel = root.get("parallel_tool_calls");
        if (parallel && parallel->is_bool() && !parallel->as_bool()) choice += ",\"disable_parallel_tool_use\":true";
        result += ",\"tool_choice\":{" + choice + "}";
    }
    out.anthropic_body = result + "}";
    return true;
}

std::string responses_message_item(std::string_view id, std::string_view text) {
    return "{\"type\":\"message\",\"id\":" + quote(id) +
           ",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":" +
           quote(text) + ",\"annotations\":[]}]}";
}

std::string responses_function_call_item(std::string_view id, std::string_view call_id, std::string_view name,
                                         std::string_view name_space, std::string_view arguments) {
    std::string out = "{\"type\":\"function_call\",\"id\":" + quote(id) + ",\"status\":\"completed\",\"call_id\":" +
                      quote(call_id) + ",\"name\":" + quote(name);
    if (!name_space.empty()) out += ",\"namespace\":" + quote(name_space);
    return out + ",\"arguments\":" + quote(arguments) + "}";
}

std::string responses_object(std::string_view id, int64_t created, std::string_view model, std::string_view status,
                             const std::vector<std::string>& output_items, uint32_t input_tokens,
                             uint32_t output_tokens, uint32_t cached_tokens) {
    std::string items;
    for (const auto& item : output_items) add(items, item);
    std::string out = "{\"id\":" + quote(id) + ",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
                      ",\"model\":" + quote(model) + ",\"status\":" + quote(status) + ",\"output\":[" + items + "]";
    if (status == "incomplete") out += ",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}";
    return out + ",\"usage\":{\"input_tokens\":" + std::to_string(input_tokens) +
           ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) +
           "},\"output_tokens\":" + std::to_string(output_tokens) +
           ",\"output_tokens_details\":{\"reasoning_tokens\":0},\"total_tokens\":" +
           std::to_string(input_tokens + output_tokens) + "}}";
}

}  // namespace extensa::server
