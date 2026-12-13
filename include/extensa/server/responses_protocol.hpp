#pragma once
// OpenAI Responses API (/v1/responses) translation. Zero socket or engine dependencies.
// Requests are rewritten as Anthropic Messages bodies so both APIs share one validator.
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace extensa::server {

struct ResponsesRequest {
    std::string anthropic_body;
    // Flattened tool name the model sees -> (namespace, name) the client expects back.
    std::map<std::string, std::pair<std::string, std::string>> namespaced;
};

bool translate_responses_request(std::string_view body, uint32_t default_max_tokens,
                                 ResponsesRequest& out, std::string& err);

std::string responses_message_item(std::string_view id, std::string_view text);
std::string responses_function_call_item(std::string_view id, std::string_view call_id, std::string_view name,
                                         std::string_view name_space, std::string_view arguments);
std::string responses_object(std::string_view id, int64_t created, std::string_view model, std::string_view status,
                             const std::vector<std::string>& output_items, uint32_t input_tokens,
                             uint32_t output_tokens, uint32_t cached_tokens);

}  // namespace extensa::server
