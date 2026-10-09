"""LiteLLM SDK transport inside Inspect's model-call, retry and usage lifecycle."""
from __future__ import annotations

import os
import time
import copy

from inspect_ai.log._samples import set_active_model_event_call
from inspect_ai.model import GenerateConfig, ModelAPI, ModelCall, modelapi
from inspect_ai.model._openai import (chat_choices_from_openai, messages_to_openai,
                                      model_output_from_openai, openai_chat_tool_choice,
                                      openai_chat_tools, openai_completion_params)
from openai.types.chat import ChatCompletion

from agentexp.config import ConfigurationError
from agentexp.storage import redact

# Explicit mapping prevents Inspect-only settings being silently ignored by this
# provider. Provider-specific options use extra_body and LiteLLM validates them.
GENERATION_FIELDS = {"max_tokens", "temperature", "top_p", "top_k", "frequency_penalty",
                     "presence_penalty", "stop_seqs", "seed", "logit_bias", "num_choices",
                     "logprobs", "top_logprobs", "parallel_tool_calls", "reasoning_effort",
                     "response_schema", "extra_body", "cache", "max_retries", "timeout", "max_connections"}
RESERVED = {"model", "messages", "tools", "tool_choice", "stream", "stream_options", "n", "api_key", "api_base",
            "base_url", "timeout", "num_retries", "max_retries", "fallbacks", "context_window_fallback_dict",
            "drop_params", "allowed_openai_params", "additional_drop_params", "caching", "cache", "mock_response",
            "custom_llm_provider", "logger_fn", "success_callback", "failure_callback"}


def validate_generation(generation: dict) -> None:
    unknown = set(generation) - GENERATION_FIELDS
    reserved = set(generation.get("extra_body", {})) & RESERVED
    if unknown or reserved:
        raise ConfigurationError(f"Unsupported LiteLLM generation fields: {sorted(unknown)}; reserved extras: {sorted(reserved)}")
    extra = generation.get("extra_body", {})
    mapped = {"stop_seqs": "stop", "response_schema": "response_format"}
    overlap = {mapped.get(k, k) for k in generation if k != "extra_body"} & extra.keys()
    if overlap:
        raise ConfigurationError(f"Duplicate LiteLLM generation parameters: {sorted(overlap)}")


@modelapi(name="agentexp_litellm")
class LiteLLMAPI(ModelAPI):
    def __init__(self, model_name, base_url=None, api_key=None, config=GenerateConfig(), api_key_var=None, stream=False):
        super().__init__(model_name, base_url, api_key, [api_key_var] if api_key_var else [], config)
        self.api_key_var = api_key_var
        self.stream = stream

    async def generate(self, input, tools, tool_choice, config):
        import litellm

        values = config.model_dump(exclude_none=True)
        validate_generation(values)
        params = openai_completion_params(self.model_name, config, bool(tools))
        params.update(params.pop("extra_body", {}))
        if config.top_k is not None:
            params["top_k"] = config.top_k
        params["messages"] = await messages_to_openai(input)
        # Preserve provider extensions (e.g. Gemini thought signatures) through
        # Inspect's provider-neutral messages and across process recovery.
        for source, target in zip(input, params["messages"]):
            extensions = (source.metadata or {}).get("agentexp_litellm", {})
            if extensions.get("message"):
                target.update(copy.deepcopy(extensions["message"]))
            for tool in target.get("tool_calls", []):
                extra = extensions.get("tools", {}).get(tool["id"], {})
                tool.update(copy.deepcopy(extra.get("call", {})))
                tool["function"].update(copy.deepcopy(extra.get("function", {})))
        if tools:
            params["tools"] = openai_chat_tools(tools)
            params["tool_choice"] = openai_chat_tool_choice(tool_choice)
        params.update(stream=self.stream, num_retries=0, drop_params=False, caching=False, timeout=config.timeout)
        if self.stream:
            params["stream_options"] = {"include_usage": True}
        if self.base_url:
            params["base_url"] = self.base_url
        secret = self.api_key or (os.environ.get(self.api_key_var) if self.api_key_var else None)
        call = ModelCall.create(redact(params, [secret]), None)
        set_active_model_event_call(call)
        started = time.monotonic()
        chunks = []
        usage_kind = "sdk_reported"
        try:
            response = await litellm.acompletion(**params, **({"api_key": secret} if secret else {}))
            if self.stream:
                try:
                    async for chunk in response:
                        chunks.append(chunk)
                finally:
                    await response.aclose()
                # LiteLLM's final stream chunk can contain locally estimated
                # tokens. Inspect its retained provider chunks before accepting
                # these as reported usage (validated against the pinned SDK).
                if not any(getattr(c, "usage", None) is not None for c in response.chunks):
                    usage_kind = "estimated"
                response = litellm.stream_chunk_builder(chunks, messages=params["messages"])
            raw = response.model_dump(mode="json", exclude_none=True)
            # This is LiteLLM's normalized response, not the provider's wire JSON.
            raw["_agentexp_usage_source"] = "litellm_normalized"
            raw["_agentexp_usage_kind"] = usage_kind
            if chunks:
                raw["_agentexp_chunks"] = [c.model_dump(mode="json", exclude_none=True) for c in chunks]
            call.set_response(redact(raw, [secret]), time.monotonic() - started)
            completion = ChatCompletion.model_validate(raw)
            output = model_output_from_openai(completion, chat_choices_from_openai(completion, tools))
            for choice, original in zip(output.choices, sorted(raw["choices"], key=lambda c: c["index"])):
                message = original["message"]
                extensions = {"message": {k: message[k] for k in ("provider_specific_fields",) if k in message}, "tools": {}}
                for tool in message.get("tool_calls", []):
                    call_fields = {k: v for k, v in tool.items() if k not in {"id", "type", "function", "index"}}
                    function_fields = {k: v for k, v in tool["function"].items() if k not in {"name", "arguments"}}
                    if call_fields or function_fields:
                        extensions["tools"][tool["id"]] = {"call": call_fields, "function": function_fields}
                if extensions["message"] or extensions["tools"]:
                    choice.message.metadata = {"agentexp_litellm": redact(extensions, [secret])}
            return output, call
        except Exception as exc:
            call.set_error(redact({"error": str(exc), "type": type(exc).__name__,
                                   "_agentexp_chunks": [c.model_dump(mode="json", exclude_none=True) for c in chunks]}, [secret]),
                           time.monotonic() - started)
            return exc, call

    def should_retry(self, ex):
        import litellm
        return isinstance(ex, (litellm.RateLimitError, litellm.Timeout, litellm.APIConnectionError, litellm.InternalServerError))
