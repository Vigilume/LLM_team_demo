"""LangGraph ReAct agent using Qwen through Ollama's OpenAI-compatible API."""

import json
import os
import re
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from tools import build_tools

load_dotenv()

AGENT_VERBOSE = os.getenv("AGENT_VERBOSE", "true").lower() in {"1", "true", "yes", "on"}
AGENT_RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", "50"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "16384"))
AGENT_PROMPT = (
    Path(__file__).with_name("agent_prompt.md").read_text(encoding="utf-8").strip()
)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_KNOWN_TOOLS = {
    "summarize_events",
    "search_db",
    "retrieve_text",
    "retrieve_images",
    "summarize_text",
    "find_event_by_image",
    "reference_event_photos",
}


def _try_parse_raw_tool_call(text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract a raw JSON tool call if the model emitted it in content instead of tool_calls."""
    stripped = text.strip()
    if not stripped:
        return None, text

    tag_match = _TOOL_CALL_TAG_RE.search(stripped)
    candidate_json = tag_match.group(1) if tag_match else None
    remaining_text = _TOOL_CALL_TAG_RE.sub("", stripped).strip() if tag_match else ""

    if candidate_json is None:
        fence_match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL
        )
        if fence_match:
            candidate_json = fence_match.group(1)
            remaining_text = (
                stripped[: fence_match.start()] + stripped[fence_match.end() :]
            ).strip()
        elif stripped.startswith("{") and stripped.endswith("}"):
            candidate_json = stripped
        elif stripped.endswith("}"):
            brace_idx = stripped.find("{")
            while brace_idx != -1:
                sub = stripped[brace_idx:]
                if '"name"' in sub and ('"arguments"' in sub or '"parameters"' in sub):
                    try:
                        json.loads(sub)
                        candidate_json = sub
                        remaining_text = stripped[:brace_idx].strip()
                        break
                    except json.JSONDecodeError:
                        pass
                brace_idx = stripped.find("{", brace_idx + 1)

    if not candidate_json:
        return None, text

    try:
        parsed = json.loads(candidate_json)
    except json.JSONDecodeError:
        return None, text

    if not isinstance(parsed, dict):
        return None, text
    name = parsed.get("name")
    args = parsed.get("arguments")
    if args is None and isinstance(parsed.get("parameters"), dict):
        args = parsed["parameters"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None, text

    if isinstance(name, str) and name in _KNOWN_TOOLS and isinstance(args, dict):
        return (
            {
                "name": name,
                "args": args,
                "id": f"call_{uuid4().hex[:12]}",
                "type": "tool_call",
            },
            remaining_text,
        )
    return None, text


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI subclass that preserves Ollama reasoning and recovers raw JSON tool calls."""

    def _create_chat_result(
        self,
        response: dict | Any,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        response_dict = (
            response if isinstance(response, dict) else response.model_dump()
        )
        choices = response_dict.get("choices") or []
        for index, choice in enumerate(choices):
            if index >= len(result.generations):
                break
            gen_msg = result.generations[index].message
            msg_dict = choice.get("message") or {}
            reasoning = msg_dict.get("reasoning") or msg_dict.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                gen_msg.additional_kwargs["reasoning"] = reasoning

            if not getattr(gen_msg, "tool_calls", None):
                _, cleaned = _extract_reasoning_and_clean_content(gen_msg)
                recovered_call, leftover = _try_parse_raw_tool_call(cleaned)
                if recovered_call is not None:
                    gen_msg.tool_calls = [recovered_call]
                    gen_msg.content = leftover
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        gen_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if gen_chunk is None:
            return None
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                gen_chunk.message.additional_kwargs["reasoning"] = reasoning
        return gen_chunk


def _extract_reasoning_and_clean_content(item: Any) -> tuple[str, str]:
    raw_content = str(getattr(item, "content", "") or "")
    additional = getattr(item, "additional_kwargs", {}) or {}
    parts: list[str] = []

    kw_reasoning = additional.get("reasoning") or additional.get("reasoning_content")
    if isinstance(kw_reasoning, str) and kw_reasoning.strip():
        parts.append(kw_reasoning.strip())

    for match in _THINK_BLOCK_RE.findall(raw_content):
        if match.strip():
            parts.append(match.strip())

    cleaned_content = _THINK_BLOCK_RE.sub("", raw_content).strip()
    return "\n\n".join(parts), cleaned_content


llm = ReasoningChatOpenAI(
    model=os.getenv("OPENAI_LLM_MODEL", "qwen3.5:2b"),
    temperature=float(os.getenv("OPENAI_TEMPERATURE", "0")),
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=(
        os.getenv("OPENAI_LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "http://localhost:11434/v1"
    ),
    extra_body={"options": {"num_ctx": OLLAMA_NUM_CTX}},
    disable_streaming=True,
    verbose=AGENT_VERBOSE,
)
summary_llm = ChatOpenAI(
    model=os.getenv("OPENAI_SUMMARY_MODEL", "gemma3:1b"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=(
        os.getenv("OPENAI_LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "http://localhost:11434/v1"
    ),
    extra_body={"options": {"num_ctx": OLLAMA_NUM_CTX}},
    verbose=AGENT_VERBOSE,
)


def _build_agent(
    project_id: str,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
):
    return create_react_agent(
        llm,
        build_tools(
            llm,
            project_id=project_id,
            summary_llm=summary_llm,
            event_callback=event_callback,
        ),
        prompt=AGENT_PROMPT,
    )


def run_agent(
    message: str,
    project_id: str = "default",
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """Run the agent and print reasoning, tool calls, results, and final answer."""
    scoped_agent = _build_agent(project_id, event_callback=event_callback)
    final_content = ""
    retrieved_ids: list[str] = []
    photo_tool_called = False
    for update in scoped_agent.stream(
        {"messages": [{"role": "user", "content": message}]},
        config={"recursion_limit": AGENT_RECURSION_LIMIT},
        stream_mode="updates",
    ):
        for node_name, node_update in update.items():
            for item in node_update.get("messages", []):
                item_type = getattr(item, "type", "")
                tool_calls = getattr(item, "tool_calls", []) or []

                if item_type == "ai":
                    reasoning, cleaned_content = _extract_reasoning_and_clean_content(
                        item
                    )
                    if reasoning:
                        print(f"\n[reasoning: {node_name}] {reasoning}", flush=True)
                        if event_callback is not None:
                            event_callback(
                                {
                                    "type": "reasoning",
                                    "name": node_name,
                                    "content": reasoning,
                                }
                            )
                    if tool_calls and cleaned_content:
                        if event_callback is not None:
                            event_callback(
                                {
                                    "type": "reasoning",
                                    "name": node_name,
                                    "content": cleaned_content,
                                }
                            )

                for call in tool_calls:
                    if call.get("name") == "reference_event_photos":
                        photo_tool_called = True
                    print(
                        f"\n[tool call: {call.get('name')}] {call.get('args')}",
                        flush=True,
                    )
                    if event_callback is not None:
                        event_callback(
                            {
                                "type": "tool_call",
                                "name": call.get("name", "tool"),
                                "arguments": call.get("args", {}),
                            }
                        )
                if item_type == "tool":
                    print(f"[tool result: {item.name}] {item.content}", flush=True)
                    if item.name in {"search_db", "retrieve_text"}:
                        retrieved_ids.extend(
                            re.findall(r'"event_id":\s*"([^"]+)"', str(item.content))
                        )
                    if event_callback is not None:
                        event_callback(
                            {
                                "type": "tool_result",
                                "name": item.name,
                                "content": str(item.content),
                            }
                        )
                elif item_type == "ai" and not tool_calls:
                    _, final_content = _extract_reasoning_and_clean_content(item)
                    print(f"\n[assistant: {node_name}] {final_content}", flush=True)

    # The small model often skips reference_event_photos, so look the photos up
    # here in code: any retrieved event that has a stamped photo gets attached.
    if retrieved_ids and not photo_tool_called:
        ids = list(dict.fromkeys(retrieved_ids))[:10]
        photo_tool = next(
            (
                t
                for t in build_tools(
                    llm, project_id=project_id, summary_llm=summary_llm
                )
                if t.name == "reference_event_photos"
            ),
            None,
        )
        if photo_tool is not None:
            try:
                found = json.loads(photo_tool.invoke({"event_ids": ids}))
            except (json.JSONDecodeError, TypeError):
                found = []
            if isinstance(found, list) and found:
                photos_json = json.dumps(found[:3], ensure_ascii=False)
                print(f"[auto photo lookup] {photos_json}", flush=True)
                if event_callback is not None:
                    event_callback(
                        {
                            "type": "tool_call",
                            "name": "reference_event_photos",
                            "arguments": {"event_ids": ids},
                        }
                    )
                    event_callback(
                        {
                            "type": "tool_result",
                            "name": "reference_event_photos",
                            "content": photos_json,
                        }
                    )
    return final_content


if __name__ == "__main__":
    run_agent("Hello!")
