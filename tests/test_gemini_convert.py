import pytest

pytest.importorskip("google.genai")

from swe_agent.llm.base import Message, ToolCall
from swe_agent.llm.gemini import GeminiClient, _to_gemini_schema


def test_schema_types_uppercased():
    s = _to_gemini_schema({"type": "object", "properties": {"type": {"type": "string"}}, "required": ["type"]})
    assert s["type"] == "OBJECT" and s["properties"]["type"]["type"] == "STRING"
    assert s["required"] == ["type"]


def test_contents_merge_tool_results():
    c = GeminiClient(api_key="dummy", model="m")
    msgs = [
        Message(role="user", content="task"),
        Message(role="assistant", tool_calls=[ToolCall("a", {}), ToolCall("b", {})]),
        Message(role="tool", content="ra", tool_name="a"),
        Message(role="tool", content="rb", tool_name="b"),
    ]
    contents = c._to_contents(msgs)
    assert [x.role for x in contents] == ["user", "model", "user"]
    assert len(contents[1].parts) == 2 and len(contents[2].parts) == 2
