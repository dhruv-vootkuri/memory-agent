import os

from google import genai
from google.genai.chats import Chat
from google.genai import types

from tools import MEMORY_TOOLS, execute_memory_tool

MODEL_NAME = "gemini-2.0-flash"
MAX_ITERATIONS = 10

SYSTEM_PROMPT = """You are a helpful assistant with persistent memory across sessions.

Guidelines:
- At the start of a conversation, search memory for relevant context about the user.
- When the user shares preferences, facts about themselves, decisions, or other
  context worth remembering, save it with memory_save.
- When the user references something from a past interaction, search memory first.
- Do not save trivial or redundant information.
- Be natural about memory usage -- do not narrate every search or save operation
  to the user; just use what you find.
"""

_sessions: dict[str, Chat] = {}


def _get_client() -> genai.Client:
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set -- cannot call the Gemini API.")
    return genai.Client(api_key=api_key)


def _get_or_create_session(session_id: str):
    if session_id not in _sessions:
        client = _get_client()
        config = types.GenerateContentConfig(
            tools=[MEMORY_TOOLS],
            system_instruction=SYSTEM_PROMPT,
        )
        _sessions[session_id] = client.chats.create(model=MODEL_NAME, config=config)
    return _sessions[session_id]


def reset_session(session_id: str) -> None:
    _sessions.pop(session_id, None)


async def chat(user_id: str, user_message: str, session_id: str) -> str:
    session = _get_or_create_session(session_id)
    response = session.send_message(user_message)

    for _ in range(MAX_ITERATIONS):
        function_calls = response.function_calls
        if not function_calls:
            return response.text or ""

        response_parts = []
        for call in function_calls:
            args = dict(call.args or {})
            result_text = await execute_memory_tool(call.name, args, user_id)
            response_parts.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result_text},
                )
            )

        response = session.send_message(response_parts)

    return "I'm having trouble completing that request right now -- could you rephrase it?"
