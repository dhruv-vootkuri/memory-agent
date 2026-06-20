from google.genai import types

import db
from embeddings import get_embedding

VALID_CATEGORIES = ["preference", "fact", "decision", "context", "general"]

MEMORY_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="memory_search",
            description=(
                "Search long-term memory for information relevant to the current "
                "conversation. Use this when the user references past conversations, "
                "asks about their own preferences, or when prior context would help "
                "you respond better."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="What to search for"),
                    "limit": types.Schema(
                        type=types.Type.INTEGER, description="Max number of memories to return"
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="memory_save",
            description=(
                "Save important information to long-term memory. Use this when the "
                "user shares preferences, facts about themselves, decisions, or other "
                "context worth remembering across sessions."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "content": types.Schema(type=types.Type.STRING, description="The information to remember"),
                    "category": types.Schema(
                        type=types.Type.STRING,
                        description="One of: preference, fact, decision, context, general",
                    ),
                },
                required=["content", "category"],
            ),
        ),
    ]
)


def _format_search_results(results: list[dict]) -> str:
    if not results:
        return "No relevant memories found."
    lines = []
    for r in results:
        lines.append(
            f"[Score: {r['hybrid_score']:.2f}] ({r['category']}) {r['content']} (saved: {r['created_at']})"
        )
    return "\n".join(lines)


async def execute_memory_tool(name: str, input_data: dict, user_id: str) -> str:
    if name == "memory_search":
        query = input_data["query"]
        limit = input_data.get("limit", 5)
        query_embedding = get_embedding(query)
        results = db.hybrid_search(user_id, query, query_embedding, limit=limit)
        return _format_search_results(results)

    elif name == "memory_save":
        content = input_data["content"]
        category = input_data.get("category", "general")
        if category not in VALID_CATEGORIES:
            category = "general"
        embedding = get_embedding(content)
        saved = db.save_memory(user_id, content, category, embedding)
        return f"Saved memory #{saved['id']} ({category}): {content}"

    return f"Error: unknown tool '{name}'"
