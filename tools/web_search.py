"""Brave Search API wrapper exposed as an agent Tool."""
import os

import httpx

from tools import Tool

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
MAX_QUERY_LENGTH = 400
DEFAULT_RESULT_COUNT = 5
MAX_RESULT_COUNT = 10
REQUEST_TIMEOUT_SECONDS = 15.0


async def search(query: str, count: int = DEFAULT_RESULT_COUNT) -> str:
    query = query.strip()
    if not query:
        return "Error: query must not be empty."
    if len(query) > MAX_QUERY_LENGTH:
        return f"Error: query exceeds {MAX_QUERY_LENGTH} characters."
    count = max(1, min(count, MAX_RESULT_COUNT))

    api_key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    if not api_key:
        return "Error: BRAVE_SEARCH_API_KEY is not set in the environment."

    headers = {"Accept": "application/json", "X-Subscription-Token": api_key}
    params = {"q": query, "count": count}

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            response = await client.get(BRAVE_SEARCH_URL, headers=headers, params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        return f"Error: search API returned HTTP {exc.response.status_code}."
    except httpx.HTTPError as exc:
        return f"Error: search request failed ({exc})."

    results = payload.get("web", {}).get("results", [])
    if not results:
        return f"No results found for query: {query!r}"

    lines = [f"Search results for {query!r}:"]
    for i, item in enumerate(results[:count], start=1):
        title = item.get("title", "untitled")
        url = item.get("url", "")
        snippet = item.get("description", "")
        lines.append(f"{i}. {title}\n   URL: {url}\n   {snippet}")
    return "\n".join(lines)


web_search_tool = Tool(
    name="web_search",
    description=(
        "Search the web for current information using Brave Search. "
        "Returns titles, URLs, and snippets for the top results."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
            "count": {
                "type": "integer",
                "description": f"Number of results to return (1-{MAX_RESULT_COUNT}, default {DEFAULT_RESULT_COUNT}).",
            },
        },
        "required": ["query"],
    },
    func=search,
)


if __name__ == "__main__":
    import asyncio

    print(asyncio.run(search("anthropic claude api")))
