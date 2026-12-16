"""Stage 6: try the search_reviews tool directly through MCP.

Usage:
    python test_search.py
"""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])

SEARCHES = [
    {"query": "product arrived late"},
    {"query": "item arrived broken or damaged", "max_score": 2},
    {"query": "very happy, great quality", "limit": 5},
    {"query": "wrong product was delivered", "category": "furniture_decor", "limit": 5},
]


async def main() -> None:
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for args in SEARCHES:
                result = await session.call_tool("search_reviews", args)
                print(f"\n===== search_reviews({args}) =====")
                print(result.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
