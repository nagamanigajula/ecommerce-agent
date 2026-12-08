"""Stage 4: test the MCP tool server like an AI agent would.

Usage:
    python test_tools.py

It starts mcp_server.py, asks which tools it offers, then calls each tool once.
"""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])


async def call(session: ClientSession, tool: str, args: dict) -> None:
    result = await session.call_tool(tool, args)
    print(f"\n===== {tool}({args}) =====")
    print(result.content[0].text)


async def main() -> None:
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()  # handshake: client and server agree how to talk

            tools = await session.list_tools()
            print("Tools offered by the server:")
            for tool in tools.tools:
                print(f"  - {tool.name}: {tool.description.splitlines()[0]}")

            await call(session, "list_tables", {})
            await call(session, "describe_table", {"table_name": "orders"})
            await call(session, "run_sql", {"query": "SELECT order_status, COUNT(*) FROM orders GROUP BY 1 ORDER BY 2 DESC"})
            # Safety checks: these must be refused or fail
            await call(session, "run_sql", {"query": "DELETE FROM orders"})
            await call(session, "run_sql", {"query": "SELECT 1; DROP TABLE orders"})
            await call(session, "describe_table", {"table_name": "users; DROP TABLE orders"})
            # Error check: the agent will see this message and can fix its query
            await call(session, "run_sql", {"query": "SELECT ROUND(AVG(price), 2) FROM order_items"})


if __name__ == "__main__":
    asyncio.run(main())
