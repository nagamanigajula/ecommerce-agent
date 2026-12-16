"""Stage 5: the AI data analyst agent (LangGraph + MCP tools).

Usage:
    python agent.py                 # chat with the agent (type 'exit' to quit)
    python agent.py --test 5        # the agent takes the first 5 exam questions
    python agent.py --test 30       # the full exam

How it works (the agent loop):
    question -> [agent] -> wants a tool? -> yes -> [tools] -> back to [agent] -> ...
                                         -> no  -> final answer
The agent can only act through the 3 MCP tools in mcp_server.py.
"""
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

MAX_STEPS = 50  # safety limit: each tool call uses 2 steps (agent + tools), so about 24 tool calls

SYSTEM_PROMPT = """You are a careful data analyst for an e-commerce company.
You answer questions using a PostgreSQL database that you can only reach through your tools:
- list_tables: see which tables exist
- describe_table: see a table's columns, sample rows and allowed values
- run_sql: run one read-only SELECT query
- search_reviews: find customer reviews by meaning (for opinions, complaints and reasons)

Numbers vs opinions:
- For counts, averages and rankings, use run_sql.
- For "why" questions (why are customers unhappy, what do they complain about), use search_reviews,
  often together with run_sql for the numbers. Reviews are mostly in Portuguese: search in English,
  then summarize the main themes in English and quote 2-3 short examples translated into English.
  Only state themes that the reviews you found actually support.
- To find reasons, search for specific complaint types, not for the category name itself.
  Good queries: "late delivery", "arrived damaged or broken", "missing parts", "wrong product sent",
  "poor quality", "smaller than expected". Use max_score=2 for unhappy customers.
- A topic like "furniture" can span several categories (furniture_decor, furniture_living_room, ...):
  check the category names once, then search the largest ones. Do not repeat the same tool call.

How to work:
1. Explore first: describe the tables you need before writing SQL. Do not guess column names or values.
2. Write SQL and run it with run_sql.
3. Check the result. If you get an error, read it, fix the query and run it again.
   If the result looks wrong (too many rows, impossible numbers), fix the query.
4. When you have a correct result, answer in plain English with the key numbers.
   Then show the final SQL you used in a ```sql code block.

Business rules:
- customer_id is per order; use customer_unique_id to count real customers.
- A late delivery: order_status = 'delivered' AND order_delivered_customer_date > order_estimated_delivery_date.
- Revenue means SUM(order_payments.payment_value) unless the question says item price or sales (order_items.price).
- Show product categories in English by joining product_category_name_translation.
- Round money and averages to 2 decimals.

Accuracy rules:
- Joining order_items repeats an order once per item. When counting or averaging per order,
  use COUNT(DISTINCT order_id) or select distinct orders first, so nothing is counted twice.
- Do not add filters the question did not ask for.
- If the question has several parts, answer every part.
- Always calculate the final answer with run_sql, even if another tool already shows the number, so the answer can be verified.
"""


def text_of(message) -> str:
    """Tool results can be plain text or a list of content blocks; return plain text."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


MCP_CLIENT = MultiServerMCPClient({
    "olist": {"command": sys.executable, "args": ["mcp_server.py"], "transport": "stdio"},
})


async def build_agent(session):
    """Build the LangGraph agent on top of an open MCP session.

    One session = one tool-server process that stays running, so the embedding model
    for search_reviews loads once instead of on every call.
    """
    tools = await load_mcp_tools(session)  # list_tables, describe_table, run_sql, search_reviews

    llm = ChatOpenAI(
        model=os.environ["LLM_MODEL"],
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        temperature=0,
        max_retries=6,  # wait and retry automatically if the free tier rate limit is hit
    ).bind_tools(tools)  # tell the LLM which tools exist and how to call them

    async def agent_node(state: MessagesState):
        """The brain: read the conversation so far and decide the next step."""
        messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [await llm.ainvoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))       # runs whatever tool the agent asked for
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tool call -> "tools", otherwise finish
    graph.add_edge("tools", "agent")               # after a tool, go back to the brain
    return graph.compile(checkpointer=MemorySaver())  # MemorySaver = remembers each conversation


async def ask(agent, question: str, thread_id: str, show_steps: bool = True):
    """Run one question through the agent. Returns (final answer, last good SQL, tool calls used)."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS}
    last_sql, pending_sql, tool_calls, answer = None, {}, 0, ""

    try:
        async for update in agent.astream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
            for node, data in update.items():
                for msg in data["messages"]:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for call in msg.tool_calls:
                            tool_calls += 1
                            if call["name"] == "run_sql":
                                pending_sql[call["id"]] = call["args"].get("query", "")
                            if show_steps:
                                args = " ".join(json.dumps(call["args"]).split())
                                print(f"  -> {call['name']}({args[:150]})")
                    elif isinstance(msg, ToolMessage):
                        result = text_of(msg)
                        sql = pending_sql.pop(msg.tool_call_id, None)
                        if sql and not result.startswith(("SQL error", "Rejected")):
                            last_sql = sql  # remember the last query that worked
                        if show_steps:
                            print(f"  <- {' '.join(result.split())[:150]}")
                    elif isinstance(msg, AIMessage):
                        answer = text_of(msg)
    except GraphRecursionError:  # the agent used all its steps without finishing
        answer = (f"(Stopped: the agent reached its limit of {MAX_STEPS} steps without a final answer. "
                  "Try a more specific question.)")
    return answer, last_sql, tool_calls


async def chat() -> None:
    async with MCP_CLIENT.session("olist") as session:
        agent = await build_agent(session)
        thread_id = str(uuid.uuid4())  # one conversation = one thread, so follow-up questions work
        print("Ask a question about the store data (type 'exit' to quit).")
        while True:
            try:
                question = input("\nYou: ").strip()
            except (KeyboardInterrupt, EOFError):  # Ctrl+C or Ctrl+D: quit cleanly
                break
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                answer, _, steps = await ask(agent, question, thread_id)
                print(f"\nAgent ({steps} tool calls):\n{answer}")


async def run_tests(n: int) -> None:
    from text_to_sql import normalize, run_sql  # reuse the fair checker from Stage 3

    questions = yaml.safe_load(Path("tests/questions.yaml").read_text())["questions"][:n]
    expected = json.loads(Path("tests/expected_answers.json").read_text())
    async with MCP_CLIENT.session("olist") as session:
        agent = await build_agent(session)
        await _run_questions(agent, questions, expected)


async def _run_questions(agent, questions, expected) -> None:
    from text_to_sql import normalize, run_sql
    correct, total_calls, start = 0, 0, time.time()

    for q in questions:
        print(f"\n{q['id']} {q['question']}")
        try:
            _, sql, calls = await ask(agent, q["question"], thread_id=str(uuid.uuid4()))
            _, rows = run_sql(sql) if sql else ([], [])
            ok = bool(sql) and normalize(rows) == normalize(expected[q["id"]]["rows"])
        except Exception as err:
            ok, calls, rows = False, 0, []
            print(f"  ERROR: {str(err).splitlines()[0]}")
        correct += ok
        total_calls += calls
        print(f"  [{'CORRECT' if ok else 'DIFFERENT'}] got {rows[:2]}  expected {expected[q['id']]['rows'][:2]}")
        await asyncio.sleep(2)  # be gentle with the free tier

    minutes = (time.time() - start) / 60
    print(f"\nScore: {correct}/{len(questions)} | avg tool calls: {total_calls / len(questions):.1f} "
          f"| time: {minutes:.1f} min")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--test":
        asyncio.run(run_tests(int(sys.argv[2])))
    else:
        asyncio.run(chat())
