"""Stage 3: ask an LLM to turn an English question into SQL, run it, and check it.

Usage:
    python text_to_sql.py "How many orders were placed in 2017?"   # ask one question
    python text_to_sql.py --test 10                                # try the first 10 exam questions

Settings come from .env:
    DATABASE_URL   postgresql+psycopg://ngajula@localhost:5433/olist
    LLM_BASE_URL   https://api.groq.com/openai/v1   (any OpenAI-compatible provider)
    LLM_API_KEY    your key
    LLM_MODEL      a model name from your provider's model list
"""
import json
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import create_engine, text

load_dotenv()

engine = create_engine(os.environ["DATABASE_URL"])
llm = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
MODEL = os.environ["LLM_MODEL"]


# ---------- 1. Describe the database so the LLM knows what exists ----------
def get_schema() -> str:
    """Return every table and its columns as plain text, e.g. orders(order_id text, ...)."""
    query = text("""
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public'
        ORDER BY table_name, ordinal_position
    """)
    tables: dict[str, list[str]] = {}
    with engine.connect() as conn:
        for table, column, dtype in conn.execute(query):
            tables.setdefault(table, []).append(f"{column} {dtype}")
    return "\n".join(f"{t}({', '.join(cols)})" for t, cols in tables.items())


# ---------- 2. The instructions we give the LLM ----------
BUSINESS_RULES = """
- customer_id is per order; use customer_unique_id to count real customers.
- A late delivery: order_status = 'delivered' AND order_delivered_customer_date > order_estimated_delivery_date.
- Revenue means SUM(order_payments.payment_value) unless the question says item price or sales (order_items.price).
- Show product categories in English by joining product_category_name_translation.
- Round money and averages to 2 decimals.
"""

SYSTEM_PROMPT = f"""You are an expert PostgreSQL data analyst for an e-commerce company.
Write ONE PostgreSQL SELECT query that answers the user's question.

Database schema:
{{schema}}

Business rules:
{BUSINESS_RULES}
Rules:
- Only write SELECT queries. Never modify data.
- Use only the tables and columns listed above.
- Return only the SQL inside a ```sql code block, with no explanation.
"""


def question_to_sql(question: str, schema: str) -> str:
    """Send the question to the LLM and pull the SQL out of its reply."""
    response = llm.chat.completions.create(
        model=MODEL,
        temperature=0,  # 0 = most predictable answers, best for SQL
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(schema=schema)},
            {"role": "user", "content": question},
        ],
    )
    reply = response.choices[0].message.content
    match = re.search(r"```sql\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else reply).strip()


# ---------- 3. Run the SQL safely ----------
def run_sql(sql: str) -> tuple[list[str], list[list]]:
    """Run a query in a READ ONLY transaction with a 15-second time limit."""
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))      # the database refuses any change
        conn.execute(text("SET LOCAL statement_timeout = '15s'"))  # stop very slow queries
        result = conn.execute(text(sql))
        return list(result.keys()), [list(r) for r in result.fetchmany(50)]


# ---------- 4. Compare with the answer key ----------
def normalize(rows: list[list]) -> list[tuple]:
    """Make results comparable so only real differences count.

    - numbers (and numbers saved as text, like '4.09') are rounded to 1 decimal
    - month dates: '2017-11-01', '2017-11-01 00:00:00' and '2017-11' all become '2017-11'
    - text: case, spaces and symbols are ignored ('On-time' equals 'on_time')
    - column order and row order are ignored
    """
    def norm(v):
        if v is None:
            return "none"
        if isinstance(v, (int, float, Decimal)):
            return f"{round(float(v), 1)}"
        s = str(v).strip()
        try:
            return f"{round(float(s), 1)}"
        except ValueError:
            pass
        month = re.match(r"^(\d{4}-\d{2})(-01)?([ T]00:00:00)?$", s)
        if month:
            return month.group(1)
        return re.sub(r"[^a-z0-9]", "", s.lower())
    return sorted(tuple(sorted(norm(v) for v in row)) for row in rows)


def run_tests(n: int) -> None:
    questions = yaml.safe_load(Path("tests/questions.yaml").read_text())["questions"][:n]
    expected = json.loads(Path("tests/expected_answers.json").read_text())
    schema = get_schema()
    correct = 0
    for q in questions:
        sql = question_to_sql(q["question"], schema)
        try:
            _, rows = run_sql(sql)
            ok = normalize(rows) == normalize(expected[q["id"]]["rows"])
            status = "CORRECT" if ok else "DIFFERENT"
        except Exception as err:
            ok, rows, status = False, [], f"ERROR: {str(err).splitlines()[0]}"
        correct += ok
        print(f"\n[{status}] {q['id']} {q['question']}")
        print(f"  SQL:      {' '.join(sql.split())[:200]}")
        print(f"  Got:      {rows[:3]}")
        print(f"  Expected: {expected[q['id']]['rows'][:3]}")
    print(f"\nScore: {correct}/{len(questions)} exactly matched")


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--test":
        run_tests(int(sys.argv[2]))
        return
    question = " ".join(sys.argv[1:]) or "How many orders are there in total?"
    sql = question_to_sql(question, get_schema())
    print(f"Question: {question}\n\nSQL:\n{sql}\n")
    columns, rows = run_sql(sql)
    print("Result:")
    print(columns)
    for row in rows[:10]:
        print(row)


if __name__ == "__main__":
    main()
