"""Stage 4: MCP tool server for the Olist database.

It gives an AI agent exactly three tools:
    list_tables     - what tables exist and how many rows each has
    describe_table  - columns, types, sample rows and allowed values of one table
    run_sql         - run ONE read-only SELECT query (max 50 rows, 15-second limit)

Run it directly to check it starts (it waits silently for a client; Ctrl+C to stop):
    python mcp_server.py
Normally it is started by a client, e.g. test_tools.py or the agent in Stage 5.
"""
import os
import re

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from sqlalchemy import create_engine, text

load_dotenv()
engine = create_engine(os.environ["DATABASE_URL"])
mcp = FastMCP("olist-database")

MAX_ROWS = 50
DISTINCT_LIMIT = 20  # show allowed values for text columns with at most this many distinct values


def _table_names() -> list[str]:
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name"
        ))
        return [r[0] for r in rows]


def _fmt(value) -> str:
    return "NULL" if value is None else str(value)


@mcp.tool()
def list_tables() -> str:
    """List every table in the database with its number of rows. Call this first to see what data exists."""
    lines = []
    with engine.connect() as conn:
        for name in _table_names():
            count = conn.execute(text(f'SELECT COUNT(*) FROM "{name}"')).scalar()
            lines.append(f"{name}: {count:,} rows")
    return "\n".join(lines)


@mcp.tool()
def describe_table(table_name: str) -> str:
    """Show the columns and data types of one table, 3 sample rows, and the allowed values of
    text columns that have only a few distinct values (for example order_status)."""
    if table_name not in _table_names():  # only real table names are accepted (prevents SQL injection)
        return f"Unknown table '{table_name}'. Call list_tables to see valid names."

    with engine.connect() as conn:
        columns = conn.execute(text(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = :t ORDER BY ordinal_position"
        ), {"t": table_name}).fetchall()

        out = [f"Table {table_name}", "Columns:"]
        out += [f"  - {col} ({dtype})" for col, dtype in columns]

        sample = conn.execute(text(f'SELECT * FROM "{table_name}" LIMIT 3'))
        out.append("Sample rows:")
        out.append("  " + " | ".join(sample.keys()))
        out += ["  " + " | ".join(_fmt(v) for v in row) for row in sample]

        for col, dtype in columns:
            if dtype != "text":
                continue
            n = conn.execute(text(f'SELECT COUNT(DISTINCT "{col}") FROM "{table_name}"')).scalar()
            if n <= DISTINCT_LIMIT:
                values = conn.execute(text(
                    f'SELECT DISTINCT "{col}" FROM "{table_name}" ORDER BY 1'
                )).scalars().all()
                out.append(f"Allowed values of {col}: {', '.join(_fmt(v) for v in values)}")
    return "\n".join(out)


@mcp.tool()
def run_sql(query: str) -> str:
    """Run ONE read-only PostgreSQL SELECT (or WITH ... SELECT) query and return up to 50 rows.
    If the query fails, the database error is returned so you can fix the query and try again."""
    sql = query.strip().rstrip(";").strip()
    if ";" in sql:
        return "Rejected: send only one SQL statement."
    if not re.match(r"^(select|with)\b", sql, re.IGNORECASE):
        return "Rejected: only SELECT queries are allowed."

    try:
        with engine.connect() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))           # database refuses any change
            conn.execute(text("SET LOCAL statement_timeout = '15s'"))  # stop very slow queries
            result = conn.execute(text(sql))
            columns = list(result.keys())
            rows = result.fetchmany(MAX_ROWS + 1)
    except Exception as err:
        return f"SQL error: {str(err).splitlines()[0]}"

    truncated = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    out = [" | ".join(columns)]
    out += [" | ".join(_fmt(v) for v in row) for row in rows]
    out.append(f"({len(rows)} rows{', more rows were cut off' if truncated else ''})")
    return "\n".join(out)


if __name__ == "__main__":
    mcp.run()  # talks to the client over standard input/output (stdio)
