"""Run every reference SQL in tests/questions.yaml and save the correct answers.

Usage:
    python make_answers.py

Output:
    tests/expected_answers.json  - the answer key the agent will be graded against later
    A short summary printed for each question so you can sanity-check the results.
"""
import json
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

QUESTIONS_FILE = Path("tests/questions.yaml")
ANSWERS_FILE = Path("tests/expected_answers.json")


def main() -> None:
    engine = create_engine(os.environ["DATABASE_URL"])
    questions = yaml.safe_load(QUESTIONS_FILE.read_text())["questions"]

    answers, failed = {}, []
    with engine.connect() as conn:
        for q in questions:
            try:
                result = conn.execute(text(q["sql"]))
                columns = list(result.keys())
                rows = [list(r) for r in result.fetchall()]
                answers[q["id"]] = {
                    "level": q["level"],
                    "question": q["question"],
                    "columns": columns,
                    "rows": rows,
                }
                preview = rows[0] if rows else "(no rows)"
                print(f"[OK]   {q['id']} ({q['level']:<6}) {len(rows):>3} row(s)  first: {preview}")
            except Exception as err:  # keep going so one bad query does not stop the rest
                conn.rollback()
                failed.append(q["id"])
                print(f"[FAIL] {q['id']}: {str(err).splitlines()[0]}")

    ANSWERS_FILE.write_text(json.dumps(answers, indent=2, default=str))
    print(f"\nSaved {len(answers)} answers to {ANSWERS_FILE}")
    if failed:
        print(f"Failed: {', '.join(failed)}  (paste the errors to fix them)")


if __name__ == "__main__":
    main()
