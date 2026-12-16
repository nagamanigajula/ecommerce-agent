"""Stage 6: turn customer reviews into embeddings and store them in pgvector.

Usage:
    python build_review_index.py

What it does:
    1. Reads every review that has written text (title + message) from order_reviews
    2. Turns each review into an embedding: 384 numbers that capture its MEANING
    3. Saves them in a new table, review_embeddings, with a vector(384) column

The model is multilingual: reviews are in Portuguese, but English questions still find them.
"""
import os
import time

import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text

load_dotenv()

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM = 384          # this model turns any text into 384 numbers
BATCH = 2000       # rows inserted per database round trip

engine = create_engine(os.environ["DATABASE_URL"])


def to_vector_literal(values) -> str:
    """pgvector accepts vectors written like '[0.12,-0.03,...]'."""
    return "[" + ",".join(f"{v:.6f}" for v in values) + "]"


def main() -> None:
    start = time.time()

    # 1. Read reviews that actually contain text
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT review_id, order_id, review_score,
                   CONCAT_WS(' - ', NULLIF(TRIM(review_comment_title), ''),
                                    NULLIF(TRIM(review_comment_message), '')) AS review_text
            FROM order_reviews
            WHERE COALESCE(TRIM(review_comment_message), '') <> ''
               OR COALESCE(TRIM(review_comment_title), '') <> ''
        """)).fetchall()
    print(f"Reviews with text: {len(rows):,}")

    # 2. Turn every review into an embedding (uses the GPU if one is visible)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device} ...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    texts = [r.review_text for r in rows]
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=True,
                              normalize_embeddings=True)  # length 1, so cosine similarity works well

    # 3. Store them in a new table
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text("DROP TABLE IF EXISTS review_embeddings"))
        conn.execute(text(f"""
            CREATE TABLE review_embeddings (
                id SERIAL PRIMARY KEY,
                review_id TEXT,
                order_id TEXT,
                review_score INT,
                review_text TEXT,
                embedding VECTOR({DIM})
            )
        """))
        insert = text("""
            INSERT INTO review_embeddings (review_id, order_id, review_score, review_text, embedding)
            VALUES (:review_id, :order_id, :score, :review_text, CAST(:embedding AS vector))
        """)
        for i in range(0, len(rows), BATCH):
            chunk = [
                {"review_id": r.review_id, "order_id": r.order_id, "score": int(r.review_score),
                 "review_text": r.review_text, "embedding": to_vector_literal(e)}
                for r, e in zip(rows[i:i + BATCH], embeddings[i:i + BATCH])
            ]
            conn.execute(insert, chunk)
            print(f"  saved {min(i + BATCH, len(rows)):,}/{len(rows):,}")
        conn.execute(text("CREATE INDEX ON review_embeddings (order_id)"))  # fast joins to orders

    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM review_embeddings")).scalar()
    print(f"\nDone: {count:,} reviews stored with {DIM}-number embeddings "
          f"in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
