"""
Training script: H&M articles → sentence embeddings → top-20 similarity neighbours → SQLite.

Run:  cd train && pip install -r requirements.txt
      python embed.py [--limit 10000] [--output ../retailnova.db]
"""

import argparse
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_DIR = Path(__file__).parent.parent / "data"
DEFAULT_DB = Path(__file__).parent.parent / "retailnova.db"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_N = 20
BATCH_SIZE = 256  # encoding batch — tuned for M1 CPU


def load_and_filter(csv_path: Path, limit: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str)
    df = df.fillna("")

    # Keep fashion-relevant groups only (drop Baby/Children + Sport)
    keep_groups = {"Ladieswear", "Menswear", "Divided"}
    df = df[df["index_group_name"].isin(keep_groups)]
    df = df[df["detail_desc"].str.strip() != ""]

    print(f"After filter: {len(df):,} items across {df['index_group_name'].nunique()} groups")
    print(df["index_group_name"].value_counts().to_string())

    # Stratified sample — preserve the natural ratio between groups
    if limit and len(df) > limit:
        df = (
            df.groupby("index_group_name", group_keys=False)
            .apply(lambda g: g.sample(frac=limit / len(df), random_state=42))
            .reset_index(drop=True)
        )
        # Top up to exactly `limit` if rounding left us short
        if len(df) < limit:
            extras = df.sample(limit - len(df), random_state=1)
            df = pd.concat([df, extras]).drop_duplicates("article_id").reset_index(drop=True)
        df = df.iloc[:limit]

    print(f"\nSubset size: {len(df):,}")
    print(df["index_group_name"].value_counts().to_string())
    return df


def build_text(row: pd.Series) -> str:
    # Combine the most semantically useful fields into one sentence.
    # Format: "Product name. Type in Colour. Free-text description."
    # Richer = better embeddings. Colour matters for recommendations.
    name = row["prod_name"].strip()
    ptype = row["product_type_name"].strip()
    colour = row["colour_group_name"].strip()
    desc = row["detail_desc"].strip()
    garment = row["garment_group_name"].strip()
    return f"{name}. {garment}, {ptype} in {colour}. {desc}"


def encode(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    print(f"\nEncoding {len(texts):,} texts with {MODEL_NAME}…")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # unit vectors → cosine sim = dot product
    )
    return embeddings  # shape: (N, 384)


def compute_top_neighbours(embeddings: np.ndarray, top_n: int) -> list[list[tuple[int, float]]]:
    """
    For each item, find top_n most similar items (excluding itself).
    Processes in batches to avoid materialising the full N×N matrix in RAM.
    With 10k items at float32, each row-batch of 500 × 10k = 20M floats ≈ 80 MB — fine.
    """
    n = len(embeddings)
    batch = 500
    results = [None] * n

    print(f"\nComputing top-{top_n} neighbours for {n:,} items…")
    for start in tqdm(range(0, n, batch)):
        end = min(start + batch, n)
        # dot product = cosine similarity (embeddings already normalised)
        sims = embeddings[start:end] @ embeddings.T  # (batch, N)
        for local_i, global_i in enumerate(range(start, end)):
            row = sims[local_i]
            row[global_i] = -1  # exclude self
            top_idx = np.argpartition(row, -top_n)[-top_n:]
            top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
            results[global_i] = [(int(idx), float(row[idx])) for idx in top_idx]

    return results


def write_db(df: pd.DataFrame, neighbours: list[list[tuple[int, float]]], db_path: Path):
    print(f"\nWriting to {db_path}…")
    db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE items (
            item_id     TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            product_type TEXT,
            group_name  TEXT,
            colour      TEXT,
            description TEXT,
            image_url   TEXT
        );

        CREATE TABLE similarities (
            item_id     TEXT NOT NULL,
            neighbour_id TEXT NOT NULL,
            rank        INTEGER NOT NULL,
            score       REAL NOT NULL,
            PRIMARY KEY (item_id, rank),
            FOREIGN KEY (item_id) REFERENCES items(item_id)
        );

        CREATE TABLE submissions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            item_id     TEXT NOT NULL,
            liked       INTEGER NOT NULL,  -- 1 = liked, 0 = skipped
            created_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX idx_sim_item ON similarities(item_id);
        CREATE INDEX idx_sub_session ON submissions(session_id);
    """)

    # Insert items
    item_rows = []
    for _, row in df.iterrows():
        article_id = str(row["article_id"]).strip()
        # Image path follows the Kaggle convention: images/0{article_id[:2]}/{article_id}.jpg
        # We'll store the relative path; the API will resolve it to an actual URL later.
        prefix = article_id[:3]
        image_url = f"images/{prefix}/{article_id}.jpg"
        item_rows.append((
            article_id,
            row["prod_name"].strip(),
            row["product_type_name"].strip(),
            row["index_group_name"].strip(),
            row["colour_group_name"].strip(),
            row["detail_desc"].strip(),
            image_url,
        ))
    cur.executemany(
        "INSERT INTO items VALUES (?,?,?,?,?,?,?)",
        item_rows
    )

    # Insert similarities
    id_list = df["article_id"].tolist()
    sim_rows = []
    for i, neighs in enumerate(neighbours):
        item_id = str(id_list[i]).strip()
        for rank, (j, score) in enumerate(neighs, start=1):
            sim_rows.append((item_id, str(id_list[j]).strip(), rank, score))
    cur.executemany(
        "INSERT INTO similarities VALUES (?,?,?,?)",
        sim_rows
    )

    conn.commit()
    conn.close()

    size_mb = db_path.stat().st_size / 1024 / 1024
    print(f"Done. DB size: {size_mb:.1f} MB")
    print(f"  items:       {len(item_rows):,}")
    print(f"  similarities:{len(sim_rows):,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()

    t0 = time.time()

    df = load_and_filter(DATA_DIR / "articles.csv", args.limit)
    texts = [build_text(row) for _, row in df.iterrows()]

    model = SentenceTransformer(MODEL_NAME)
    embeddings = encode(texts, model)

    neighbours = compute_top_neighbours(embeddings, TOP_N)
    write_db(df, neighbours, args.output)

    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
