"""Evaluate retrieval recall@k against the legal-rag-bench QA dataset.

Queries the LangGraph agent for each question and checks whether the
expected relevant_passage_id appears in the top-k retrieved documents.

Usage:
    python evaluate.py              # defaults: k=10, all 100 questions
    python evaluate.py --k 1        # recall@1 only
    python evaluate.py --limit 10   # first 10 questions
"""

import argparse
import json
import urllib.request
import urllib.error

import pandas as pd


def invoke_agent(question, base_url="http://127.0.0.1:2024", timeout=120.0):
    """Invoke the LangGraph agent and return the output state."""
    url = f"{base_url.rstrip('/')}/runs/wait"
    payload = {
        "assistant_id": "agent",
        "input": {"messages": [{"role": "user", "content": question}]},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def evaluate(df, k=10):
    """Run recall@k evaluation over the QA dataframe."""
    results = []
    for i, row in df.iterrows():
        question = row["question"]
        expected_id = row["relevant_passage_id"]
        print(f"[{i + 1}/{len(df)}] {question[:80]}...")

        try:
            output = invoke_agent(question)
            docs = output.get("docs", [])
            sources = [doc["metadata"]["source"] for doc in docs[:k]]
            found = expected_id in sources
            rank = sources.index(expected_id) + 1 if found else None
        except Exception as e:
            print(f"  ERROR: {e}")
            found = False
            rank = None
            sources = []

        results.append({
            "id": row["id"],
            "expected": expected_id,
            "found": found,
            "rank": rank,
            "top_sources": sources,
        })

        status = f"rank={rank}" if found else "MISS"
        print(f"  expected={expected_id} {status}")

    return results


def print_summary(results, k):
    """Print recall summary."""
    found_count = sum(1 for r in results if r["found"])
    total = len(results)
    print(f"\n{'=' * 50}")
    print(f"Recall@{k}: {found_count}/{total} ({found_count / total * 100:.1f}%)")

    # Rank distribution
    ranks = [r["rank"] for r in results if r["rank"] is not None]
    if ranks:
        print(f"\nRank distribution (of {len(ranks)} hits):")
        for pos in range(1, k + 1):
            count = sum(1 for r in ranks if r == pos)
            if count:
                print(f"  Rank {pos}: {count}")

    # Misses
    misses = [r for r in results if not r["found"]]
    if misses:
        print(f"\nMissed passages ({len(misses)}):")
        for r in misses:
            print(f"  {r['expected']}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval recall@k")
    parser.add_argument("--k", type=int, default=10, help="Top-k for recall (default: 10)")
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N questions")
    parser.add_argument("--url", default="http://127.0.0.1:2024", help="LangGraph server URL")
    args = parser.parse_args()

    df = pd.read_csv("legal-rag-bench-qa.csv")
    if args.limit:
        df = df.head(args.limit)

    print(f"Evaluating Recall@{args.k} on {len(df)} questions\n")
    results = evaluate(df, k=args.k)
    print_summary(results, args.k)


if __name__ == "__main__":
    main()
