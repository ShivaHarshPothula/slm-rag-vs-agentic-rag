"""Control run: plain RAG with 11 paragraphs (the most the agent could see).

Saves after every answer and skips finished ones, so it is safe to stop and rerun.
Usage: python run_rag11.py [--limit N]   (N = only the first N new answers)
"""
import os
import re
import string
import sys
import time
from collections import Counter

import chromadb
import ollama
import pandas as pd

K = 11
MODELS = ["llama3.2:3b", "phi4-mini:latest", "gemma3:4b", "qwen3.5:4b"]
PATH = "results/rag11_answers.csv"
SYSTEM = "Answer the question using the context. Reply with only the short answer, no explanation."


def normalize(text):
    text = "" if pd.isna(text) else str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(pred, gold):
    return int(normalize(pred) == normalize(gold))


def f1(pred, gold):
    p, g = normalize(pred), normalize(gold)
    if p != g and (p in {"yes", "no", "noanswer"} or g in {"yes", "no", "noanswer"}):
        return 0.0
    pt, gt = p.split(), g.split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pt), common / len(gt)
    return 2 * precision * recall / (precision + recall)


def contains(pred, gold):
    return int(f" {normalize(gold)} " in f" {normalize(pred)} ")


sample_df = pd.read_json("data/hotpot_train_sample.jsonl", lines=True)
collection = chromadb.PersistentClient(path="vector_store").get_collection("hotpot_sample")


def retrieve(question):
    emb = ollama.embed(model="nomic-embed-text", input=["search_query: " + question])["embeddings"]
    result = collection.query(query_embeddings=emb, n_results=K)
    return result["ids"][0], result["documents"][0]


def ask(model, question, documents):
    context = "\n\n".join(documents)
    kwargs = {"think": False} if model.startswith("qwen") else {}
    response = ollama.generate(
        model=model,
        system=SYSTEM,
        prompt=f"Context:\n{context}\n\nQuestion: {question}\nAnswer:",
        options={"temperature": 0, "seed": 42, "num_predict": 50, "num_ctx": 4096},
        **kwargs,
    )
    return response["response"].strip(), response["prompt_eval_count"]


limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
results = pd.read_csv(PATH).to_dict("records") if os.path.exists(PATH) else []
done = {(r["model"], r["question"]) for r in results}
todo = [(m, row) for m in MODELS for row in sample_df.itertuples() if (m, row.question) not in done]

cache = {}
for n, (model, row) in enumerate(todo[:limit], start=1):
    if row.question not in cache:
        cache[row.question] = retrieve(row.question)
    ids, documents = cache[row.question]
    start = time.time()
    prediction, prompt_tokens = ask(model, row.question, documents)
    needed = set(row.supporting_facts["title"])
    results.append({
        "model": model, "level": row.level, "type": row.type,
        "question": row.question, "gold": row.answer, "prediction": prediction,
        "seconds": round(time.time() - start, 1), "prompt_tokens": prompt_tokens,
        "retrieved": " | ".join(ids),
        "recall": len(needed & set(ids)) / len(needed),
        "em": exact_match(prediction, row.answer),
        "f1": f1(prediction, row.answer),
        "contains": contains(prediction, row.answer),
    })
    pd.DataFrame(results).to_csv(PATH, index=False, encoding="utf-8-sig")
    print(f"{len(results)}/{len(MODELS) * len(sample_df)} {model} {results[-1]['seconds']}s", flush=True)
