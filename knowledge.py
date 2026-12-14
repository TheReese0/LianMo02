"""Small offline retrieval lesson. No network, vector database or generation."""
import json
import math
from pathlib import Path
import re

STOP = set("什么 这个 时候 怎么 多少 是不 不是 我的 一下 有没有 帮我 一个 需要 可以".split())


def read_docs(path):
    root = Path(path)
    if root.is_file() and root.suffix.lower() == ".json":
        rows = json.loads(root.read_text(encoding="utf-8-sig"))["docs"]
    else:
        files = sorted(root.iterdir()) if root.is_dir() else [root]
        rows = [
            {"title": f.stem, "text": f.read_text(encoding="utf-8-sig").strip()}
            for f in files if f.is_file() and not f.is_symlink()
            and f.suffix.lower() in {".txt", ".md"}
        ]
    if not rows or any(not isinstance(d, dict) or any(
            not isinstance(d.get(k), str) or not d[k].strip() for k in ("title", "text")
            ) for d in rows):
        raise ValueError("知识库需包含非空 TXT、Markdown 笔记，或使用含 docs 的项目 JSON。")
    return rows


def terms(s):
    words = set()
    for w in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", s.lower()):
        if w.isascii():
            words.add(w)
        else:
            words.update(w[i:i+2] for i in range(len(w)-1))
    return words - STOP


def retrieve(question, docs):
    query = terms(question)
    if not query:
        return []
    rows = []
    for doc in docs:
        title = terms(doc["title"])
        text = doc["text"]
        for start in range(0, len(text), 200):
            part = text[start:start+240]
            keys = terms(part) | title
            common = len(query & keys)
            if common >= min(2, len(query)):
                score = (common + 0.5*len(query & title)) / math.sqrt(len(query)*len(keys))
                rows.append(dict(score=score, title=doc["title"], text=part))
            if start + 240 >= len(text):
                break
    rows.sort(key=lambda x: -x["score"])
    return [x for x in rows[:2] if x["score"] >= 0.5*rows[0]["score"]]


def context(question, path):
    hits = retrieve(question, read_docs(path))
    return "\n".join(f'[{i}] {x["title"]}｜{x["text"]}' for i, x in enumerate(hits, 1))
