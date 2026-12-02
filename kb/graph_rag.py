"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q = " " + re.sub(r"[^a-z0-9.]+", " ", canon(question)) + " "
    labels: dict[str, list[str]] = {}
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section", "Object"):
            continue
        lab = re.sub(r"[^a-z0-9.]+", " ", canon(str(d.get("label", "")))).strip()
        if not lab or (" " not in lab and len(lab) < 4):
            continue
        labels.setdefault(lab, []).append(n)
    out: list[str] = []
    covered: list[tuple[int, int]] = []               # spans already claimed by a longer label
    for lab in sorted(labels, key=lambda x: (-len(x), x)):
        for m in re.finditer(r"(?<![a-z0-9.])" + re.escape(lab) + r"(?![a-z0-9])", q):
            span = (m.start(), m.end())
            if any(a <= span[0] and span[1] <= b for a, b in covered):
                continue
            covered.append(span)
            out.extend(n for n in sorted(labels[lab]) if n not in out)
            break
    for c in get_retriever().search(question, k_pages * 3):
        node = f"page:{c['slug']}"
        if node in g and node not in out:
            out.append(node)
            if sum(o.startswith("page:") for o in out) >= k_pages:
                break
    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    start = [n for n in dict.fromkeys(start) if n in g]
    seed_set = set(start)
    visited = set(start)
    seen_edges: set = set()
    edges: list[tuple] = []
    frontier = deque((n, 0) for n in start)
    while frontier:
        n, depth = frontier.popleft()
        if depth >= hops:
            continue
        if n not in seed_set and g.degree(n) > HUB_DEGREE:
            continue                                   # reached a hub: keep it, do not walk through it
        for u, v, key, d in list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, key) not in seen_edges:
                seen_edges.add((u, v, key))
                edges.append((u, v, d))
            other = v if u == n else u
            if other not in visited:
                visited.add(other)
                frontier.append((other, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    qtok = set(tokenize(question))
    keep_rel = {"RELATED", "LINKS_TO", "MENTIONS"}
    cand = []
    for u, v, d in edges:
        if d.get("layer") == "llm" or d.get("relation") in keep_rel:
            cand.append((_edge_score(d, qtok, g, u, v), u, v, d))
    cand.sort(key=lambda x: (-x[0], str(x[1]), str(x[2])))
    facts, cites, seen = [], {}, set()
    for score, u, v, d in cand:
        key = (u, v, d.get("relation"))
        if key in seen:
            continue
        seen.add(key)
        src = d.get("source") or ""
        line = f"{_label(g, u)} -[{d.get('relation')}]-> {_label(g, v)}"
        if d.get("layer") == "llm":
            line += f"   [{src}] \"{d.get('evidence', '')}\""
        elif src and src not in ("derived", "api"):
            line += f"   [{src}]"
        facts.append(line)
        # pages a fact speaks for: its source page and any page endpoints
        for n in (f"page:{src}", u, v):
            if str(n).startswith("page:") and n in nodes:
                cites[n] = cites.get(n, 0) + 1
        if len(facts) >= MAX_FACTS:
            break
    retr = get_retriever()
    scores = retr.bm25.scores(tokenize(question))
    best_chunk: dict[str, int] = {}
    for i, c in enumerate(retr.chunks):
        if c["slug"] not in best_chunk or scores[i] > scores[best_chunk[c["slug"]]]:
            best_chunk[c["slug"]] = i
    top_score = max(scores) if scores and max(scores) > 0 else 1.0

    def page_rank(n: str) -> float:
        # facts citing the page, plus how well the page's best chunk matches the question (0..3):
        # without the second term, link-heavy overview pages outrank the pages BM25 seeded.
        slug = n.split(":", 1)[1]
        rel = scores[best_chunk[slug]] / top_score if slug in best_chunk else 0.0
        return cites.get(n, 0) + 3.0 * rel

    reached = [n for n in nodes if str(n).startswith("page:")]
    ranked = sorted(reached, key=lambda n: (-page_rank(n), n))[:MAX_PAGES]
    slugs = [n.split(":", 1)[1] for n in ranked]
    passages = [f"[{slug}] {retr.chunks[best_chunk[slug]]['text']}" for slug in slugs if slug in best_chunk]
    context = "Graph facts:\n" + ("\n".join(facts) or "(none)")
    if passages:
        context += "\n\nPassages:\n" + "\n\n".join(passages)
    return context, slugs


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
