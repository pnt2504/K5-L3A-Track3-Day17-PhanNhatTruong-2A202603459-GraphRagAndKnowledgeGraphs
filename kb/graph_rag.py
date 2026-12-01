
"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds       entities/symbols named in the question + BM25 page seeds
    expand      breadth-first walk up to `hops`, skipping structural edges and hubs
    textualize  typed graph facts + best BM25 chunk per reached page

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

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}
HUB_DEGREE = 40
MAX_FACTS = 40
MAX_PAGES = 6

# Entity types defined in Part 5, plus deterministic graph node types.
ENTITY_TYPES = {
    "Symbol",
    "Object",
    "Feature",
    "Method",
    "Option",
    "Event",
    "Library",
    "Mode",
    "Component",
    "Value",
}

FACT_RELATIONS = {"RELATED", "LINKS_TO", "MENTIONS"}


@lru_cache(maxsize=1)
def graph():
    """Load the knowledge graph once per process."""
    return load()


def _label(g, node: str) -> str:
    return str(g.nodes[node].get("label", node))


def _whole_label_match(label: str, question: str) -> bool:
    """Match a complete label in the question, avoiding substring matches."""
    label = str(label).strip()

    if not label:
        return False

    # Single-word labels shorter than four characters are too noisy.
    words = re.findall(r"[A-Za-z0-9_]+", label)
    if len(words) == 1 and len(words[0]) < 4:
        return False

    pattern = (
        r"(?<![A-Za-z0-9_])"
        + re.escape(label)
        + r"(?![A-Za-z0-9_])"
    )

    return re.search(pattern, question, flags=re.IGNORECASE) is not None


def _chunk_slug(chunk: dict) -> str | None:
    """Get the source page slug from a retriever result."""
    slug = chunk.get("slug")

    if not slug:
        metadata = chunk.get("metadata") or {}
        if isinstance(metadata, dict):
            slug = metadata.get("slug")

    return str(slug) if slug else None


def _chunk_text(chunk: dict) -> str:
    """Support common text field names returned by retrievers."""
    return str(
        chunk.get("text")
        or chunk.get("content")
        or chunk.get("chunk")
        or ""
    )


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node IDs, most specific first, without duplicates.

    1. Symbol/entity labels explicitly named in the question.
    2. Page nodes of the top-k BM25 chunks.
    """
    if g is None:
        g = graph()
    question = str(question or "")

    entity_matches = []

    for node, data in g.nodes(data=True):
        node_type = data.get("type")

        if node_type not in ENTITY_TYPES:
            continue

        label = canon(_label(g, node))

        if _whole_label_match(label, question):
            entity_matches.append((node, label))

    # Longer labels are usually more specific.
    entity_matches.sort(
        key=lambda item: (-len(item[1]), item[0])
    )

    result = [node for node, _ in entity_matches]

    # Add BM25 page seeds.
    if k_pages > 0:
        try:
            chunks = get_retriever(use_embeddings=False).search(question, k_pages)
        except Exception as exc:
            print(f"Warning: BM25 seed search failed: {exc}")
            chunks = []

        for chunk in chunks or []:
            if not isinstance(chunk, dict):
                continue

            slug = _chunk_slug(chunk)

            if not slug:
                continue

            page_id = f"page:{slug}"

            if page_id in g:
                result.append(page_id)

    # Preserve order and remove duplicates.
    return list(dict.fromkeys(result))


# --------------------------------------------------------------------------- expand
def expand(
    g,
    start: list[str],
    hops: int = 2,
) -> tuple[set[str], list[tuple]]:
    """Breadth-first traversal over incoming and outgoing graph edges.

    - Walk in both directions.
    - Ignore structural relations.
    - Reach hub nodes, but do not expand through them.
    - Always expand original seeds.
    - Return each graph edge once as (u, v, data).
    """
    if hops < 0:
        raise ValueError("hops must be >= 0")

    starts = list(dict.fromkeys(
        node for node in start if node in g
    ))

    visited = set(starts)
    seed_set = set(starts)

    queue = deque(
        (node, 0) for node in starts
    )

    traversed = []
    seen_edges = set()

    while queue:
        node, depth = queue.popleft()

        if depth >= hops:
            continue

        # Seeds are always expanded.
        # Other nodes with high degree are terminal nodes.
        if node not in seed_set and g.degree(node) > HUB_DEGREE:
            continue

        # MultiDiGraph: include edge keys to distinguish parallel edges.
        if g.is_multigraph():
            incident = (
                list(g.out_edges(node, keys=True, data=True))
                + list(g.in_edges(node, keys=True, data=True))
            )
        else:
            incident = (
                list(g.out_edges(node, data=True))
                + list(g.in_edges(node, data=True))
            )

        for edge in incident:
            if g.is_multigraph():
                u, v, key, data = edge
                edge_id = (u, v, key)
            else:
                u, v, data = edge
                edge_id = (u, v)

            relation = str(data.get("relation", "")).upper()

            if relation in SKIP_RELATIONS:
                continue

            if edge_id not in seen_edges:
                seen_edges.add(edge_id)
                traversed.append((u, v, data))

            neighbour = v if u == node else u

            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, depth + 1))

    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(
    data: dict,
    question_tokens: set[str],
    g,
    u: str,
    v: str,
) -> float:
    """Prefer LLM facts and endpoints sharing words with the question."""
    words = set(
        tokenize(_label(g, u) + " " + _label(g, v))
    )

    layer_score = {
        "llm": 3.0,
        "derived": 1.0,
    }.get(data.get("layer"), 0.5)

    return layer_score + len(words & question_tokens)


def _source_pages(g, u: str, v: str, data: dict) -> list[str]:
    """Resolve graph-edge provenance to page slugs."""
    pages = []

    source = data.get("source")

    if source and source not in {"derived", "similar", "api"}:
        pages.append(str(source))

    # Page-to-page edges such as RELATED and LINKS_TO.
    for node in (u, v):
        if node not in g:
            continue

        if g.nodes[node].get("type") != "Page":
            continue

        slug = g.nodes[node].get("slug")

        if not slug and node.startswith("page:"):
            slug = node[len("page:"):]

        if slug:
            pages.append(str(slug))

    return list(dict.fromkeys(pages))


def _best_chunks_by_page(
    question: str,
    slugs: list[str],
) -> dict[str, dict]:
    """Find the highest-ranked BM25 chunk for each requested page."""
    if not slugs:
        return {}

    try:
        retriever = get_retriever(use_embeddings=False)
        scores = retriever.bm25.scores(tokenize(question))
    except Exception as exc:
        print(f"Warning: BM25 passage search failed: {exc}")
        return {}

    wanted = set(slugs)
    best = {}
    best_scores = {}
    for chunk, score in zip(retriever.chunks, scores):
        slug = _chunk_slug(chunk)
        if slug not in wanted:
            continue
        text = _chunk_text(chunk)
        if not text or (slug in best_scores and score <= best_scores[slug]):
            continue
        best[slug] = {"slug": slug, "text": text}
        best_scores[slug] = score
    return best


def textualize(
    g,
    question: str,
    nodes: set[str],
    edges: list[tuple],
) -> tuple[str, list[str]]:
    """Convert the visited subgraph into LLM context.

    Facts:
        - Keep all LLM-layer edges.
        - Keep RELATED, LINKS_TO and MENTIONS from other layers.
        - Rank by semantic layer and question-word overlap.
        - Keep at most MAX_FACTS.

    Passages:
        - Consider reached Page nodes.
        - Rank pages by the number of kept facts citing them.
        - Keep at most MAX_PAGES.
        - Add the best BM25 chunk from each selected page.
    """
    question_tokens = set(tokenize(question))

    ranked_facts = []

    for u, v, data in edges:
        if u not in nodes or v not in nodes:
            continue

        relation = str(
            data.get("relation") or ""
        ).upper()

        layer = data.get("layer")

        # LLM edges are semantic facts.
        # For other layers, keep only useful relations.
        if layer != "llm" and relation not in FACT_RELATIONS:
            continue

        score = _edge_score(
            data,
            question_tokens,
            g,
            u,
            v,
        )

        ranked_facts.append((score, u, v, data))

    ranked_facts.sort(
        key=lambda item: (
            -item[0],
            str(item[3].get("layer", "")),
            str(item[3].get("relation", "")),
            item[1],
            item[2],
        )
    )

    kept_facts = ranked_facts[:MAX_FACTS]

    fact_lines = []
    page_fact_counts = {}
    page_discovery_order = []

    for _, u, v, data in kept_facts:
        relation = str(
            data.get("relation") or "RELATED"
        ).upper()

        source_pages = _source_pages(
            g, u, v, data
        )

        source_text = (
            ", ".join(source_pages)
            if source_pages
            else str(data.get("source") or "graph")
        )

        evidence = str(
            data.get("evidence") or ""
        ).strip()

        line = (
            f"{_label(g, u)} -[{relation}]-> "
            f"{_label(g, v)}  [{source_text}]"
        )

        if evidence:
            line += f' "{evidence}"'

        fact_lines.append(line)

        for slug in source_pages:
            page_fact_counts[slug] = (
                page_fact_counts.get(slug, 0) + 1
            )

            if slug not in page_discovery_order:
                page_discovery_order.append(slug)

    # Include every reached Page node, even if no kept fact cites it.
    reached_pages = []

    for node in sorted(nodes):
        if node not in g:
            continue

        if g.nodes[node].get("type") != "Page":
            continue

        slug = g.nodes[node].get("slug")

        if not slug and node.startswith("page:"):
            slug = node[len("page:"):]

        if slug and slug not in reached_pages:
            reached_pages.append(str(slug))

    # Fact-cited pages first, then other reached pages.
    all_pages = list(dict.fromkeys(
        page_discovery_order + reached_pages
    ))

    discovery_index = {
        slug: index
        for index, slug in enumerate(all_pages)
    }

    all_pages.sort(
        key=lambda slug: (
            -page_fact_counts.get(slug, 0),
            discovery_index[slug],
        )
    )

    selected_pages = all_pages[:MAX_PAGES]

    chunks_by_page = _best_chunks_by_page(
        question,
        selected_pages,
    )

    passage_lines = []
    used_pages = []

    for slug in selected_pages:
        chunk = chunks_by_page.get(slug)

        if not chunk:
            continue

        passage_lines.append(
            f"[{slug}] {chunk['text']}"
        )

        used_pages.append(slug)

    sections = []

    if fact_lines:
        sections.append(
            "GRAPH FACTS\n" + "\n".join(fact_lines)
        )

    if passage_lines:
        sections.append(
            "SOURCE PASSAGES\n" + "\n\n".join(passage_lines)
        )

    return "\n\n".join(sections), used_pages


# --------------------------------------------------------------------------- answer
def answer(
    question: str,
    hops: int = 2,
    hybrid: bool = False,
) -> dict:
    """Answer using GraphRAG; optionally append flat-RAG top-4 chunks."""
    g = graph()

    start = seeds(question, g)

    nodes, edges = expand(
        g,
        start,
        hops,
    )

    context, pages = textualize(
        g,
        question,
        nodes,
        edges,
    )

    if hybrid:
        extra = get_retriever().search(question, 4)

        extra_lines = []
        extra_pages = []

        for chunk in extra:
            if not isinstance(chunk, dict):
                continue

            slug = _chunk_slug(chunk)
            text = _chunk_text(chunk)

            if not slug or not text or slug in pages:
                continue

            extra_lines.append(
                f"[{slug}] {text}"
            )

            if slug not in extra_pages:
                extra_pages.append(slug)

        if extra_lines:
            flat_context = (
                "FLAT-RAG PASSAGES\n"
                + "\n\n".join(extra_lines)
            )

            context = (
                context + "\n\n" + flat_context
                if context
                else flat_context
            )

            pages.extend(extra_pages)

    return {
        "answer": generate(question, context),
        "pages": pages,
        "seeds": start[:10],
        "subgraph": {
            "nodes": len(nodes),
            "edges": len(edges),
        },
        "context_tokens": llm.approx_tokens(context),
    }


# --------------------------------------------------------------------------- related
def related(entity: str, g=None) -> list[str]:
    """Return every semantic LLM-layer edge touching an entity."""
    if g is None:
        g = graph()
    key = canon(entity)

    matched_nodes = [
        node
        for node, data in g.nodes(data=True)
        if canon(str(data.get("label", ""))) == key
    ]

    result = []

    for node in matched_nodes:
        if g.is_multigraph():
            incident = (
                list(g.out_edges(node, keys=True, data=True))
                + list(g.in_edges(node, keys=True, data=True))
            )
            incident = [
                (u, v, data)
                for u, v, _, data in incident
            ]
        else:
            incident = (
                list(g.out_edges(node, data=True))
                + list(g.in_edges(node, data=True))
            )

        for u, v, data in incident:
            if data.get("layer") != "llm":
                continue

            relation = data.get("relation", "RELATED")
            source = data.get("source", "unknown")

            result.append(
                f"{_label(g, u)} -[{relation}]-> "
                f"{_label(g, v)}  [{source}]"
            )

    return sorted(set(result))


# --------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "question",
        nargs="*",
    )

    parser.add_argument(
        "--related",
    )

    parser.add_argument(
        "--hybrid",
        action="store_true",
    )

    parser.add_argument(
        "--hops",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    if args.related:
        results = related(args.related)

        print(
            "\n".join(results)
            or "(no semantic edges: did you build with the LLM layer?)"
        )

    else:
        question = (
            " ".join(args.question)
            or "Can I use the 3D view together with map mode?"
        )

        result = answer(
            question,
            hops=args.hops,
            hybrid=args.hybrid,
        )

        print(result["answer"])
        print("\nPages:", ", ".join(result["pages"]))
        print("Seeds:", result["seeds"])
        print("Subgraph:", result["subgraph"])
        print("Context tokens:", result["context_tokens"])
