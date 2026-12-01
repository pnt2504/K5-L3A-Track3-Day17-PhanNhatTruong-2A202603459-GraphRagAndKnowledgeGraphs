"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    by_slug = {p["slug"]: p for p in pages}
    page_ids = {slug: f"page:{slug}" for slug in by_slug}

    def add_edge(source: str, target: str, relation: str, page_source: str) -> None:
        if source in g and target in g:
            g.add_edge(
                source, target,
                relation=relation,
                layer="deterministic",
                source=page_source,
            )

    # Page and Section nodes.
    for page in pages:
        slug = page["slug"]
        title = str(page.get("title") or slug)
        section = str(page.get("section") or "unknown")
        page_id = page_ids[slug]
        section_id = f"section:{section}"

        g.add_node(
            page_id, type="Page", label=title,
            title=title, section=section, slug=slug,
        )
        g.add_node(section_id, type="Section", label=section)
        add_edge(page_id, section_id, "IN_SECTION", slug)

    # NEXT and LINKS_TO only point to pages in this crawl.
    for page in pages:
        slug = page["slug"]
        page_id = page_ids[slug]

        next_slug = page.get("next")
        if next_slug in page_ids:
            add_edge(page_id, page_ids[next_slug], "NEXT", slug)

        for linked_slug in page.get("links", []) or []:
            if linked_slug in page_ids:
                add_edge(page_id, page_ids[linked_slug], "LINKS_TO", slug)

    # Crawl metadata may expose symbol mentions under one of these fields.
    # We intentionally do not infer symbols from arbitrary prose.
    for page in pages:
        slug = page["slug"]
        metadata = page.get("metadata") or {}
        raw_symbols = (
            page.get("symbols")
            or page.get("api_symbols")
            or page.get("symbols_mentioned")
            or metadata.get("symbols")
            or metadata.get("api_symbols")
            or []
        )

        if isinstance(raw_symbols, str):
            raw_symbols = [raw_symbols]

        for raw in raw_symbols:
            if isinstance(raw, dict):
                symbol_name = (
                    raw.get("name") or raw.get("symbol")
                    or raw.get("label") or ""
                )
                object_name = raw.get("object") or raw.get("owner")
            else:
                symbol_name = str(raw)
                object_name = None

            symbol_name = str(symbol_name).strip().strip("`")
            if not symbol_name:
                continue

            symbol_id = f"sym:{symbol_name}"
            g.add_node(symbol_id, type="Symbol", label=symbol_name)
            add_edge(page_ids[slug], symbol_id, "MENTIONS", slug)

            # Chart.load -> Chart; infer the owner only from a dotted API symbol
            # or explicit owner metadata.
            if not object_name and "." in symbol_name:
                object_name = symbol_name.rsplit(".", 1)[0]
            if object_name:
                object_name = str(object_name).strip().strip("`")
                object_id = f"obj:{object_name}"
                g.add_node(object_id, type="Object", label=object_name)
                add_edge(symbol_id, object_id, "MEMBER_OF", "api")


# ------------------------------------------------------------------ (b) layer
def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    page_text = str(page.get("markdown") or "")
    if not page_text.strip():
        return []

    user_prompt = (
        f"PAGE TITLE: {page.get('title', '')}\n"
        f"PAGE SLUG: {page.get('slug', '')}\n"
        f"SECTION: {page.get('section', '')}\n\n"
        f"DOCUMENTATION (first 10000 characters):\n{page_text[:10000]}\n\n"
        "Extract only relationships explicitly supported by this page. "
        "Return a JSON array, with no Markdown fences."
    )

    # Resolve the project's llm.chat signature without assuming whether it
    # calls the model selector `tier`, `model`, or `which`.
    import inspect

    chat = llm.chat
    signature = inspect.signature(chat)
    params = signature.parameters
    kwargs = {}

    if "system" in params:
        kwargs["system"] = EXTRACT_SYSTEM
    if "user" in params:
        kwargs["user"] = user_prompt
    elif "prompt" in params:
        kwargs["prompt"] = user_prompt
    elif "messages" in params:
        kwargs["messages"] = [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]

    for selector in ("tier", "model", "which"):
        if selector in params:
            # Strong is the high-quality extraction tier required by Part 5.
            kwargs[selector] = "strong"
            break

    if kwargs and ("user" in kwargs or "prompt" in kwargs or "messages" in kwargs):
        raw = chat(**kwargs)
    else:
        # Common positional form: chat(system_prompt, user_prompt, tier="strong").
        raw = chat(EXTRACT_SYSTEM, user_prompt)

    if isinstance(raw, dict):
        payload = raw.get("content", raw.get("text", raw))
    else:
        payload = raw

    if isinstance(payload, list):
        payload = json.dumps(payload, ensure_ascii=False)

    rows = llm.parse_json(str(payload), default=[])

    if not isinstance(rows, list):
        return []

    valid = []
    seen = set()
    for row in rows[:12]:
        if not isinstance(row, dict):
            continue

        head = str(row.get("head") or "").strip()
        tail = str(row.get("tail") or "").strip()
        relation = str(row.get("relation") or "").strip().upper()
        evidence = str(row.get("evidence") or "").strip()

        if not head or not tail or relation not in RELATIONS:
            continue
        if not evidence_ok(evidence, page_text):
            continue

        head_type = str(row.get("head_type") or "Feature").strip()
        tail_type = str(row.get("tail_type") or "Feature").strip()
        if head_type not in ENTITY_TYPES:
            head_type = "Feature"
        if tail_type not in ENTITY_TYPES:
            tail_type = "Feature"

        key = (canon(head), relation, canon(tail))
        if key in seen:
            continue
        seen.add(key)

        valid.append({
            "head": head,
            "head_type": head_type,
            "relation": relation,
            "tail": tail,
            "tail_type": tail_type,
            "evidence": evidence,
            "source": page["slug"],
        })

    return valid


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text())) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a", encoding="utf-8") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)))
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    # Track entity/page pairs represented by LLM-extracted relationships.
    mentioned_pairs = set()
    entity_types = {"Symbol", "Feature", "Method", "Option", "Event",
                    "Library", "Mode", "Component", "Value"}

    for source, target, data in list(g.edges(data=True)):
        if data.get("layer") != "llm":
            continue

        page_slug = data.get("source")
        page_id = f"page:{page_slug}"
        if page_id not in g:
            continue

        for entity_id in (source, target):
            if entity_id not in g:
                continue
            if g.nodes[entity_id].get("type") not in entity_types:
                continue

            pair = (entity_id, page_id)
            if pair in mentioned_pairs:
                continue
            mentioned_pairs.add(pair)
            g.add_edge(
                entity_id, page_id,
                relation="MENTIONED_IN",
                layer="derived",
                source=page_slug,
            )

    # Build each page's adjacent Symbol/Entity set from deterministic MENTIONS
    # and the MENTIONED_IN edges just added.
    page_entities = defaultdict(set)

    for source, target, data in g.edges(data=True):
        relation = data.get("relation")
        if relation == "MENTIONS" and source.startswith("page:"):
            if target in g and g.nodes[target].get("type") in entity_types:
                page_entities[source].add(target)
        elif relation == "MENTIONED_IN" and target.startswith("page:"):
            page_entities[target].add(source)

    page_ids = sorted(n for n, d in g.nodes(data=True) if d.get("type") == "Page")
    for i, page_a in enumerate(page_ids):
        entities_a = page_entities.get(page_a, set())
        if not entities_a:
            continue
        for page_b in page_ids[i + 1:]:
            shared = entities_a & page_entities.get(page_b, set())
            if len(shared) < min_shared:
                continue

            slug_a = g.nodes[page_a].get("slug", page_a.removeprefix("page:"))
            slug_b = g.nodes[page_b].get("slug", page_b.removeprefix("page:"))
            weight = len(shared)

            g.add_edge(
                page_a, page_b, relation="RELATED",
                layer="derived", source="derived", weight=weight,
            )
            g.add_edge(
                page_b, page_a, relation="RELATED",
                layer="derived", source="derived", weight=weight,
            )


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    allowed = {"Symbol", "Feature", "Method", "Option", "Event",
               "Library", "Mode", "Component", "Value"}
    entity_pages = defaultdict(set)

    # Deterministic mentions: Page -> Symbol.
    for source, target, data in g.edges(data=True):
        if data.get("relation") == "MENTIONS":
            if source in g and target in g:
                if g.nodes[target].get("type") in allowed:
                    entity_pages[target].add(source)

        # Derived mentions: Entity -> Page.
        elif data.get("relation") == "MENTIONED_IN":
            if source in g and target in g:
                if g.nodes[source].get("type") in allowed:
                    entity_pages[source].add(target)

    by_type = defaultdict(list)
    for node, pages_for_node in entity_pages.items():
        node_type = g.nodes[node].get("type")
        if node_type in allowed and len(pages_for_node) >= min_pages:
            by_type[node_type].append(node)

    added_pairs = 0
    for node_type, nodes in by_type.items():
        nodes.sort()
        for i, node_a in enumerate(nodes):
            pages_a = entity_pages[node_a]
            for node_b in nodes[i + 1:]:
                pages_b = entity_pages[node_b]
                union = pages_a | pages_b
                if not union:
                    continue
                similarity = len(pages_a & pages_b) / len(union)
                if similarity < min_jaccard:
                    continue

                weight = round(similarity, 2)
                g.add_edge(
                    node_a, node_b, relation="SIMILAR_TO",
                    layer="similar", weight=weight, source="similar",
                )
                g.add_edge(
                    node_b, node_a, relation="SIMILAR_TO",
                    layer="similar", weight=weight, source="similar",
                )
                added_pairs += 1

    return added_pairs * 2


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    config.OUT.mkdir(parents=True, exist_ok=True)
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
