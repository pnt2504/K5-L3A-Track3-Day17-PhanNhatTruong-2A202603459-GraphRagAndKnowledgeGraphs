"""Part 4 — Enrichment + compiled wiki (LLM wiki).

RAG re-discovers knowledge at every question. A compiled wiki does the reading once:
  1. enrich: per page, create a summary, topic tags and atomic facts (fast model)
  2. dedup: detect near-duplicate pages by 5-word shingles (no LLM)
  3. compile: create one article per topic and identify cross-page conflicts (strong model)
  4. lint: collect conflicts in data/wiki/_lint.md and create data/wiki/index.md

Usage:
    python -m kb.compile_wiki
    python -m kb.compile_wiki --limit 5
    python -m kb.compile_wiki --ask "Does PDF export need a third-party library?"
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import config, llm
from .chunking import heading_chunks
from .crawl import load_pages
from .flat_rag import generate
from .retriever import BM25, Retriever, tokenize

# Closed topic vocabulary: a fixed list keeps tagging consistent across pages.
TOPICS = {
    "getting-started": "installing and importing Nexus, chart basics, architecture, first chart",
    "frameworks": "using Nexus with React, Angular, Vue, plain JavaScript; component references",
    "build-typescript": "Webpack, Rollup, TypeScript declarations, UMD and ESM bundles",
    "versions-upgrading": "upgrading, release cadence, deprecation process, alpha and beta features",
    "dependencies-security": "third-party libraries, runtime dependencies, security, obfuscation",
    "data-loading": "loading and merging data, serialize, data format, Neo4j",
    "layouts": "chart.layout, organic/sequential/radial layouts, arrangements",
    "combos": "combos, opening and closing combos, arrangements inside combos",
    "styling-fonts": "node, link and combo styling, fonts, font icons, right-to-left text",
    "events-interaction": "events, handlers, user interaction",
    "rendering-performance": "WebGL and canvas rendering, performance, resizing",
    "map-mode": "map mode, Leaflet, geographic positions",
    "3d-view": "3D view, camera, perspective",
    "export": "chart.export, PDF, PNG, JPEG and SVG export, image formats, CORS",
    "graph-analysis": "graph engine, centrality measures, neighbours, self links",
    "aggregate-links": "link aggregation, aggregate links API",
    "time": "time bar, time zones, handling time",
    "timeline-component": "Nexus Timeline essentials, entities, markers, heatmap, scales, time series, data, events",
    "timeline-migration": "migrating to Timeline 2.0, removed and replaced APIs",
    "accessibility": "accessibility, keyboard, screen readers",
    "troubleshooting": "troubleshooting, coding and testing tips, asynchronous JavaScript",
    "examples": "example applications and demos",
}

NOTES_SYSTEM = """You index one documentation page of the Graph Nexus JavaScript SDK.
Reply with one JSON object and nothing else:
{"summary": "<one sentence, at most 30 words>",
 "topics": ["<1 to 3 topic ids from the list>"],
 "facts": ["<atomic fact>", ...]}
Facts: at most 10, each one self-contained sentence that names its subject (write
"PDF export needs no dependency", not "It needs none"). Keep exact API names,
option names, defaults, version numbers, limitations and requirements.
Copy claims faithfully even if they look wrong. Do not infer facts that are
not explicitly supported by the page."""

COMPILE_SYSTEM = """You maintain a compiled wiki about the Graph Nexus JavaScript SDK.
Write one markdown article for the given topic, using ONLY the facts provided.
Every factual bullet must end with its source slug(s) in square brackets,
e.g. [graph-nexus-features-pdf-export]. Do not invent API names, defaults,
requirements, procedures or relationships.

Structure:
# <Topic title>
<2-3 sentence overview>
## Key facts
- ... [source-slug]
## How to
- <short procedural notes, only if the facts support them>
## Conflicts and caveats
- Compare facts from DIFFERENT pages. If two sources disagree, write
  "CONFLICT: <claim A> [slug-a] vs <claim B> [slug-b]".
- Write "None found." if no disagreement is supported by the supplied facts.
## Related topics
- <topic ids>

Use source slugs exactly as supplied. Related facts are included to help detect
conflicts; do not present an unrelated fact as a member fact without context."""

NOTES_FILE = config.OUT / "page_notes.json"


def _response_text(value: Any) -> str:
    """Normalize common LLM response shapes to plain text."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("content", "text", "output", "response"):
            if isinstance(value.get(key), str):
                return value[key].strip()
        choices = value.get("choices")
        if choices and isinstance(choices, list):
            message = choices[0].get("message", {})
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"].strip()
    # OpenAI-style message objects often expose .content.
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content.strip()
    return str(value).strip()


def _chat(system_prompt: str, user_prompt: str, tier: str) -> str:
    """Call this repository's llm.chat while adapting common parameter names.

    The project llm helper has changed parameter naming between lab versions.
    This adapter inspects its signature instead of assuming one exact spelling.
    """
    chat_fn = llm.chat
    try:
        params = inspect.signature(chat_fn).parameters
    except (TypeError, ValueError):
        params = {}

    kwargs: dict[str, Any] = {}
    system_key = next((k for k in ("system", "system_prompt") if k in params), None)
    user_key = next((k for k in ("user", "user_prompt", "prompt") if k in params), None)
    tier_key = next((k for k in ("tier", "model_tier", "model", "model_name") if k in params), None)

    if system_key and user_key:
        kwargs[system_key] = system_prompt
        kwargs[user_key] = user_prompt
        if tier_key:
            kwargs[tier_key] = tier
        result = chat_fn(**kwargs)
    elif "messages" in params:
        kwargs["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if tier_key:
            kwargs[tier_key] = tier
        result = chat_fn(**kwargs)
    else:
        # Fallback for helpers declared as chat(system, user, ...).
        if tier_key:
            kwargs[tier_key] = tier
        result = chat_fn(system_prompt, user_prompt, **kwargs)

    return _response_text(result)


def _parse_json_object(raw: str) -> dict:
    """Parse a JSON object, tolerating Markdown fences and surrounding text."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"LLM did not return a JSON object: {text[:300]}")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("LLM JSON response must be an object")
    return data


# ------------------------------------------------------------------- 1. enrich
def page_notes(page: dict) -> dict:
    """Return summary, validated topic tags and atomic facts for one page."""
    title = str(page.get("title", page.get("slug", "Untitled")))
    slug = str(page.get("slug", "unknown"))
    section = str(page.get("section", ""))
    markdown = str(page.get("markdown", ""))[:6000]

    topic_catalog = "\n".join(f"- {key}: {description}" for key, description in TOPICS.items())
    user_prompt = f"""PAGE TO INDEX
Title: {title}
Slug: {slug}
Section: {section}

DOCUMENTATION (first 6000 characters):
{markdown}

ALLOWED TOPIC IDS (choose 1 to 3):
{topic_catalog}

Return the requested JSON object. Keep facts grounded in this page only."""

    raw = _chat(NOTES_SYSTEM, user_prompt, "fast")
    data = _parse_json_object(raw)

    summary = re.sub(r"\s+", " ", str(data.get("summary", "")).strip())
    if not summary:
        summary = f"Documentation page about {title}."
    words = summary.split()
    if len(words) > 30:
        summary = " ".join(words[:30]).rstrip(" ,;:") + "."

    raw_topics = data.get("topics", [])
    if not isinstance(raw_topics, list):
        raw_topics = []
    topics: list[str] = []
    for item in raw_topics:
        topic = str(item).strip()
        if topic in TOPICS and topic not in topics:
            topics.append(topic)
        if len(topics) == 3:
            break

    if not topics:
        is_example = any(token in f"{slug} {title} {section}".lower()
                         for token in ("example", "demo", "sample"))
        topics = ["examples" if is_example else "getting-started"]

    raw_facts = data.get("facts", [])
    if not isinstance(raw_facts, list):
        raw_facts = []
    facts: list[str] = []
    seen: set[str] = set()
    for item in raw_facts:
        fact = re.sub(r"\s+", " ", str(item)).strip()
        key = fact.casefold()
        if fact and key not in seen:
            facts.append(fact)
            seen.add(key)
        if len(facts) == 10:
            break

    return {"summary": summary, "topics": topics, "facts": facts}


def enrich(pages: list[dict]) -> dict[str, dict]:
    """Enrich pages once and cache notes in data/page_notes.json."""
    NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    cached = json.loads(NOTES_FILE.read_text(encoding="utf-8")) if NOTES_FILE.exists() else {}
    if not isinstance(cached, dict):
        cached = {}

    todo = [p for p in pages if p["slug"] not in cached]
    if todo:
        print(f"  enriching {len(todo)} pages with {config.WORKERS} workers ...")
        results = llm.pmap(page_notes, todo)
        for page, notes in zip(todo, results):
            cached[page["slug"]] = notes
        NOTES_FILE.write_text(
            json.dumps(cached, indent=1, ensure_ascii=False), encoding="utf-8"
        )

    return {p["slug"]: cached[p["slug"]] for p in pages}


# -------------------------------------------------------------------- 2. dedup
def shingles(text: str, n: int = 5) -> set[str]:
    """Return a set of consecutive n-word shingles."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if n <= 0:
        raise ValueError("n must be positive")
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def find_near_duplicates(pages: list[dict], threshold: float = 0.5) -> dict[str, str]:
    """Map duplicate slug -> canonical slug using cross-section Jaccard similarity.

    Compare against earlier canonical slugs and keep the first direct match.
    Each duplicate points to a canonical page in a different section.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    ordered = sorted(pages, key=lambda p: str(p.get("slug", "")))
    page_shingles: dict[str, set[str]] = {}
    sections: dict[str, str] = {}
    for page in ordered:
        slug = str(page.get("slug", ""))
        page_shingles[slug] = shingles(str(page.get("markdown", "")))
        sections[slug] = str(page.get("section", ""))

    duplicates: dict[str, str] = {}
    slugs = list(page_shingles)
    for i, slug_a in enumerate(slugs):
        set_a = page_shingles[slug_a]
        if slug_a in duplicates or not set_a:
            continue
        for slug_b in slugs[i + 1:]:
            if slug_b in duplicates or sections[slug_a] == sections[slug_b]:
                continue
            set_b = page_shingles[slug_b]
            if not set_b:
                continue
            similarity = len(set_a & set_b) / len(set_a | set_b)
            if similarity >= threshold:
                duplicates[slug_b] = slug_a

    return dict(sorted(duplicates.items()))


# ------------------------------------------------------------------ 3. compile
def compile_topic(
    topic: str,
    member_facts: list[tuple[str, str]],
    related_facts: list[tuple[str, str]],
    duplicates: list[tuple[str, str]],
) -> str:
    """Compile one topic article using the strong model."""
    if topic not in TOPICS:
        raise ValueError(f"Unknown topic: {topic}")

    def format_facts(items: list[tuple[str, str]]) -> str:
        if not items:
            return "(No facts supplied.)"
        grouped: dict[str, list[str]] = defaultdict(list)
        for slug, fact in items:
            fact = str(fact).strip()
            if fact and fact not in grouped[str(slug)]:
                grouped[str(slug)].append(fact)
        return "\n".join(
            f"[{slug}]\n" + "\n".join(f"- {fact}" for fact in facts)
            for slug, facts in sorted(grouped.items())
        )

    duplicate_text = (
        "\n".join(f"- [{dup}] is a near-duplicate of [{canonical}]"
                   for dup, canonical in sorted(duplicates))
        if duplicates else "None identified."
    )

    user_prompt = f"""TOPIC ID: {topic}
TOPIC DESCRIPTION: {TOPICS[topic]}

FACTS FROM PAGES TAGGED WITH THIS TOPIC:
{format_facts(member_facts)}

RELATED FACTS FROM OTHER TOPICS (use these to check cross-page consistency):
{format_facts(related_facts)}

NEAR-DUPLICATE PAGE PAIRS:
{duplicate_text}

Write the complete Markdown article following the required structure.
Use ONLY the supplied facts. Every factual bullet must cite its source slug.
Only report a conflict when claims from two different source pages genuinely disagree.
Do not treat a duplicate page pair by itself as a factual conflict."""

    article = _chat(COMPILE_SYSTEM, user_prompt, "strong").strip()
    if not article:
        raise ValueError(f"Strong model returned an empty article for topic {topic}")
    return article


def build(limit: int | None = None) -> dict:
    """Build the compiled wiki and return usage/build statistics."""
    pages = load_pages()[:limit] if limit else load_pages()
    if not pages:
        raise SystemExit("No documentation pages found. Run the crawl step first.")

    config.OUT.mkdir(parents=True, exist_ok=True)
    config.WIKI_DIR.mkdir(parents=True, exist_ok=True)
    llm.reset_usage()

    notes = enrich(pages)
    dup = find_near_duplicates(pages)
    print(f"  {len(dup)} near-duplicate pages (e.g. {next(iter(dup.items()), None)})")

    # All canonical facts, searchable for cross-topic lookups.
    all_facts = [
        (slug, fact)
        for slug, page_notes_data in notes.items()
        if slug not in dup
        for fact in page_notes_data["facts"]
    ]
    fact_index = BM25([tokenize(fact) for _, fact in all_facts])

    by_topic: dict[str, list[str]] = defaultdict(list)
    for slug, page_notes_data in notes.items():
        for topic in page_notes_data["topics"]:
            if topic in TOPICS:
                by_topic[topic].append(slug)

    jobs = []
    for topic, slugs in sorted(by_topic.items()):
        members = [
            (slug, fact)
            for slug in slugs if slug not in dup
            for fact in notes[slug]["facts"]
        ]
        query = tokenize(
            TOPICS[topic] + " " + " ".join(fact for _, fact in members)[:1500]
        )
        related = [
            all_facts[index]
            for index, _score in fact_index.top(query, 40)
            if all_facts[index][0] not in slugs
        ][:15]
        topic_duplicates = [
            (duplicate, canonical)
            for duplicate, canonical in dup.items()
            if duplicate in slugs or canonical in slugs
        ]
        jobs.append((topic, members, related, topic_duplicates))

    print(f"  compiling {len(jobs)} topic articles ...")
    articles = llm.pmap(lambda job: compile_topic(*job), jobs)

    # Remove old generated Markdown files before writing the new wiki.
    for old in config.WIKI_DIR.glob("*.md"):
        old.unlink()

    lint: list[str] = []
    for (topic, *_), article in zip(jobs, articles):
        (config.WIKI_DIR / f"{topic}.md").write_text(
            article.rstrip() + "\n", encoding="utf-8"
        )
        for line in article.splitlines():
            if "CONFLICT" in line.upper() and line.lstrip().startswith("-"):
                lint.append(f"- **{topic}**: {line.lstrip('- ').strip()}")

    index = ["# Graph Nexus wiki — index", "", "## Topics", ""]
    index += [
        f"- [{topic}]({topic}.md) — {TOPICS[topic]} ({len(by_topic[topic])} pages)"
        for topic in sorted(by_topic)
    ]
    index += ["", "## Pages", ""]
    index += [
        f"- {slug}: {page_notes_data['summary']} "
        f"(topics: {', '.join(page_notes_data['topics'])})"
        + (f" — duplicate of {dup[slug]}" if slug in dup else "")
        for slug, page_notes_data in sorted(notes.items())
    ]

    (config.WIKI_DIR / "index.md").write_text(
        "\n".join(index) + "\n", encoding="utf-8"
    )
    (config.WIKI_DIR / "_lint.md").write_text(
        "# Lint: conflicts found while compiling\n\n"
        + ("\n".join(lint) or "None found.") + "\n",
        encoding="utf-8",
    )

    usage = llm.reset_usage()
    stats = {
        "pages": len(pages),
        "topics": len(jobs),
        "duplicates": len(dup),
        "conflict_lines": len(lint),
        "calls": usage.calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "llm_seconds": round(usage.seconds, 1),
        "cost_usd": round(usage.cost_usd(), 4),
    }

    if limit:
        print(
            f"  WARNING: data/wiki currently covers only {len(pages)} pages "
            "(smoke test). Run without --limit before benchmarking."
        )
    else:
        _save_index_cost("wiki", stats)
    return stats


def _save_index_cost(name: str, stats: dict) -> None:
    path = config.OUT / "index_costs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = stats
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------- 4. ask
@lru_cache(maxsize=1)
def _wiki_retriever() -> Retriever:
    wiki_pages = []
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name.startswith("_") or path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^# (.+)$", text, re.MULTILINE)
        title = match.group(1) if match else path.stem
        wiki_pages.append({
            "slug": f"wiki:{path.stem}",
            "title": title,
            "section": "wiki",
            "markdown": text,
        })
    if not wiki_pages:
        raise SystemExit("data/wiki is empty: run `python -m kb.compile_wiki` first")
    return Retriever(
        [chunk for page in wiki_pages for chunk in heading_chunks(page)],
        use_embeddings=False,
    )


def answer(question: str, k: int = 6) -> dict:
    """Answer from the compiled wiki and return source/wiki page metadata."""
    chunks = _wiki_retriever().search(question, k)
    context = "\n\n".join(f"[{chunk['slug']}] {chunk['text']}" for chunk in chunks)
    known = {page["slug"] for page in load_pages()}
    cited = [
        slug for slug in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context)
        if slug in known
    ]
    return {
        "answer": generate(question, context),
        "pages": list(dict.fromkeys(cited)),
        "wiki_pages": list(dict.fromkeys(chunk["slug"] for chunk in chunks)),
        "context_tokens": llm.approx_tokens(context),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N pages (smoke test)")
    parser.add_argument("--ask", help="answer a question from the compiled wiki")
    args = parser.parse_args()

    if args.ask:
        output = answer(args.ask)
        print(output["answer"], "\n\nwiki:", ", ".join(output["wiki_pages"]))
        sys.exit(0)

    print(json.dumps(build(args.limit), indent=2, ensure_ascii=False))
    print(f"Wrote {config.WIKI_DIR}/index.md, _lint.md and topic articles")
