
"""Part 3 — Agentic retrieval with a sufficient-context check.

The agent retrieves evidence iteratively:
    sufficient -> answer
    otherwise  -> search(new query) | open_page(slug) | follow_links(slug)

The loop stops when evidence is sufficient, the step budget is exhausted,
or an action cannot add any new evidence.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from typing import Any

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever


MAX_EVIDENCE_CHARS = 14000
PAGE_CHARS = 5000

VALID_ACTIONS = {"answer", "search", "open_page", "follow_links"}

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over
the Graph Nexus SDK documentation.

Look at the question and the evidence collected so far.

Evidence is SUFFICIENT only if a careful reader could answer EVERY part
of the question from the evidence alone, without guessing.

Reply with one JSON object and nothing else:
{
  "sufficient": true or false,
  "missing": "which part is not yet supported; empty if sufficient",
  "action": "answer" | "search" | "open_page" | "follow_links",
  "arg": "search query or page slug"
}

Actions:
- search: keyword search with a NEW query. Name the API symbol or feature
  relevant to the missing part.
- open_page: read the full page when a snippet is cut off or a relevant
  section needs more detail.
- follow_links: list pages linked from a given page.
- answer: only when evidence is sufficient.

Rules:
- Multi-part questions usually need one search per part.
- For questions asking whether X supports or requires Y, look for
  evidence that confirms or contradicts the relationship.
- Never repeat a previous action.
- Do not claim evidence is sufficient based on assumptions.
- If evidence is sufficient, set sufficient=true and action=answer.
- If evidence is insufficient, set sufficient=false and choose one
  useful retrieval action.
"""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    """Load documentation pages once and index them by slug."""
    return {p["slug"]: p for p in load_pages()}


# ---------------------------------------------------------------------------
# Tools


def tool_search(query: str, k: int = 4) -> list[dict]:
    """Search documentation chunks."""
    if not query.strip():
        return []

    chunks = get_retriever().search(query, k)

    return [
        {
            "id": c["id"],
            "slug": c["slug"],
            "text": c["text"],
        }
        for c in chunks
    ]


def tool_open_page(slug: str) -> list[dict]:
    """Open a documentation page and return its content."""
    slug = slug.strip().strip("[]")

    page = _pages().get(slug)

    if not page:
        return []

    return [
        {
            "id": f"{page['slug']}#page",
            "slug": page["slug"],
            "text": (
                f"{page['title']} (full page)\n\n"
                f"{page['markdown'][:PAGE_CHARS]}"
            ),
        }
    ]


def tool_follow_links(slug: str) -> list[dict]:
    """List documentation pages linked from a page."""
    slug = slug.strip().strip("[]")

    page = _pages().get(slug)

    if not page:
        return []

    lines = []

    for linked_slug in page.get("links", []):
        linked_page = _pages().get(linked_slug)

        if linked_page:
            lines.append(f"- {linked_slug}: {linked_page['title']}")

    next_slug = page.get("next")

    if next_slug and next_slug in _pages():
        lines.append(
            f"- {next_slug}: {_pages()[next_slug]['title']} (next page)"
        )

    if not lines:
        lines.append("- No linked pages found.")

    return [
        {
            "id": f"{page['slug']}#links",
            "slug": page["slug"],
            "text": (
                f"Pages linked from {page['slug']}:\n"
                + "\n".join(lines)
            ),
        }
    ]


TOOLS = {
    "search": tool_search,
    "open_page": tool_open_page,
    "follow_links": tool_follow_links,
}


# ---------------------------------------------------------------------------
# Context helpers


def _context(evidence: dict[str, dict]) -> str:
    """Format evidence and enforce the context character limit."""
    chunks = list(evidence.values())
    context = format_chunks(chunks)

    if len(context) > MAX_EVIDENCE_CHARS:
        context = context[-MAX_EVIDENCE_CHARS:]

    return context


def _history_text(history: list[dict]) -> str:
    """Format previous actions for the controller."""
    if not history:
        return "No previous actions."

    lines = []

    for index, item in enumerate(history, 1):
        lines.append(
            f"{index}. action={item.get('action', '')}, "
            f"arg={item.get('arg', '')}, "
            f"new_evidence={item.get('new_evidence', 0)}"
        )

    return "\n".join(lines)


def _parse_json(raw: Any) -> dict:
    """Return the judge object, or an empty object for invalid replies."""
    if isinstance(raw, dict):
        return raw
    data = llm.parse_json(str(raw), default={})
    return data if isinstance(data, dict) else {}


def _normalize_verdict(raw: Any) -> dict:
    """Validate and normalize the judge decision."""
    data = _parse_json(raw)

    sufficient = data.get("sufficient", False)

    if isinstance(sufficient, str):
        sufficient = sufficient.strip().lower() == "true"

    if not isinstance(sufficient, bool):
        sufficient = False

    action = str(data.get("action", "")).strip().lower()
    missing = str(data.get("missing", "")).strip()
    arg = str(data.get("arg", "")).strip()

    if sufficient:
        action = "answer"
        arg = ""
        missing = ""
    elif action not in VALID_ACTIONS - {"answer"}:
        # Safe fallback: perform another keyword search.
        action = "search"

    return {
        "sufficient": sufficient,
        "missing": missing,
        "action": action,
        "arg": arg,
    }


def _token_estimate(context: str) -> int:
    """Rough token estimate for monitoring, not exact tokenizer output."""
    return max(1, len(context) // 4) if context else 0


# ---------------------------------------------------------------------------
# Agent


def judge(
    question: str,
    evidence: dict[str, dict],
    history: list[dict],
) -> dict:
    """Ask the fast model whether the evidence is sufficient."""

    context = _context(evidence)

    user_prompt = f"""
QUESTION:
{question}

EVIDENCE COLLECTED SO FAR:
{context if context else "No evidence collected yet."}

PREVIOUS ACTIONS:
{_history_text(history)}

Evaluate whether the evidence supports every part of the question.

Return exactly one JSON object with these keys:
sufficient, missing, action, arg.
"""

    # The LLM helper returns the model's text response.
    raw = llm.chat(
        system=JUDGE_SYSTEM,
        prompt=user_prompt,
        tier="fast",
    )

    return _normalize_verdict(raw)


def answer(question: str, max_steps: int = 4) -> dict:
    """Run the Agentic RAG retrieval and generation loop.

    Returns:
        {
            "answer": str,
            "pages": list[str],
            "steps": int,
            "sufficient": bool,
            "trace": list[dict],
            "context_tokens": int
        }
    """
    if not question.strip():
        raise ValueError("Question must not be empty.")

    if max_steps < 0:
        raise ValueError("max_steps must be >= 0.")

    # 1. Initial retrieval.
    evidence: dict[str, dict] = {}

    initial_results = tool_search(question)

    for item in initial_results:
        evidence[item["id"]] = item

    trace: list[dict] = []
    history: list[dict] = []

    sufficient = False

    # 2. Iterative retrieval.
    for step in range(max_steps):
        verdict = judge(question, evidence, history)

        action = verdict["action"]
        arg = verdict["arg"]

        trace_item = {
            "step": step + 1,
            "sufficient": verdict["sufficient"],
            "missing": verdict["missing"],
            "action": action,
            "arg": arg,
            "added": 0,
        }

        # Evidence is sufficient: stop retrieving.
        if verdict["sufficient"] and action == "answer":
            sufficient = True
            trace.append(trace_item)
            break

        # No useful action was proposed.
        if action not in TOOLS or not arg:
            trace.append(trace_item)
            break

        # Avoid repeating the exact same action.
        previous_actions = {
            (item.get("action"), item.get("arg"))
            for item in history
        }

        if (action, arg) in previous_actions:
            trace.append(trace_item)
            break

        # Execute the selected retrieval tool.
        try:
            new_items = TOOLS[action](arg)
        except Exception as exc:
            trace_item["error"] = str(exc)
            trace.append(trace_item)
            break

        # Deduplicate evidence using its ID.
        added = 0

        for item in new_items:
            item_id = item.get("id")

            if item_id and item_id not in evidence:
                evidence[item_id] = item
                added += 1

        trace_item["added"] = added
        trace.append(trace_item)

        history.append({
            "action": action,
            "arg": arg,
            "new_evidence": added,
        })

        # Stop if the tool could not find anything new.
        if added == 0:
            break

    # 3. Build final context and generate an answer.
    context = _context(evidence)

    # If max_steps is 0, there was no judge verdict.
    # If retrieval stopped because of a failed action, insufficient
    # evidence remains False.
    try:
        final_answer = generate(question, context)
    except Exception as exc:
        final_answer = f"Answer generation failed: {exc}"

    pages = sorted({
        item["slug"]
        for item in evidence.values()
        if item.get("slug")
    })

    return {
        "answer": final_answer,
        "pages": pages,
        "steps": len(trace),
        "sufficient": sufficient,
        "trace": trace,
        "context_tokens": _token_estimate(context),
    }


# ---------------------------------------------------------------------------
# CLI


if __name__ == "__main__":
    question = (
        " ".join(sys.argv[1:])
        or "Can I use the 3D view together with map mode?"
    )

    output = answer(question)

    for item in output["trace"]:
        print(
            f"step {item['step']}: "
            f"sufficient={item['sufficient']} "
            f"-> {item['action']}({item['arg']}) "
            f"new_evidence={item['added']} "
            f"missing: {item['missing'][:80]}"
        )

    print("\n" + str(output["answer"]))
    print("\npages:", ", ".join(output["pages"]))

    print(json.dumps(
        {
            key: output[key]
            for key in ("steps", "sufficient", "context_tokens")
        },
        indent=2,
        ensure_ascii=False,
    ))
