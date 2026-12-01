
"""
Part 2a — Chunking

Two strategies:

1. fixed:
   - Cut text into fixed-size windows.
   - Default: 1200 characters.
   - Overlap: 200 characters.

2. heading:
   - Split Markdown by headings (#, ##, ###, ...).
   - Keep heading hierarchy using breadcrumb.
   - Avoid detecting headings inside code fences.
   - Split long sections into smaller chunks.

Every chunk:
{
    "id": "graph-nexus-features-pdf-export#0",
    "slug": "...",
    "title": "...",
    "section": "...",
    "breadcrumb": "Page title > H2 > H3",
    "text": "Page title > H2 > H3\\n\\nContent..."
}
"""

from __future__ import annotations

import re

from .crawl import load_pages


# Markdown heading: #, ##, ###, ..., ######
_HEADING = re.compile(
    r"^\s{0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$"
)

# Markdown code fence: ```
_FENCE = re.compile(r"^\s{0,3}`{3,}")


def fixed_chunks(
    page: dict,
    size: int = 1200,
    overlap: int = 200
) -> list[dict]:
    """
    Naive baseline:
    Cut page body every `size` characters with `overlap`.
    """

    if size <= 0:
        raise ValueError("size must be greater than 0")

    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    body = page["markdown"]

    out = []
    start = 0
    i = 0

    while start < len(body):

        text = body[start:start + size]

        out.append(
            _chunk(
                page,
                i,
                page["title"],
                text
            )
        )

        i += 1
        start += size - overlap

    return out


def heading_chunks(
    page: dict,
    max_chars: int = 2000
) -> list[dict]:
    """
    Split Markdown into chunks based on heading structure.

    Rules:
      - Every heading starts a new section.
      - Ignore headings inside ``` code fences.
      - H1 is the page title and is not repeated in breadcrumb.
      - Breadcrumb = Page title > H2 > H3 > ...
      - Skip sections with empty body.
      - Split long sections by blank lines.
      - Keep the same breadcrumb for every split piece.
    """

    if max_chars < 1:
        raise ValueError("max_chars must be greater than 0")

    out = []

    # Store current heading hierarchy.
    # Example:
    # {
    #     2: "Features",
    #     3: "PDF Export"
    # }
    heading_path = {}

    # Lines belonging to the current section.
    section_lines = []

    # Unique chunk index within this page.
    chunk_index = 0

    # Are we currently inside a code fence?
    in_fence = False

    # --------------------------------------------------
    # 1. Build breadcrumb
    # --------------------------------------------------

    def get_breadcrumb() -> str:

        parts = [page["title"]]

        # Sort headings from parent to child.
        for level in sorted(heading_path):

            parts.append(heading_path[level])

        return " > ".join(parts)

    # --------------------------------------------------
    # 2. Split long text into smaller pieces
    # --------------------------------------------------

    def split_body(body: str) -> list[str]:

        # First, split by blank lines (paragraph boundaries).
        paragraphs = re.split(
            r"\n[ \t]*\n+",
            body.strip()
        )

        paragraphs = [
            p.strip()
            for p in paragraphs
            if p.strip()
        ]

        small_blocks = []

        # If a paragraph is too long, split it further.
        for paragraph in paragraphs:

            while len(paragraph) > max_chars:

                # Look for a natural splitting position.
                window = paragraph[:max_chars + 1]

                cut = max(
                    window.rfind("\n"),
                    window.rfind(" "),
                    window.rfind("\t")
                )

                # If no whitespace is found, cut directly.
                if cut <= 0:
                    cut = max_chars

                small_blocks.append(
                    paragraph[:cut].strip()
                )

                paragraph = paragraph[cut:].strip()

            if paragraph:
                small_blocks.append(paragraph)

        # Combine small paragraphs without exceeding max_chars.
        result = []
        current = ""

        for block in small_blocks:

            if not current:
                current = block
                continue

            candidate = current + "\n\n" + block

            if len(candidate) > max_chars:

                result.append(current)
                current = block

            else:
                current = candidate

        if current:
            result.append(current)

        return result

    # --------------------------------------------------
    # 3. Finish the current section and create chunks
    # --------------------------------------------------

    def flush_section():

        nonlocal chunk_index

        body = "\n".join(section_lines).strip()

        # Clear old content for the next section.
        section_lines.clear()

        # Skip empty sections.
        if not body:
            return

        breadcrumb = get_breadcrumb()

        # A long section may produce multiple chunks.
        pieces = split_body(body)

        for piece in pieces:

            # Add breadcrumb to the beginning of chunk text.
            chunk_text = breadcrumb + "\n\n" + piece

            out.append(
                _chunk(
                    page,
                    chunk_index,
                    breadcrumb,
                    chunk_text
                )
            )

            chunk_index += 1

    # --------------------------------------------------
    # 4. Walk through every Markdown line
    # --------------------------------------------------

    markdown = page.get("markdown", "")

    for line in markdown.splitlines():

        # Detect opening or closing code fence.
        if _FENCE.match(line):

            in_fence = not in_fence

            # Keep code fence content as normal section content.
            section_lines.append(line)

            continue

        # Only detect headings outside code fences.
        if not in_fence:

            match = _HEADING.match(line)

            if match:

                # Finish the previous section first.
                flush_section()

                # Heading level: H1 = 1, H2 = 2, ...
                level = len(match.group(1))

                heading = match.group(2).strip()

                if level == 1:

                    # H1 represents the page title.
                    # Do not repeat it in breadcrumb.
                    heading_path.clear()

                else:

                    # Remove headings at the same or deeper level.
                    #
                    # Example:
                    # Before:
                    # H2 Features
                    # H3 PDF Export
                    #
                    # New H2 Dependencies:
                    # Remove H3 PDF Export.

                    for depth in list(heading_path):

                        if depth >= level:
                            del heading_path[depth]

                    # Add current heading.
                    heading_path[level] = heading

                # Heading itself is represented by breadcrumb.
                continue

        # Normal content or code inside fences.
        section_lines.append(line)

    # --------------------------------------------------
    # 5. Flush the final section
    # --------------------------------------------------

    flush_section()

    return out


# --------------------------------------------------
# Helper: Build one chunk dictionary
# --------------------------------------------------

def _chunk(
    page: dict,
    i: int,
    breadcrumb: str,
    text: str
) -> dict:

    return {
        "id": f"{page['slug']}#{i}",
        "slug": page["slug"],
        "title": page["title"],
        "section": page.get("section", ""),
        "breadcrumb": breadcrumb,
        "text": text
    }


# --------------------------------------------------
# Build chunks from all pages
# --------------------------------------------------

def build_chunks(
    strategy: str = "heading",
    pages: list[dict] | None = None
) -> list[dict]:

    pages = pages if pages is not None else load_pages()

    if strategy == "heading":
        fn = heading_chunks

    elif strategy == "fixed":
        fn = fixed_chunks

    else:
        raise ValueError(
            f"Unknown chunking strategy: {strategy}. "
            "Choose 'fixed' or 'heading'."
        )

    return [
        chunk
        for page in pages
        for chunk in fn(page)
    ]


# --------------------------------------------------
# Run demo
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("DAY 17 — CHUNKING COMPARISON")
    print("=" * 65)

    for strategy in ("fixed", "heading"):

        chunks = build_chunks(strategy)

        sizes = sorted(
            len(chunk["text"])
            for chunk in chunks
        )

        if sizes:

            median = sizes[len(sizes) // 2]

            print(
                f"{strategy:8s} "
                f"{len(chunks):5d} chunks, "
                f"median {median} chars, "
                f"max {sizes[-1]}"
            )

        else:

            print(f"{strategy:8s} No chunks generated")

    # Show three sample chunks from PDF Export page.
    print("\n" + "=" * 65)
    print("SAMPLE HEADING CHUNKS")
    print("=" * 65)

    sample = [
        chunk
        for chunk in build_chunks("heading")
        if chunk["slug"].endswith("pdf-export")
    ][:3]

    for chunk in sample:

        print(
            f"\n--- {chunk['id']} "
            f"| {chunk['breadcrumb']}"
        )

        print(chunk["text"][:300])
