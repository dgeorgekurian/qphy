from pathlib import Path
import re

home_file = Path("docs/wiki/Home.md")
index_file = Path("docs/build/markdown/index.md")
markdown_dir = Path("docs/build/markdown")

start_marker = "<!-- AUTO-GENERATED: START -->"
end_marker = "<!-- AUTO-GENERATED: END -->"

def convert_wiki_links(text):
    """Convert GitHub Wiki URLs into relative Wiki page links."""
    text, count = re.subn(
        r'https?://github\.com/dgeorgekurian/qphy/wiki/+([^/?#)\s]+)\.md',
        r'\1',
        text
    )
    return text

def format_module_page(text):
    """Format function headings and generate a function-only TOC."""

    anchors = list(re.finditer(
        r'<a id="([^"]+)"></a>',
        text
    ))

    toc_entries = []

    for anchor in reversed(anchors):
        start = anchor.end()

        heading = re.search(
            r'(?m)^(#{1,6})\s+(.+)$',
            text[start:]
        )

        if not heading:
            continue

        heading_start = start + heading.start()
        heading_end = start + heading.end()

        title = heading.group(2)

        # Match a documented Python function heading.
        match = re.match(
            r'(.+?)\.([A-Za-z_]\w*)\(',
            title
        )

        if not match:
            continue

        function_name = match.group(2)
        anchor_id = anchor.group(1)

        # Function headings become level 2.
        text = (
            text[:heading_start]
            + "## " + title
            + text[heading_end:]
        )

        toc_entries.append((anchor_id, function_name))

    # Restore original function order.
    toc_entries.reverse()

    if not toc_entries:
        return text

    toc = "### Contents\n\n" + "\n".join(
        f"- [{name}](#{anchor_id})"
        for anchor_id, name in toc_entries
    ) + "\n\n"

    # Insert TOC immediately before the first function anchor.
    first_anchor = re.search(r'<a id="[^"]+"></a>', text)

    if first_anchor:
        text = (
            text[:first_anchor.start()]
            + toc
            + text[first_anchor.start():]
        )

    return text


# Process all generated Markdown pages.
for file in markdown_dir.glob("*.md"):
    text = file.read_text(encoding="utf-8")

    text = convert_wiki_links(text)

    if file.name != "index.md":
        text = format_module_page(text)

    file.write_text(text, encoding="utf-8")

# Convert links in every generated Markdown page.
for file in markdown_dir.glob("*.md"):
    content = file.read_text(encoding="utf-8")
    file.write_text(convert_wiki_links(content), encoding="utf-8")

home = home_file.read_text(encoding="utf-8")
index = index_file.read_text(encoding="utf-8").strip()

start = home.find(start_marker)
end = home.find(end_marker)

if start == -1 or end == -1 or start >= end:
    raise RuntimeError("Generated index markers are missing or incorrectly ordered.")

home = (
    home[:start + len(start_marker)]
    + "\n\n"
    + index
    + "\n\n"
    + home[end:]
)

home_file.write_text(home, encoding="utf-8")