from pathlib import Path
import re

home_file = Path("docs/wiki/Home.md")
markdown_dir = Path("docs/build/markdown")

start_marker = "<!-- AUTO-GENERATED: START -->"
end_marker = "<!-- AUTO-GENERATED: END -->"

raw_base = "https://raw.githubusercontent.com/wiki/dgeorgekurian/qphy/"
wiki_base = "https://github.com/dgeorgekurian/qphy/wiki/"


def fix_wiki_links(text):
    pattern = re.escape(raw_base) + r"([^)\s]+?)\.md(#[^)\s]*)?"

    return re.sub(
        pattern,
        lambda match: wiki_base + match.group(1) + (match.group(2) or ""),
        text,
    )


# Fix links in all generated Markdown pages
for file in markdown_dir.glob("*.md"):
    content = file.read_text(encoding="utf-8")
    file.write_text(fix_wiki_links(content), encoding="utf-8")


# Update only the generated section of Home.md
home = home_file.read_text(encoding="utf-8")
index = (markdown_dir / "index.md").read_text(encoding="utf-8").strip()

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

