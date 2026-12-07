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
    print(f"Converted {count} Wiki links.")
    return text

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
