from pathlib import Path

home_file = Path("docs/wiki/Home.md")
index_file = Path("docs/build/markdown/index.md")

start_marker = "<!-- AUTO-GENERATED: START -->"
end_marker = "<!-- AUTO-GENERATED: END -->"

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
