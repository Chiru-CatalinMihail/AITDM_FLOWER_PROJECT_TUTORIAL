"""Check every relative link, image and #anchor in the Markdown files,
and the relative href/src links of the HTML pages in docs/visualisations/.

    python tests/check_links.py        (exit code 1 if something is broken)

Anchors follow GitHub's rules: lower case, punctuation removed, spaces -> '-'.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")),
         *sorted((ROOT / "Local").rglob("*.md")), *sorted((ROOT / "Fep").glob("*.md"))]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
HTML_FILES = sorted((ROOT / "docs" / "visualisations").glob("*.html"))
# href="..." / src="..." attributes, and the Dirichlet explorer's TUTORIAL_URL = "..." constant
HTML_LINK = re.compile(r'(?:href|src)="([^"]+)"|TUTORIAL_URL = "([^"]+)"')


def slug(heading: str) -> str:
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    headings = {slug(h) for h in re.findall(r"^#+ (.*)$", text, re.M)}
    explicit = set(re.findall(r'<a\s+(?:id|name)="([^"]+)"', text))  # <a id="..."></a>
    return headings | explicit


def main() -> int:
    errors = []
    targets = []
    for md in FILES:
        text = re.sub(r"```.*?```", "", md.read_text(), flags=re.S)  # ignore code blocks
        targets += [(md, t) for t in LINK.findall(text)]
    for page in HTML_FILES:
        targets += [(page, a or b) for a, b in HTML_LINK.findall(page.read_text())]
    for src, target in targets:
        if not target or re.match(r"[a-z]+:|//", target):   # http://, mailto:, data:, ...
            continue
        if src.suffix == ".html" and target.startswith("#"):  # in-page anchors set by JS
            continue
        file_part, _, anchor = target.partition("#")
        dest = (src.parent / file_part).resolve() if file_part else src
        if not dest.exists():
            errors.append(f"{src.relative_to(ROOT)}: missing file {target}")
        elif anchor and dest.suffix == ".md" and anchor not in anchors(dest):
            errors.append(f"{src.relative_to(ROOT)}: missing anchor {target}")
    for error in errors:
        print(error)
    print(f"{len(FILES) + len(HTML_FILES)} files checked, {len(errors)} broken link(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
