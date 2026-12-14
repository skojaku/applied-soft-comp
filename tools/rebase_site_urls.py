"""Make a foliate build work under a subpath.

foliate writes links from the domain root: /static/main.css, /schedule/.
GitHub Pages serves this repository at https://skojaku.github.io/applied-soft-comp/,
so each of those links has to start with /applied-soft-comp/. This script adds
the prefix in place:

  HTML         href, src and data-index attributes, the meta refresh target,
               and the search index URL in the inline search script
  search.json  the "url" of each page (the sidebar and the search use it)
  sitemap.txt  each line

Full URLs, protocol-relative links (//...) and links that already start with
the prefix are left alone, so running the script twice changes nothing.

Usage: python3 tools/rebase_site_urls.py site/.foliate/build /applied-soft-comp
"""

import json
import re
import sys
from pathlib import Path

ATTRIBUTE = re.compile(r'(\b(?:href|src|data-index)=")(/[^"]*)"')
REFRESH = re.compile(r'(http-equiv="refresh" content="\d+;\s*url=)(/[^"]*)"')
INDEX_URL = re.compile(r'(var indexUrl = ")(/[^"]*)"')


def prefixed(url: str, base: str) -> str:
    """Return url with base in front if url is a root-absolute path."""
    if not url.startswith("/") or url.startswith("//"):
        return url
    if url == base or url.startswith(base + "/"):
        return url
    return base + url


def rebase_html(text: str, base: str) -> str:
    def sub(match: re.Match) -> str:
        return match.group(1) + prefixed(match.group(2), base) + '"'

    for pattern in (ATTRIBUTE, REFRESH, INDEX_URL):
        text = pattern.sub(sub, text)
    return text


def main(build_dir: Path, base: str) -> None:
    base = "/" + base.strip("/")
    changed = 0

    for path in build_dir.rglob("*.html"):
        text = path.read_text(encoding="utf-8")
        new = rebase_html(text, base)
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed += 1

    index = build_dir / "search.json"
    if index.exists():
        pages = json.loads(index.read_text(encoding="utf-8"))
        for page in pages:
            if isinstance(page.get("url"), str):
                page["url"] = prefixed(page["url"], base)
        index.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
        changed += 1

    sitemap = build_dir / "sitemap.txt"
    if sitemap.exists():
        lines = sitemap.read_text(encoding="utf-8").splitlines()
        sitemap.write_text("\n".join(prefixed(line, base) for line in lines) + "\n", encoding="utf-8")
        changed += 1

    print(f"Prefixed root links with {base} in {changed} files under {build_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2])
