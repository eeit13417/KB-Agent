"""Download Title 29 of the U.S. Code (USLM XML) from the Law Revision Counsel.

Writes data/raw/uscode/usc29.xml, the file app/ingest/run.py loads, and
data/raw/uscode/release.json with the release point and the download URL. Finishes with a
dry run of the parser over the chapters run.py loads: the real chunk count, before any
embedding.

Spec: docs/specs/uscode.md
"""

import io
import json
import pathlib
import zipfile

from app.ingest.uscode import parse_chapter
from scripts.fetch_ecfr import get

OUT = pathlib.Path("data/raw/uscode")
RELEASE_POINT = "119-149"  # Public Law 119-149, 2026-11-23
URL = "https://uscode.house.gov/download/releasepoints/us/pl/119/149/xml_usc29@119-149.zip"
MEMBER = "usc29.xml"
# The chapters USCODE_CHAPTERS in app/ingest/run.py loads; listed here so the dry run does
# not import run.py, which loads the embedding libraries.
CHAPTERS = ["8", "15", "22", "28"]


def main() -> None:
    blob = get(URL)
    if not blob.startswith(b"PK"):
        raise SystemExit(f"{URL} did not return a zip file ({blob[:40]!r})")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        xml = archive.read(MEMBER)
    print(f"downloaded {len(blob) // 1024} KB; {MEMBER} is {len(xml) // 1024} KB")

    OUT.mkdir(parents=True, exist_ok=True)
    # A crash mid-write must not leave a partial file that ingest would mistake for a
    # finished download.
    tmp = OUT / f"{MEMBER}.part"
    tmp.write_bytes(xml)
    tmp.replace(OUT / MEMBER)
    release = {"release_point": RELEASE_POINT, "url": URL}
    (OUT / "release.json").write_text(json.dumps(release, indent=2), encoding="utf-8")

    print("\nchapter  sections  chunks  characters  title")
    for chapter in CHAPTERS:
        doc = parse_chapter(xml, {"chapter": chapter, "category": "", "source_url": ""})
        sections = len({c.article_no for c in doc.chunks})
        chars = sum(len(c.content) for c in doc.chunks)
        print(f"{chapter:>7} {sections:>9} {len(doc.chunks):>7} {chars:>11}  {doc.title}")


if __name__ == "__main__":
    main()
