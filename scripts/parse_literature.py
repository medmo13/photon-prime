"""Parse and deduplicate raw arXiv and OpenAlex JSON results into BibTeX and JSON summary."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parents[1] / "literature" / "raw"
BIB_PATH = Path(__file__).resolve().parents[1] / "literature" / "bibliography.bib"
SUMMARY_PATH = RAW_DIR / "deduplicated_corpus.json"


def normalize_title(title: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    return cleaned


def reconstruct_abstract(inv_idx: dict | None) -> str:
    if not inv_idx:
        return ""
    words: dict[int, str] = {}
    for word, positions in inv_idx.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def make_citekey(authors: list[str], year: str, title: str, used: set[str]) -> str:
    if authors:
        last = re.sub(r"[^a-zA-Z]", "", authors[0].split()[-1]).lower() or "anon"
    else:
        last = "anon"
    words = [re.sub(r"[^a-zA-Z0-9]", "", w).lower() for w in title.split()]
    words = [w for w in words if len(w) > 3 and w not in {"with", "from", "that", "this", "using", "into", "based"}]
    kw = words[0] if words else "paper"
    base = f"{last}{year}{kw}"
    key = base
    idx = 2
    while key in used:
        key = f"{base}_{idx}"
        idx += 1
    used.add(key)
    return key


def bib_escape(text: str) -> str:
    return (
        text.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def main() -> None:
    records: dict[str, dict] = {}

    for path in sorted(glob.glob(str(RAW_DIR / "arxiv_*.json"))):
        source_file = Path(path).name
        data = json.load(open(path, encoding="utf-8"))
        for paper in data.get("papers", []):
            title = " ".join(paper["title"].split())
            norm = normalize_title(title)
            arxiv_id = paper["id"]
            arxiv_abs_url = f"https://arxiv.org/abs/{arxiv_id}"
            doi = paper.get("doi")
            doi_url = f"https://doi.org/{doi}" if doi else None
            year = paper["published"][:4]
            rec = records.setdefault(
                norm,
                {
                    "title": title,
                    "authors": paper.get("authors", []),
                    "year": year,
                    "published": paper["published"][:10],
                    "arxiv_id": arxiv_id,
                    "arxiv_url": arxiv_abs_url,
                    "pdf_url": paper.get("pdf_url"),
                    "doi": doi,
                    "doi_url": doi_url,
                    "venue": paper.get("journal_ref") or f"arXiv preprint arXiv:{arxiv_id}",
                    "journal_ref": paper.get("journal_ref"),
                    "cited_by_count": None,
                    "abstract": " ".join(paper.get("summary", "").split()),
                    "sources": [],
                },
            )
            if source_file not in rec["sources"]:
                rec["sources"].append(source_file)

    for path in sorted(glob.glob(str(RAW_DIR / "openalex_*.json"))):
        source_file = Path(path).name
        data = json.load(open(path, encoding="utf-8"))
        for work in data.get("results", []):
            title = " ".join((work.get("display_name") or "").split())
            if not title:
                continue
            norm = normalize_title(title)
            authors = [a["author"]["display_name"] for a in (work.get("authorships") or [])]
            year = str(work.get("publication_year") or "")
            doi_raw = work.get("doi")
            doi = doi_raw.replace("https://doi.org/", "") if doi_raw else None
            loc = work.get("primary_location") or {}
            venue = (loc.get("source") or {}).get("display_name") or "OpenAlex Work"
            landing_url = loc.get("landing_page_url") or doi_raw or work.get("id")
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            if norm in records:
                rec = records[norm]
                rec["openalex_id"] = work["id"]
                rec["cited_by_count"] = work.get("cited_by_count")
                if doi and not rec.get("doi"):
                    rec["doi"] = doi
                    rec["doi_url"] = f"https://doi.org/{doi}"
                if venue and "arXiv preprint" in rec["venue"]:
                    rec["venue"] = venue
                if source_file not in rec["sources"]:
                    rec["sources"].append(source_file)
            else:
                records[norm] = {
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "published": year,
                    "arxiv_id": None,
                    "arxiv_url": None,
                    "pdf_url": loc.get("pdf_url"),
                    "doi": doi,
                    "doi_url": doi_raw,
                    "openalex_id": work["id"],
                    "openalex_url": work["id"],
                    "landing_url": landing_url,
                    "venue": venue,
                    "journal_ref": None,
                    "cited_by_count": work.get("cited_by_count"),
                    "abstract": abstract,
                    "sources": [source_file],
                }

    used_keys: set[str] = set()
    entries = sorted(records.values(), key=lambda r: (str(r["year"]), r["title"]), reverse=True)
    bib_lines: list[str] = [
        "% Auto-generated from verified arXiv and OpenAlex API outputs in literature/raw/",
        "% Do not fabricate fields; every URL/ID matches retrieved metadata.",
        "",
    ]

    for rec in entries:
        key = make_citekey(rec["authors"], rec["year"], rec["title"], used_keys)
        rec["citekey"] = key
        is_article = bool(rec.get("doi") or (rec.get("venue") and "arXiv" not in rec["venue"]))
        entry_type = "article" if is_article else "misc"
        authors_bib = " and ".join(rec["authors"]) if rec["authors"] else "Unknown"
        url = rec.get("doi_url") or rec.get("arxiv_url") or rec.get("landing_url") or rec.get("openalex_url")
        rec["primary_url"] = url

        bib_lines.append(f"@{entry_type}{{{key},")
        bib_lines.append(f"  title = {{{{{bib_escape(rec['title'])}}}}},")
        bib_lines.append(f"  author = {{{bib_escape(authors_bib)}}},")
        bib_lines.append(f"  year = {{{rec['year']}}},")
        if is_article:
            bib_lines.append(f"  journal = {{{bib_escape(rec['venue'])}}},")
        else:
            bib_lines.append(f"  howpublished = {{{bib_escape(rec['venue'])}}},")
        if rec.get("arxiv_id"):
            bib_lines.append(f"  eprint = {{{rec['arxiv_id']}}},")
            bib_lines.append("  archivePrefix = {arXiv},")
        if rec.get("doi"):
            bib_lines.append(f"  doi = {{{rec['doi']}}},")
        if url:
            bib_lines.append(f"  url = {{{url}}},")
        bib_lines.append("}")
        bib_lines.append("")

    BIB_PATH.write_text("\n".join(bib_lines), encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"Deduplicated {len(entries)} unique works -> {BIB_PATH} and {SUMMARY_PATH}")
    for rec in entries:
        print(
            f"  [{rec['citekey']}] ({rec['year']}) {rec['title']} | {rec['venue']} | {rec['primary_url']}"
        )


if __name__ == "__main__":
    main()
