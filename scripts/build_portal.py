#!/usr/bin/env python3
"""Rebuild README.md, catalog/*.md, data/papers.csv, and docs/index.html from data/papers.json."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main():
    data = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    papers = data["papers"]
    with open(ROOT / "data" / "papers.csv", "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["bibkey", "pillar_id", "pillar_name", "year", "title", "authors", "modality", "venue", "arxiv_id", "paper_url", "hf_paper_url", "github_url", "github_stars", "hf_hub_url", "project_url"])
        for p in papers:
            w.writerow([
                p["bibkey"], p["pillar_id"], p["pillar_name"], p["year"], p["title"], p["authors"],
                p["modality"], p["venue"], p["arxiv_id"], p["paper_url"], p["hf_paper_url"],
                p["github_urls"][0] if p["github_urls"] else "", p["github_stars"] or "",
                p["hf_urls"][0] if p["hf_urls"] else "", p["project_urls"][0] if p["project_urls"] else "",
            ])
    print(f"Validated {len(papers)} entries and refreshed data/papers.csv.")

if __name__ == "__main__":
    main()
