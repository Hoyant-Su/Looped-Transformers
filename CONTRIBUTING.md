# Contributing to *A Survey of Looped Transformers*

This repository maintains the living literature index, open-source checkpoint directory, and revision pipeline for *A Survey of Looped Transformers* (permanent base DOI: [10.6084/m9.figshare.35397742](https://doi.org/10.6084/m9.figshare.35397742), which always resolves to the latest version).

Contributions from researchers and engineers working on looped or recurrent-depth models are very welcome.

## 1. Proposing a Paper, Checkpoint, or Analytical Note

If a relevant paper, open-weight checkpoint, or codebase is missing, or if you think a specific finding deserves analysis in the next revision of the survey, you can either:

- **Open an issue** using the [Propose a Paper / Analytical Note](https://github.com/Hoyant-Su/Looped-Transformers/issues/new?template=propose_paper.yml) template, or
- **Open a pull request** directly against this repository.

When proposing a paper for discussion in the survey text (not just the catalog), please include a short note covering:
1. Which of the 9 survey pillars it belongs to.
2. How it connects to the survey's framing (e.g., the seven-tuple operator formalism or the four coupled trade-offs: expressivity vs. static capacity per FLOP, iteration depth vs. stability, weight reuse vs. KV/serving memory, variable test-time depth vs. safety).
3. What specific result, mechanism, or failure mode the next revision should analyze.

### Submitting via Pull Request

If you prefer to submit a PR directly:
1. Add the entry to `data/papers.json` and its BibTeX record to `data/references.bib`.
2. Link only official code repositories, Hugging Face model/collection pages, or project websites.
3. Run `python scripts/build_portal.py` to refresh `data/papers.csv`.

## 2. Corrections and Link Updates

Spotted an inaccurate summary detail, outdated benchmark number, misclassified paper, or new official code/HF link? Please open a [Correction / Link Update](https://github.com/Hoyant-Su/Looped-Transformers/issues/new?template=correction.yml) issue or submit a quick PR.

## 3. Credit and Authorship Policy

To keep credit transparent and consistent with standard academic norms:

- **Acknowledgements & Contributors**: Accepted paper additions, checkpoint/codebase links, factual corrections, and short analytical proposals are incorporated into the catalog, the interactive portal, and upcoming survey revisions, with contributors credited in the repository history and the survey's Acknowledgements section. Adding a paper link, fixing errors, or writing a short summary of one's own work is acknowledged rather than co-authored.
- **Substantial Collaborative Extensions (Co-Authorship)**: If you are interested in making a substantial contribution to a future major revision or journal version (for example, co-authoring a new systematic section, running a unified cross-model empirical benchmark, or contributing major formal derivations), **please email `hysu24@m.fudan.edu.cn` or open an issue before investing significant time**. That way we can align on scope, style, and co-authorship expectations upfront.

## License

All catalog data and documentation in this repository are released under [CC BY 4.0](LICENSE). By submitting a contribution, you agree that it may be included under the same license.
