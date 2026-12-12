ISCA 2027 ACM LaTeX Template (draft)
====================================

Based on ACM Primary Article Template (acmart, sigconf), matching ISCA 2025
submission practice:

  \documentclass[sigconf, screen, review]{acmart}
  \settopmatter{printfolios=true}

Official ACM template / Overleaf:
  https://www.acm.org/publications/proceedings-template
  https://authors.acm.org/proceedings/production-information/preparing-your-article-with-latex

Build:
  pdflatex main
  bibtex main
  pdflatex main
  pdflatex main

Or: tectonic main.tex

Replace NaN in \iscasubmissionnumber with your HotCRP submission number.
Do not include author names in the PDF for double-blind review.
