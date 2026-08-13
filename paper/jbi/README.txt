JBI submission package
======================

Journal: Journal of Biomedical Informatics (Elsevier)
Article type: Research Paper (Original research)
Editorial Manager: https://www.editorialmanager.com/jbi/

Main-text constraints (enforced)
- Structured abstract: Objective / Methods / Results / Conclusion, ≤300 words
- Body: Introduction, Related Work, Methods, Results, Discussion, Conclusion, ≤6000 words
- Figures + tables in the main PDF: 8
- Statement of Significance table at end of Introduction
- Graphical abstract (separate file; no generative AI)
- Cover letter, competing interest, CRediT, AI declaration

Files to upload
1. paper/jbi/cover_letter.txt
2. paper/jbi/highlights.txt          (Editorial Manager often asks for these)
3. paper/jbi/main.pdf                (manuscript)
4. paper/jbi/main.tex + ../references.bib + ../tables/* + ../figures/hard_soft_phase.png
5. paper/jbi/figures/graphical_abstract.pdf  (and .png)
6. paper/jbi/supplement.pdf          (extra tables/figures)

Build
  cd paper/jbi
  python make_graphical_abstract.py
  tectonic --keep-intermediates main.tex
  tectonic --keep-intermediates supplement.tex

Do not upload the MLHC long draft (paper/main.tex) as the JBI manuscript.
