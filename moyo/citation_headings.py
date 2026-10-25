"""Source-list headings recognized for every scan language.

Models asked to answer in another language often translate "Sources" as well
(Turkish "Kaynaklar", German "Quellen", and so on). The citation pipeline
treats those headings the same as "Sources" / "References".
"""

# Longer, more specific headings come first so they win as alternatives.
CITATION_HEADING_ALTERNATION = (
    r"works cited|bibliography|"
    r"kaynakça|kaynakca|kaynaklar|referanslar|"
    r"referencias|referências|referencias|références|riferimenti|"
    r"quellen|referenzen|literatur|"
    r"źródła|zrodla|referencje|"
    r"referensi|sumber|"
    r"مراجع|مصادر|"
    r"参考文献|參考文獻|参考资料|參考資料|来源|來源|出典|"
    r"참고문헌|출처|"
    r"sources?|references?|citations?|documents"
)
