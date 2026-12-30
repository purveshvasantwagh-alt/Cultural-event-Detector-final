# Analysis of the baseline-vs-RAG run

Images: 50. Official metric: strict exact match to the expected entity or an approved alias.

## Strict result (official)

- Baseline names the entity on 9/50; RAG on 14/50.
- RAG better on 8, baseline better on 3, tied on 39. Exact sign test on the 11 differing images: p = 0.227.
- Retrieval put the right entry first on 45/50 images; RAG named the entity on 0 images where retrieval was wrong.

## Tolerant check (post hoc, same rule for both approaches)

- An answer also counts if it contains a near-miss spelling of the name or an alias (similarity >= 0.84). Two automatic credits were removed after a manual check: maasai_beadwork.jpg, tea_ceremony.jpg.
- Baseline 9/50; RAG 30/50; RAG better on 22, baseline better on 1; sign test p < 0.001.

## By retrieval confidence bucket

| Bucket | Images | Retrieval right | RAG names entity | Baseline names entity |
|---|---|---|---|---|
| low | 28 | 23 | 8 | 4 |
| medium | 22 | 22 | 6 | 5 |

23 images were in the low bucket although retrieval was right. In the low bucket the pipeline gives LLaVA no retrieved text.

## Why RAG missed the entity

- Misses: 36; retrieval wrong: 5; retrieval right: 31.
- Of the 31 misses with right retrieval: 14 described the scene without naming the tradition, 16 right entity, spelling differs, 1 prompt text leaked into the answer.

## Reranker

- Top-1 with reranker 45/50; similarity only 47/50.
- Reranker made it worse on: african_tribal_mask.jpg, batik.jpg; better on: none.

## Near-miss spellings credited by the tolerant rule (check these by eye)

| Image | Expected | Approach | Text matched in the answer |
|---|---|---|---|
| candomble.jpg | Candomblé Ritual | RAG | candonble ritual |
| carnival_in_brazil.jpg | Carnival in Brazil | RAG | brazilian carnavil |
| diwali.jpg | Diwali | RAG | diwai |
| greek_orthodox_easter.jpg | Greek Orthodox Easter | RAG | greek orthdox easter |
| hanbok.jpg | Hanbok | RAG | hanboks |
| inukshuk.jpg | Inukshuk | RAG | inuktshuk |
| kente_cloth.jpg | Kente Cloth | RAG | kinte cloth |
| lavash_bread_tradition.jpg | Lavash Bread | RAG | lavish bread |
| ma.jpg | Māori Haka | RAG | maori haka |
| moroccan_mint_tea.jpg | Moroccan Mint Tea | RAG | moroccon minttea |
| Native_american_powwow.jpg | Native American Powwow | RAG | powwows |
| nowruz.jpg | Nowruz | RAG | nowruzi |
| sami_ga.jpg | Sami Gákti | RAG | sami cloting |
| thanksgiving.jpg | Thanksgiving | RAG | thanksgving |
| whirling_dervishes.jpg | Whirling Dervishes | RAG | whiriling dervish |
| yakshagana.jpg | Yakshagana | RAG | yaksagana |
