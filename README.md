# Culture-Aware Multimodal RAG for Cultural Image Understanding

Given an image of a cultural tradition, this system retrieves matching entries from a small cultural knowledge base with CLIP and asks LLaVA-1.5-7B to describe the tradition: once with the retrieved knowledge (RAG) and once without it (baseline). The two are compared on 50 labelled images.

The current results are in [Evaluation](#evaluation) below and in `results/RESULTS.md`.

## Motivation

CulturalVQA (Nayak et al., EMNLP 2024) shows that vision-language models understand cultures unevenly. This project tests whether grounding LLaVA in a small cultural knowledge base helps it name the right tradition. It is a small study, not an implementation of that paper.

## How it works

- **Knowledge base:** 79 entries (47 countries) in `data/cultural_knowledge_sanitized.patched.json`. Each entry has a title, aliases, country, region, visual cues, disambiguation notes and confusable traditions. Each entry carries a `source` label (Cultural Archive 26, Wikipedia 14, UNESCO 14, Heritage Archive 10, Museum Archive 8, Religious Archive 6, Cultural Heritage Archive 1). URLs and licences of the text were not recorded, so provenance goes no further than these labels. Each entry is split into text chunks (identity, visual cues, context) that are embedded with CLIP ViT-B/32 (512 dimensions).
- **Retrieval:** the query is the image embedding only. Exact cosine search over normalised vectors in NumPy. An entry's score is that of its best chunk. There is no reranker.
- **Confidence** (`retrieval/confidence.py`): **high** if the first entry leads the second by at least 0.02, so only that entry is given to LLaVA; **low** otherwise, so the top three are given and the model chooses; **none** if the best similarity is under 0.22, so no notes are given. The values were set by hand on the CLIP cosine scale after seeing the score range on the benchmark, and were not validated on separate images.
- **Generation:** LLaVA-1.5-7B in 4-bit, greedy decoding, one pass. Baseline and RAG get the same question, instruction and settings. The only difference is the reference notes (name, country, visual cues, disambiguation notes). There is no repair step.

## Data

- **Benchmark:** 50 images in `data/test_images`, each labelled by me with an expected entity and aliases in `evaluation/benchmark.json`. All 50 expected entities exist in the knowledge base (checked by `evaluation/run_retrieval_only.py`).
- **Image sources:** the origin and licence of the test images were not recorded in this repository, and some may be AI-generated.
- **Caveat:** the knowledge-base patches and prompts were developed with knowledge of these 50 images (see Limitations).

## Setup

The vector database is not in the repository, so you must build it.

```
git clone https://github.com/purveshvasantwagh-alt/Cultural-event-Detector-final.git
cd Cultural-event-Detector-final
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows. Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python notebooks/build_vector_database.py
```

Run an app from the project folder:

```
streamlit run app/streamlit_app.py
python app/gradio_app.py
```

Python 3.12 is recommended for a local install. On Colab (Python 3.13) use `pip install -r requirements-colab.txt` instead of `requirements.txt`: the pinned versions in older requirement files fail to build there. The first run downloads CLIP (about 600 MB) and LLaVA-1.5-7B (about 14 GB) from Hugging Face.

Reproduce the evaluation (the second command needs a GPU):

```
python evaluation/run_retrieval_only.py
python notebooks/run_experiments.py
python evaluation/analyze_results.py
```

Results are written to `results/`. The run made before these changes is kept in `results/previous_run/`.

## Hardware requirements

- Building the vector database and the retrieval-only evaluation run on a CPU.
- LLaVA generation (both apps and the baseline-versus-RAG evaluation) needs an NVIDIA GPU. The reported run used a **Tesla T4 on Google Colab** with 4-bit loading (bitsandbytes, installed on Linux only). Other GPUs and CPU-only runs were not tested, and a typical laptop without a GPU is not enough.
- Allow about 15-20 GB of free disk for the model downloads.

## Evaluation

Metric: an answer is a hit if it contains the expected entity or an approved alias (case and accents ignored). No other fact in the answer is scored, so it says nothing about hallucination.

"Retrieval only" takes the top retrieved title without running LLaVA. Because the RAG prompt asks the model to use the reference name, RAG has to be judged against this row as well as against the baseline. A RAG score close to it mostly shows that LLaVA copies the retrieved name.

<!-- RESULTS:START -->
Images: 50. A hit means the answer contains the expected name or an approved alias.

| Approach | Strict hits | Allowing near-miss spelling |
|---|---|---|
| Retrieval only (top title, no LLaVA) | 47/50 | n/a |
| Baseline LLaVA (image only) | 7/50 | 7/50 |
| RAG (retrieval + LLaVA) | 24/50 | 41/50 |

**RAG against baseline (strict):** RAG only right on 18 images, baseline only right on 1, same on 31. Exact sign test p = 7.6e-05.

**RAG against retrieval only:** LLaVA named the entity where the top title was wrong on 0 images, and failed to name it where the top title was right on 23.
<!-- RESULTS:END -->

The near-miss column was checked by hand: 6 automatic matches on generic words (5 baseline, 1 RAG) were rejected.

### What these results show

- **Reference notes help LLaVA name the tradition.** 24/50 against 7/50 under identical prompts and settings.
- **LLaVA adds nothing to identification beyond retrieval.** Taking the top retrieved title scores 47/50. RAG never got the name when that title was wrong (3 images).
- **Spelling is the main strict-score loss.** RAG was right on retrieval but missed strictly on 23 images; 17 of these contain a misspelled or inflected form of the name, and 6 do not name it (`aso_oke`, `moroccan_mint_tea`, `Native_american_powwow`, `sami_ga`, `tet_festival`, `turkish_coffee_tradition`).
- **Removing the reranker** took retrieval top-1 from 45/50 to 47/50. The change in RAG score (15 to 24) comes from several changes made together and cannot be credited to any single one.

### Previous pipeline, for reference

With a hand-written reranker, thresholds of 0.66 and 0.78, separate prompts and a repair step: retrieval top-1 45/50, baseline 9/50, RAG 15/50 (re-scored with accents ignored; 14/50 under the earlier scorer). No retrieved text reached LLaVA for 28 images.

## Limitations

- The confidence values, prompts and knowledge-base patches were chosen with knowledge of these 50 images, and the changes to the pipeline were prompted by its results on them. This is not an unbiased test.
- 50 images, one model, one run, labels written by me.
- Some aliases are broad (for example "ritual mask"), which makes a hit easier.
- The metric checks only the entity name and says nothing about other facts.
- Retrieval uses the image only. The system can state wrong cultural information confidently and is not a source of facts about any community.

## Next steps

1. Collect new images with recorded sources, not used during development, and evaluate once on them.
2. Validate the two confidence values on a separate set, including images with no cultural tradition.
3. Score the description as well as the name.

## Reference

Nayak, S., Jain, K., Awal, R., Reddy, S., van Steenkiste, S., Hendricks, L. A., Stanczak, K., Agrawal, A. (2024). Benchmarking Vision Language Models for Cultural Understanding. EMNLP 2024. https://arxiv.org/abs/2407.10920
