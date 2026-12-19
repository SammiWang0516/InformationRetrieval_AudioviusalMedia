# Multilingual Audiovisual Media Retrieval

This SI 650 / EECS 549 final project studies how users can find movies when they remember a description or visual scene but not necessarily the title. The text system searches English metadata using English or Chinese queries. We compare lexical retrieval, translated-query BM25, multilingual dense retrieval, and hybrid retrieval on the same evaluation set. A separate CLIP experiment retrieves movie posters from backdrop images.

**Authors:** Sammi Wang and Kenny Wang

**Final status:** 5,000 movies, 40 bilingual text queries, 2,601 graded query–movie relevance judgments, and 40 image queries. All six text methods, hybrid weight tuning, CLIP image retrieval (including a backdrop-index experiment), language exposure analysis, error analysis, and final visualizations are complete.

The index deliberately stays English. Indexing the stored Chinese translations would turn the task into same-language retrieval and remove the cross-lingual problem, so each method instead changes how the query reaches the English index.

## Current Scope

- **Query languages:** English and Chinese. Spanish queries may be added later. Because documents stay in English, a new language needs only new queries, not a new index. The saved TMDB responses already contain Spanish translations for most movies (about 64% in a 300-movie sample), so no extra collection is needed to write Spanish queries.
- **Image queries:** implemented and evaluated using CLIP. A user submits a movie image and the system returns matching titles. Backdrops or screenshots are preferred over posters as queries, because a poster query would trivially match the identical poster in the collection.
- **Query set:** the 40 bilingual queries in `data/evaluation/checkpoint/` are the official evaluation set. The final text evaluation uses these 40 queries.

The completed TMDB collection contains 5,000 movies released in 2024–2026. Television series and additional query languages remain possible future extensions.

## Data Selection

TMDB does not provide a discovery filter for translation availability. The script therefore searches for candidate movies, requests the complete metadata for each candidate, and then checks its translations.

Movies are searched one release year at a time. Within each year, results are sorted by popularity because widely viewed titles are more likely to contain complete translations. A movie is included in the bilingual collection when it has:

- a nonempty English title;
- a nonempty English overview; and
- a `zh-CN` or `zh-TW` translation containing both a title and an overview.

The target count refers to movies that pass these conditions, not the number of candidates examined. The script may need to inspect substantially more than 5,000 candidates to collect 5,000 qualifying movies.

## Collection Pipeline

```mermaid
flowchart LR
    A["TMDB<br/>credential"] --> B["Search each year<br/>by popularity"]
    B --> C["Fetch and save<br/>raw metadata"]
    C --> D{"English and<br/>zh-CN or zh-TW?"}
    D -->|"Accepted"| E["accepted_movies<br/>manifest"]
    D -->|"Rejected"| R["Record<br/>rejection reason"]
    E --> F["Prepare English<br/>retrieval documents"]
    F --> G["40 bilingual queries<br/>and relevance labels"]
    G --> H["Random and BM25<br/>baselines"]
    H --> I["nDCG@10, MAP@10,<br/>MRR@10 results"]
    I --> J["Checkpoint 1<br/>November 9, 2026"]
    J --> K["Translated-query<br/>BM25"]
    J --> M["Multilingual<br/>dense retrieval"]
    K --> N["Hybrid<br/>retrieval"]
    M --> N
    J --> L["Image<br/>retrieval"]

    classDef completed fill:#d9ead3,stroke:#38761d,stroke-width:2px,color:#000000;
    classDef checkpoint fill:#fff2cc,stroke:#bf9000,stroke-width:2px,color:#000000;
    classDef planned fill:#eeeeee,stroke:#999999,stroke-width:1px,stroke-dasharray:4 3,color:#000000;
    N --> O["Final text evaluation<br/>and error analysis"]
    L --> P["40 image queries<br/>and CLIP evaluation"]
    O --> Q["Final results<br/>and visualizations"]
    P --> Q
    class A,B,C,D,E,F,R,G,H,I,K,M,N,L,O,P,Q completed;
    class J checkpoint;
```

Green blocks are implemented and tested. All six text methods have been evaluated on the same 40 text queries. Image retrieval was evaluated separately on 40 image queries.

Raw candidate metadata is retained even when a movie does not pass the bilingual filter. This allows the collection process to be audited and resumed without requesting the same details again.

## Data Preprocessing

The TMDB detail responses are source data rather than retrieval documents. They contain nested credits, translations, image records, release information, and other fields that should not all be placed in the search index. Preprocessing converts each accepted raw response into one consistent document while leaving the original JSON unchanged.

The preprocessing script performs the following steps:

1. Read the IDs and raw-file locations from `accepted_movies.json`.
2. Validate the raw JSON and confirm that its TMDB ID matches the manifest.
3. Extract the English title, overview, genres, keywords, top cast, directors, writers, release year, and media type.
4. Preserve Chinese translations and display fields such as poster and backdrop paths.
5. Combine only the selected English fields into `retrieval_text` for BM25.
6. Write processed documents, collection statistics, and any exclusion reasons.

Chinese translations are stored for query preparation and a future interface, but they are not added to `retrieval_text`. This keeps the retrieval task Chinese query to English document.

A small number of documents still contain Chinese characters in `retrieval_text` (67 of 5,000). These come from TMDB's English data itself, which leaves some cast, writer, and keyword values for Chinese-language films unromanized. They are rare and only match a query containing the exact name.

## Setup

Create a virtual environment and install the Python dependencies. On a machine without a GPU, install the CPU build of PyTorch first:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

On macOS or Linux, use:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run scripts from the repository root with the virtual environment activated. The translation and embedding models download from Hugging Face on first use. Encoding the collection needs several GB of free memory. Cached embeddings are stored under `data/indexes/`.

Create a `.env` file in the project folder:

```dotenv
TMDB_READ_TOKEN=your_api_read_access_token
```

The `.env` file contains a credential and must not be committed to GitHub.

## Running the Collector

Test the pipeline with 20 qualifying movies from 2025:

```powershell
python collect_tmdb_movies.py --target 20 --start-year 2025 --end-year 2025
```

Collect up to 5,000 qualifying movies across release years:

```powershell
python collect_tmdb_movies.py `
  --target 5000 `
  --start-year 2026 `
  --end-year 1900 `
  --cutoff-date 2026-11-08
```

The collector saves each API response as it is received. If the program is interrupted, running the same command again reuses valid files already stored on disk. Previously accepted IDs are reconstructed from the saved metadata, so increasing the target from 20 to 5,000 does not create duplicate documents.

## Output Structure (Collection and Original Checkpoint)

```text
project_proposal/
├── .env
├── .gitignore
├── requirements.txt
├── collect_tmdb_movies.py
├── prepare_tmdb_documents.py
├── test_tmdb_api.py
└── data/
    ├── raw/                         # Original newest-to-oldest pilot collection
    ├── bilingual_movies/
    │   ├── accepted_movies.json     # IDs and basic information for accepted movies
    │   ├── collection_summary.json  # Counts, settings, failures, and rejection reasons
    │   └── raw/
    │       ├── discover/
    │       │   └── movie/
    │       │       ├── year_2026/
    │       │       └── year_2025/
    │       └── details/
    │           └── movie/
    │               ├── 123.json
    │               └── 456.json
    ├── processed/
    │   ├── documents.jsonl
    │   ├── collection_statistics.json
    │   └── excluded_documents.jsonl
    ├── evaluation/
    │   ├── checkpoint/
    │   │   ├── queries_40_bilingual.csv       # 20 English/Chinese query pairs
    │   │   ├── queries_translated.csv         # Machine-translated English version of each query
    │   │   ├── human_relevance_judgments.csv  # 50 judged documents per query
    │   │   └── baseline_results.csv           # Per-query metrics for BM25 and Random
    │   └── results/
    │       └── method_comparison.csv          # Per-query metrics for all methods
    └── indexes/                               # Cached document vectors (gitignored)
```

The retrieval and evaluation scripts sit alongside the collection scripts in the project folder:

| Script | Purpose |
|---|---|
| `baseline_retrieval.py` | BM25 and Random baselines |
| `translate_queries.py` | Translates non-English queries into English |
| `dense_retrieval.py` | Multilingual dense retrieval |
| `evaluate_checkpoint.py` | Scores any combination of methods |
| `prepare_evaluation.py` | Example of building the judging pool |
| `prepare_additional_judgments.py` | Expand the relevance judgment pool |
| `hybrid_retrieval.py` | Combine translated BM25 and dense-plot scores |
| `tune_hybrid_weights.py` | Sweep hybrid weights |
| `download_posters.py` | Download movie posters |
| `prepare_image_queries.py` | Prepare backdrop queries |
| `image_retrieval.py` | Build the CLIP poster index (optionally with backdrops) and retrieve images |
| `evaluate_image_queries.py` | Evaluate known-target image retrieval |
| `download_backdrops.py` | Download one backdrop per movie for the backdrop experiment |
| `image_duplicates.py` | Detect copies of a query image among a movie's backdrops |
| `analyze_language_bias.py` | Measure original-language exposure in top-10 results |
| `analyze_errors.py` | Compare query-level performance and selected retrieval cases |
| `plot_final_analysis.py` | Generate final figures |

`accepted_movies.json` is an index of qualifying records. The complete metadata remains under `raw/details/movie/`. Image paths and video references are stored as metadata, but the associated media files are not downloaded during this stage.

## Running Preprocessing

After the collection finishes, convert the accepted raw records into normalized documents:

```powershell
python prepare_tmdb_documents.py
```

For a small test, process only the first five accepted movies:

```powershell
python prepare_tmdb_documents.py --limit 5
```

`documents.jsonl` contains one processed movie per line. The English `retrieval_text` field is intended for the first BM25 index. Chinese translations, poster paths, ratings, and provenance fields remain available for query preparation and interface development but are not included in the retrieval text.

## Evaluation Set

`queries_40_bilingual.csv` contains 20 query groups. Each group has one English query and one Chinese query (Traditional characters) expressing the same information need, so results can be compared across languages on identical needs.

| Type | English | Chinese | Relevance |
|---|---|---|---|
| Known-item | 10 | 10 | The single movie in `target_doc_id` |
| Exploratory | 10 | 10 | Graded human labels, 1–5 |

For every query, 50 candidate documents were pooled from BM25 results for the query, BM25 results for its English pair, and random documents. Each candidate was labelled 1–5 by hand in `human_relevance_judgments.csv`. A label of 4 or 5 counts as relevant for MAP.

`prepare_evaluation.py` shows the pooling approach but does not reproduce the committed pool exactly: the committed file also pools the paired English query's BM25 results and uses different column names. The script that produced the committed pool still needs to be added.

The original pool came only from BM25 and random documents, so the newer methods returned many unlabelled movies. The pool was expanded in two steps:

| Step | Pairs added | Source |
|---|---|---|
| `prepare_additional_judgments.py` | 599 | Every unlabelled top-10 result of BM25 + translation, Dense (full), Dense (plot), and Hybrid at `alpha = 0.5` |
| Hybrid weight sweep | 2 | Unlabelled top-10 results of Hybrid at `alpha = 0.4` |

The expanded labels are in `data/evaluation/additional/combined_human_relevance_judgments.csv` (2,601 pairs). With them, all returned top-10 results of the six final text methods are labelled. BM25 returned no results for Chinese queries.

## Baseline Retrieval

`baseline_retrieval.py` implements two baselines over the English `retrieval_text` field:

- **BM25** with an inverted index, `k1 = 1.2`, `b = 0.75`, and lowercase word tokenization.
- **Random**, a reproducible shuffle of the collection.

Search from the command line:

```powershell
python baseline_retrieval.py --query "a robot stranded on an island" --method bm25 --top_k 10
```

## Cross-Lingual Methods

All three methods leave the English index unchanged and differ only in how the query reaches it.

### Translated-query BM25

`translate_queries.py` translates each Chinese query into English with the offline MarianMT model `Helsinki-NLP/opus-mt-zh-en` and saves the result to `queries_translated.csv`. English queries are copied unchanged. Translating once and saving keeps evaluation fast and reproducible, and the translations can be inspected. At search time the saved English text is run through the existing BM25 index.

```powershell
.venv\Scripts\python translate_queries.py
```

### Multilingual dense retrieval

`dense_retrieval.py` uses `intfloat/multilingual-e5-base`, which maps text in about 100 languages into one shared 768-dimensional vector space. Each document is encoded once with the prefix `passage: ` and cached in `data/indexes/`. A query is encoded with the prefix `query: `, and documents are ranked by cosine similarity. The Chinese query is never translated.

Two document text modes are available:

| Mode | Fields embedded |
|---|---|
| `full` | The same `retrieval_text` that BM25 indexes, including cast, director, and writer names |
| `plot` (default) | Title, overview, tagline, genres, and keywords only |

The model averages its token vectors into one document vector, so every field dilutes the others. In `full` mode the name lists make up a large share of each vector and carry a strong language signal: Chinese queries returned Chinese-language films 68% of the time, although they make up 7% of the collection. The `plot` mode reduced this to 38% and improved accuracy in both languages. Its trade-off is that queries about people, such as "movies directed by Christopher Nolan", cannot match through names.

```powershell
.venv\Scripts\python dense_retrieval.py --query "一個機器人困在荒島上" --text_mode plot
```

### Hybrid retrieval

`hybrid_retrieval.py` combines the two. It retrieves 100 candidates from translated-query BM25 and 100 from plot-only dense retrieval on the original query, scales each method's scores to 0–1, and ranks by

```
score = alpha × BM25 score + (1 − alpha) × dense score
```

`alpha = 0` is pure dense retrieval and `alpha = 1` is pure translated-query BM25. The default is `alpha = 0.4`, chosen with `tune_hybrid_weights.py`, which scores every `alpha` from 0 to 1 in steps of 0.1:

| alpha | Known-item MRR@10, English / Chinese | Exploratory nDCG@10, English / Chinese |
|---|---|---|
| 0.0 (Dense plot) | 0.900 / 0.670 | 0.751 / 0.639 |
| 0.2 | 1.000 / 0.810 | 0.733 / 0.639 |
| 0.3 | 1.000 / 0.820 | 0.695 / 0.613 |
| **0.4** | **1.000 / 0.911** | **0.648 / 0.594** |
| 0.5 | 1.000 / 0.920 | 0.587 / 0.480 |
| 0.6 | 1.000 / 0.930 | 0.448 / 0.419 |
| 1.0 (BM25 + translation) | 0.950 / 0.920 | 0.347 / 0.350 |

Lower `alpha` helps exploratory queries and higher `alpha` helps known-item queries. Above 0.4, exploratory quality falls sharply because the scaled BM25 scores outweigh the dense scores. `alpha = 0.4` keeps known-item accuracy at the 0.5 level and raises exploratory nDCG@10 by 0.06 (English) and 0.11 (Chinese). The sweep values change smoothly rather than peaking at one setting, but `alpha` was chosen on the same 40 queries reported below, so these results slightly favour the hybrid.

```powershell
.venv\Scripts\python tune_hybrid_weights.py
```

## Running the Evaluation

Score the original baselines:

```powershell
python evaluate_checkpoint.py
```

Compare all methods:

```powershell
.venv\Scripts\python evaluate_checkpoint.py `
  --annotations data/evaluation/additional/combined_human_relevance_judgments.csv `
  --methods bm25,random,bm25_translated,dense_full,dense_plot,hybrid `
  --out data/evaluation/results/tuned_comparison.csv
```

The hybrid uses `alpha = 0.4` unless `--hybrid_alpha` is given.

The script evaluates only queries whose 50 candidates are all labelled, writes per-query metrics to the output file, and prints means overall and by language and query type.

New methods retrieve documents outside the judged pool. Unjudged documents are scored as not relevant, which is standard for pooled evaluation, and the `judged_at_10` column records how many of each top 10 were labelled. When it is low, nDCG@10 and MAP@10 underestimate that method. MRR@10 is unaffected because it checks only the known target.

| Metric | Queries | What it measures |
|---|---|---|
| nDCG@10 | All | Ranking quality against the graded 1–5 labels (main metric) |
| MAP@10 | All | Precision at each relevant (4–5) result in the top 10 |
| MRR@10 | Known-item | How high the target movie appears; 0 if it is outside the top 10 |

MRR@10 uses only `target_doc_id`. Similar movies that were labelled 4 or 5 do not count, which matches the proposal's definition of known-item relevance. All metrics are computed against the judged pool rather than the full collection.

## Checkpoint Results

These BM25 results use the original 2,000-label pool. The method comparison below uses the expanded pool.

| Queries | Method | nDCG@10 | MAP@10 | MRR@10 |
|---|---|---|---|---|
| English known-item | BM25 | 0.860 | 0.724 | 0.950 |
| English exploratory | BM25 | 0.752 | 0.397 | — |
| Chinese known-item | BM25 | 0.000 | 0.000 | 0.000 |
| Chinese exploratory | BM25 | 0.000 | 0.000 | — |
| All 40 queries | BM25 | 0.403 | 0.280 | 0.475 |
| All 40 queries | Random | 0.012 | 0.003 | 0.000 |

BM25 works well for English queries and returns nothing for Chinese queries. The index contains only English text, and the tokenizer treats a run of Chinese characters as a single token, so Chinese queries share no terms with any document. Closing this gap is the purpose of the cross-lingual methods. Report the per-language rows alongside the overall figures, because the overall mean hides the gap.

## Method Comparison Results

All six methods on the same 40 queries, scored with the expanded pool (2,601 labels). Every method's top 10 is fully labelled, except BM25 on Chinese queries, which returns no results. Known-item rows use MRR@10; exploratory rows use nDCG@10. Per-query results are in `data/evaluation/results/tuned_comparison.csv`.

| Queries | BM25 | BM25 + translation | Dense (full) | Dense (plot) | Hybrid (`alpha = 0.4`) | Random |
|---|---|---|---|---|---|---|
| English known-item (MRR@10) | 0.950 | 0.950 | 0.731 | 0.900 | **1.000** | 0.000 |
| Chinese known-item (MRR@10) | 0.000 | **0.920** | 0.249 | 0.670 | 0.911 | 0.000 |
| English exploratory (nDCG@10) | 0.347 | 0.347 | 0.660 | **0.751** | 0.648 | 0.003 |
| Chinese exploratory (nDCG@10) | 0.000 | 0.350 | 0.545 | **0.639** | 0.594 | 0.016 |
| All 40 queries (nDCG@10) | 0.293 | 0.542 | 0.523 | 0.649 | **0.658** | 0.007 |

English rows are identical for BM25 and BM25 + translation because English queries are not translated.

Findings:

- **The hybrid has the highest aggregate scores in this evaluation.** It has the best overall nDCG@10 and MRR@10 (0.956). It ranks 9 of 10 Chinese known-item targets first and all 10 within the top 10, and it recovers the two targets plot-only dense retrieval misses.
- **Translated-query BM25 is best for finding a specific Chinese movie,** essentially tied with the hybrid (0.920 against 0.911). Its exploratory performance is lower than the dense methods.
- **Plot-only dense retrieval is best for exploratory queries** in both languages, ahead of the hybrid by 0.10 (English) and 0.05 (Chinese). It misses two Chinese known-item targets, *Anora* (rank 39) and *A Minecraft Movie* (rank 23), which depend on specific cultural or wording cues.
- **The expanded pool changed the exploratory picture.** With the original BM25-only pool, BM25 scored 0.752 on English exploratory queries. The new labels found many highly relevant movies that BM25 does not return, so its score fell to 0.347 and the dense methods moved ahead.
- **Document text matters for dense retrieval.** Removing person names raised Chinese known-item MRR from 0.25 to 0.67 and English from 0.73 to 0.90.
- **A language bias remains.** Chinese-language films make up 7% of the collection but 68% of Chinese queries' top 10 with Dense (full), 38% with Dense (plot), 31% with the hybrid, and 6% with translated-query BM25.
- **Each group has only 10 queries,** so one query moves MRR by up to 0.1. The results are descriptive, not significance tests. Larger independent query sets are needed to assess reliability.

## Final Overall Text Retrieval Results

| Method | nDCG@10 (40 queries) | MAP@10 (40 queries) | MRR@10 (20 known-item queries) |
|---|---:|---:|---:|
| Random | 0.0072 | 0.0025 | 0.0000 |
| BM25 | 0.2933 | 0.2300 | 0.4750 |
| BM25 + translation | 0.5420 | 0.4078 | 0.9350 |
| Dense-full | 0.5234 | 0.3218 | 0.4899 |
| Dense-plot | 0.6488 | 0.4570 | 0.7850 |
| Hybrid (alpha = 0.4) | **0.6577** | **0.4771** | **0.9556** |

![Overall score matrix](figures/final_analysis/01_score_matrix.png)

Hybrid leads on all three aggregate metrics, but its nDCG advantage over Dense-plot is only 0.0089. The language and intent breakdown explains the trade-off more clearly.

![Language and search-intent comparison](figures/final_analysis/02_language_gap.png)

## Image Retrieval (CLIP)

The `clip-ViT-B-32` image encoder maps backdrop queries and movie posters to a shared embedding space. Poster vectors are cached, and cosine similarity ranks the posters. The 40 image queries use known target movies: 10 targets selected from the known-item text query set and 30 randomly selected movie targets. Here, relevance means retrieving the exact target movie, rather than finding a visually similar movie.

Each query is the most-voted TMDB backdrop with no language tag, which usually means no title or other text is printed on it. A query showing the title would let CLIP read the answer instead of recognising the film. The tag is not always correct: one selected backdrop showed its title in Malayalam script and ranked first. That movie is excluded in `prepare_image_queries.py` and replaced by the next random movie (IQ27, *I Know What You Did Last Summer*, rank 9), which lowered MRR@10 from 0.3229 to 0.3007.

| Metric | Result |
|---|---:|
| Hit@1 | 0.250 (10/40) |
| Hit@10 | 0.400 (16/40) |
| MRR@10 | 0.3007 |

Known-item targets, which are popular films, score MRR@10 0.467; random targets score 0.245.

![Cumulative image retrieval performance](figures/final_analysis/05_image_rank_curve.png)

The example cases show a successful search (Inside Out 2, rank 1), a near miss (Anora, rank 6), and a lower-ranked correct film (A Minecraft Movie, rank 100). CLIP can recognize shared visual features, but similar appearance does not always identify the correct film.

[View the image retrieval examples](figures/final_analysis/06_image_error_examples.png).

### Backdrop experiment

A poster often shares nothing visible with a scene, so we also tested indexing one backdrop per movie alongside its poster. A movie's score is its best-matching image, and the index still covers the same movies (4,997 posters and 4,928 backdrops).

A query movie must not index a copy of its own query image. TMDB often stores one picture several times under different file names: plain, with the title printed on it, or cropped differently. A file-name check missed these copies and inflated MRR@10 to 0.391. `image_duplicates.py` now compares pixels: it slides a crop of one image over the other at several zoom levels and measures how well they line up. Its cutoff was set from 190 query–backdrop pairs checked by eye. `download_backdrops.py` indexes the first backdrop that is not the same picture, and all 40 final pairs were checked by eye. Four query movies are indexed by poster only: two have no other backdrop, and for two every backdrop is the same artwork as the query.

| Index | MRR@10 | Hit@1 | Hit@10 | Median rank |
|---|---:|---:|---:|---:|
| Posters only | **0.3007** | **10/40** | 16/40 | **21** |
| Posters + backdrops | 0.2755 | 9/40 | **17/40** | 38 |

Adding backdrops did not help: 15 queries ranked better, 19 worse, and 6 the same (sign test p = 0.61). Backdrops help when the query scene resembles the indexed one, such as *Blazing Fists* (rank 1,527 to 1) and *Pushpa 2* (15 to 1). They hurt because every other movie also gains a second image that can outscore the right answer, such as *Brothers* (1 to 5) and *Anora* (6 to 53). Posters only therefore remains the main image method.

## Language Exposure Analysis

Original-language codes `zh` and `cn` cover 334 of 5,000 movies (6.68%). We measured the share of retrieved top-10 result slots from these languages, separately by query language. Each successful method has 200 result slots per query language (20 queries × 10).

| Method | English-query exposure | Chinese-query exposure |
|---|---:|---:|
| BM25 | 6.0% | No results |
| BM25 + translation | 6.0% | 6.0% |
| Dense-full | 7.5% | 67.5% |
| Dense-plot | 5.5% | 38.5% |
| Hybrid | 5.0% | 31.0% |

The dense methods retrieve Chinese-language films disproportionately often for Chinese queries, even though the indexed metadata is English. Translation and hybrid retrieval reduce this imbalance relative to Dense-full. These percentages measure exposure, not fairness or relevance by themselves.

## Query-Level Error Analysis

| Intent | Hybrid wins | Ties | Dense-plot wins |
|---|---:|---:|---:|
| Known-item (RR@10) | 6 | 14 | 0 |
| Exploratory (nDCG@10) | 3 | 0 | 17 |

- Q018, A Minecraft Movie: Hybrid placed the target at rank 1; Dense-plot missed the top 10.
- Q014, Anora: translated BM25 placed the target at rank 5, Hybrid at rank 9, and Dense-plot missed the top 10.
- Q027, fantasy adventures: Dense-plot nDCG@10 was 0.765, compared with 0.461 for Hybrid.

These comparisons suggest using query intent to guide retrieval weights rather than assuming one fixed hybrid weight works best for every search.

[Hybrid weight sweep](figures/final_analysis/03_hybrid_weight_sweep.png) · [Query-level trade-offs](figures/final_analysis/04_query_level_tradeoffs.png)

## Reproducing the Final Results

Run the following commands from the repository root after activating the environment and installing `requirements.txt`. The repository includes the processed documents, saved query sets, relevance judgments, result CSVs, poster images, and query backdrops. The first retrieval run may download models and build the embedding indexes. To inspect committed results without recomputing embeddings, run the plotting script on the saved CSV files.

### Text evaluation and tuning

```bash
python translate_queries.py
python tune_hybrid_weights.py
python evaluate_checkpoint.py --annotations data/evaluation/additional/combined_human_relevance_judgments.csv --methods bm25,random,bm25_translated,dense_full,dense_plot,hybrid --out data/evaluation/results/tuned_comparison.csv
```

### Image evaluation and final analysis

```bash
python evaluate_image_queries.py
python analyze_language_bias.py
python analyze_errors.py
python plot_final_analysis.py
```

### Backdrop experiment (optional)

```bash
python download_backdrops.py
python image_retrieval.py --build --sources posters,backdrops
python evaluate_image_queries.py --sources posters,backdrops
```

`download_backdrops.py` skips backdrops already on disk. The index cache stores a hash of every image file, so a replaced image is re-encoded on the next build.

### Key outputs

| File | Description |
|---|---|
| `data/evaluation/results/tuned_comparison.csv` | Final per-query text evaluation |
| `data/evaluation/results/alpha_sweep.csv` | Hybrid weight tuning |
| `data/evaluation/results/image_results.csv` | Per-query CLIP ranks |
| `data/evaluation/results/image_results_posters_backdrops.csv` | Per-query CLIP ranks with posters + backdrops |
| `data/images/backdrops_manifest.csv` | Which backdrop each movie indexes, and why |
| `data/evaluation/results/language_bias_rankings.csv` | Retrieved movie-language exposure records |
| `data/evaluation/results/language_bias_summary.csv` | Summary of language exposure |
| `data/evaluation/results/error_analysis_cases.csv` | Selected error cases |
| `figures/final_analysis/` | Six final figures |

## Limitations and Future Work

- The 40 text queries cover only 20 underlying information needs. Each language and intent group has 10 queries.
- Hybrid weights were selected and evaluated on the same query set, so the tuned scores are not independent test results.
- Pooled relevance judgments do not cover the entire collection. The original judgment-pool generation script is not fully reproducible from the provided example, although the committed labels permit scoring.
- Original language is an exposure diagnostic, not a direct measure of unfairness.
- The image experiment measures exact-target retrieval from movie backdrops to posters, not general visual relevance. It has 40 queries, so one query changes MRR@10 by up to 0.025.
- Future work could evaluate intent-specific weights on held-out queries, collect more judgments and query languages, improve visual retrieval with a larger image model such as CLIP ViT-L/14, and extend the collection to television series.

## Team Contributions

Sammi Wang and Kenny Wang contributed equally to the project, including planning, data preparation, relevance judgment, retrieval implementation, evaluation, and result interpretation.
