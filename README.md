# Movie Recommendation System

A content-based movie recommender that suggests films similar to one you already
like. It represents each film by its metadata — genres, keywords, tagline, cast
and director — converts that text into TF-IDF vectors, and ranks the catalogue by
cosine similarity to the film you name.

Built as an internship project. The accompanying project report documents the
methodology, design and evaluation in full.

---

## How it works

```
movies.csv  ->  select 5 metadata fields  ->  impute nulls  ->  fuse into one
text field  ->  TF-IDF vectorisation  ->  cosine similarity matrix  ->  fuzzy
title match  ->  rank  ->  top-N recommendations
```

The expensive work — vectorising 4,803 films and computing the 4,803 × 4,803
similarity matrix — happens once at start-up in under a second. Every query
after that is a lookup into the pre-computed matrix.

## Dataset

`movies.csv` — 4,803 films, 24 attributes per film (TMDB 5000 Movie Dataset).
Five columns drive the recommendations:

| Feature | Role | Missing |
|---|---|---|
| `genres` | broad category | 28 (0.6%) |
| `keywords` | plot and theme descriptors | 412 (8.6%) |
| `tagline` | marketing one-liner | 844 (17.6%) |
| `cast` | top-billed actors | 43 (0.9%) |
| `director` | directorial signature | 30 (0.6%) |

## Quick start

```bash
pip install -r requirements.txt
cd src

# Interactive mode
python main.py

# One-shot query
python main.py "iron man"

# More results
python main.py "the matrix" --top 20

# Reproduce every metric quoted in the report
python evaluate.py
```

### Example

```
$ python main.py "bat man" --top 5

Interpreting 'bat man' as 'Batman'.

Movies suggested for you:

  1. Batman Returns                       similarity: 0.4312
  2. Batman & Robin                       similarity: 0.2574
  3. The Dark Knight Rises                similarity: 0.2044
  4. Batman Begins                        similarity: 0.1926
  5. The Dark Knight                      similarity: 0.1776
```

Note that `bat man` was never a catalogue title — fuzzy matching resolved it to
`Batman` before any similarity lookup happened.

## Project layout

```
Movie Recommendation/
├── movies.csv                          Dataset (4,803 films)
├── requirements.txt                    Python dependencies
├── README.md                           This file
├── Movie_Recommendation_System.ipynb   Original exploratory notebook
├── src/
│   ├── config.py                       Paths, feature list, tunable constants
│   ├── data_loader.py                  Loading, imputation, feature fusion
│   ├── recommender.py                  TF-IDF, cosine similarity, ranking
│   ├── main.py                         Command-line interface
│   └── evaluate.py                     Offline evaluation suite
└── docs/
    └── Movie_Recommendation_System_Project_Report.docx
```

## Results

Measured over all 4,803 films, with the query film excluded from its own results.

| Metric | Value |
|---|---|
| Genre-match precision @10 | **75.9%** |
| Genre-match precision @1 | **82.1%** |
| Random-selection baseline @10 | 49.5% |
| Cast-overlap precision @10 | 60.7% |
| Catalogue coverage @10 | 98.4% |
| Title resolution, lowercase input | 97.0% |
| Title resolution, spaces removed | 100.0% |
| Model build time | 0.56 s |
| Query latency | ~26 ms |

The recommender places a genre-appropriate film in the top slot 82% of the time,
against 49% for random selection. Coverage of 98.4% confirms it is not simply
recycling blockbusters — almost the whole catalogue is reachable.

## Known limitations

- **No personalisation.** Recommendations depend only on the film named, not on
  who is asking. Two users typing the same title get identical results.
- **Metadata quality is the ceiling.** 17.6% of films have no tagline and 8.6%
  have no keywords; those films are described by fewer tokens and match less
  reliably. Twenty-six films carry fewer than five tokens in total.
- **Fuzzy matching is lexical, not semantic.** `harry poter` resolves to
  `Party Monster` rather than a Harry Potter film, because character-level
  similarity does not understand what the words mean.
- **Similarity matrix scales quadratically.** At 4,803 films it occupies 176 MB
  in memory; a 50,000-film catalogue would need roughly 19 GB and would require
  an approximate-nearest-neighbour index instead.

## Licence

Released for academic and internship-evaluation purposes.
