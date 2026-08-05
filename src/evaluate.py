"""
evaluate.py
-----------
Offline evaluation of the recommender.

Because the dataset carries no user-interaction history, accuracy is measured
against metadata agreement instead: a recommendation is counted as relevant
when it shares at least one genre with the query film. The same idea is applied
to cast overlap and director identity, and every score is compared against a
random-selection baseline so the numbers mean something.

Running this file reproduces every figure quoted in Chapter 6 of the report.

Usage
    python evaluate.py
"""

import time

import numpy as np

import config
from recommender import MovieRecommender


def genre_sets(movies_data):
    """Set of genre tokens per film."""
    return [set(str(g).split()) for g in movies_data["genres"]]


def cast_sets(movies_data):
    """Set of cast-name tokens per film."""
    return [set(str(c).split()) for c in movies_data["cast"]]


def top_k_indices(similarity_row, k):
    """Indices of the k highest scores in a row, in descending order."""
    candidate = np.argpartition(-similarity_row, k)[:k]
    return candidate[np.argsort(-similarity_row[candidate])]


def precision_at_k(similarity, genres, directors, casts, k):
    """Genre, director and cast precision for the top-k recommendations.

    Returns
    -------
    (float, float, float)
        Mean genre-match, same-director and cast-overlap rates over all films.
    """
    genre_hits, director_hits, cast_hits = [], [], []

    for i in range(similarity.shape[0]):
        if not genres[i]:
            continue

        neighbours = top_k_indices(similarity[i], k)

        genre_hits.append(
            np.mean([1 if genres[i] & genres[j] else 0 for j in neighbours])
        )
        director_hits.append(
            np.mean(
                [
                    1 if (directors[i] and directors[i] == directors[j]) else 0
                    for j in neighbours
                ]
            )
        )
        cast_hits.append(
            np.mean([1 if casts[i] & casts[j] else 0 for j in neighbours])
        )

    return float(np.mean(genre_hits)), float(np.mean(director_hits)), float(
        np.mean(cast_hits)
    )


def random_baseline(genres, n_items, k=10, seed=42):
    """Genre-match rate when k films are drawn uniformly at random."""
    rng = np.random.default_rng(seed)
    hits = []

    for i in range(n_items):
        if not genres[i]:
            continue
        neighbours = rng.choice(n_items, k, replace=False)
        hits.append(np.mean([1 if genres[i] & genres[j] else 0 for j in neighbours]))

    return float(np.mean(hits))


def catalogue_coverage(similarity, k=10):
    """Fraction of the catalogue that appears in at least one top-k list.

    A recommender that only ever surfaces blockbusters has low coverage and
    leaves most of the catalogue unreachable.
    """
    seen = set()
    for i in range(similarity.shape[0]):
        seen.update(top_k_indices(similarity[i], k).tolist())

    return len(seen) / similarity.shape[0]


def mean_similarity_by_rank(similarity, max_rank=10):
    """Average cosine score at each rank position, self-match excluded."""
    ranked = np.sort(similarity, axis=1)[:, ::-1][:, :max_rank]
    return ranked.mean(axis=0)


def fuzzy_robustness(recommender, sample_size=1000):
    """Accuracy of title resolution under three kinds of user error."""
    titles = recommender.titles[:sample_size]

    def perturb(text, kind):
        if kind == "lowercase":
            return text.lower()
        if kind == "spaces removed":
            return text.replace(" ", "")
        if kind == "final character dropped":
            return text[:-1] if len(text) > 3 else text
        return text

    results = {}
    for kind in ("lowercase", "spaces removed", "final character dropped"):
        hits = sum(
            1
            for title in titles
            if recommender.find_close_match(perturb(title, kind)) == title
        )
        results[kind] = hits / len(titles)

    return results


def query_latency(recommender, trials=100, seed=0):
    """Mean wall-clock time to answer one query, in milliseconds."""
    rng = np.random.default_rng(seed)
    titles = recommender.titles

    start = time.perf_counter()
    for _ in range(trials):
        recommender.recommend(titles[int(rng.integers(0, len(titles)))])
    elapsed = time.perf_counter() - start

    return elapsed / trials * 1000.0


def main():
    print("Building the model...")
    build_start = time.perf_counter()
    recommender = MovieRecommender().fit()
    build_time = time.perf_counter() - build_start

    movies_data = recommender.movies_data
    similarity = recommender.similarity.copy()
    np.fill_diagonal(similarity, -1.0)  # never let a film recommend itself

    genres = genre_sets(movies_data)
    casts = cast_sets(movies_data)
    directors = movies_data["director"].tolist()
    n_items = similarity.shape[0]

    shapes = recommender.matrix_shapes()
    density = shapes["non_zero_tfidf_cells"] / (shapes["tfidf"][0] * shapes["tfidf"][1])

    print("\n--- Model ---------------------------------------------------")
    print("Build time                : {:.2f} s".format(build_time))
    print("Films                     : {}".format(n_items))
    print("Vocabulary terms          : {}".format(recommender.vocabulary_size()))
    print("TF-IDF matrix             : {} x {}".format(*shapes["tfidf"]))
    print("Non-zero TF-IDF cells     : {:,} ({:.4f}% dense)".format(
        shapes["non_zero_tfidf_cells"], density * 100))
    print("Similarity matrix         : {} x {}".format(*shapes["similarity"]))

    print("\n--- Accuracy ------------------------------------------------")
    print("{:<6} {:>14} {:>16} {:>15}".format(
        "K", "Genre match", "Same director", "Cast overlap"))
    for k in (1, 5, 10, 20):
        genre, director, cast = precision_at_k(
            similarity, genres, directors, casts, k)
        print("{:<6} {:>14.4f} {:>16.4f} {:>15.4f}".format(k, genre, director, cast))

    baseline = random_baseline(genres, n_items)
    print("\nRandom baseline (genre match @10) : {:.4f}".format(baseline))

    print("\n--- Coverage and score profile ------------------------------")
    print("Catalogue coverage @10    : {:.2%}".format(
        catalogue_coverage(similarity)))
    means = mean_similarity_by_rank(similarity)
    print("Mean similarity by rank   : {}".format(
        ", ".join("{:.3f}".format(m) for m in means)))

    print("\n--- Robustness of title resolution --------------------------")
    for kind, accuracy in fuzzy_robustness(recommender).items():
        print("{:<28}: {:.2%}".format(kind, accuracy))

    print("\n--- Performance ---------------------------------------------")
    print("Mean query latency        : {:.2f} ms".format(query_latency(recommender)))
    print()


if __name__ == "__main__":
    main()
