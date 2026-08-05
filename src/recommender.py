"""
recommender.py
--------------
The recommendation engine itself.

The class below implements the content-based pipeline described in Chapter 3 of
the project report:

    combined text  ->  TF-IDF vectors  ->  cosine similarity  ->  ranked list

Fitting is done once and is the expensive step; every subsequent query is a
lookup into the pre-computed similarity matrix and is effectively instant.
"""

import difflib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
import data_loader


class MovieRecommender:
    """Content-based movie recommender built on TF-IDF and cosine similarity.

    Typical use::

        recommender = MovieRecommender()
        recommender.fit()
        for title, score in recommender.recommend("iron man"):
            print(title, score)
    """

    def __init__(self, dataset_path=None):
        self.dataset_path = dataset_path or config.DATASET_PATH

        # Populated by fit()
        self.movies_data = None
        self.combined_features = None
        self.vectorizer = None
        self.feature_vectors = None
        self.similarity = None
        self.titles = None

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def fit(self):
        """Load the data and build the TF-IDF and similarity matrices.

        Returns ``self`` so the call can be chained.
        """
        self.movies_data, self.combined_features = data_loader.prepare_data(
            self.dataset_path
        )

        # Text -> sparse numeric matrix. Each row is one film, each column one
        # vocabulary term, each cell the TF-IDF weight of that term.
        self.vectorizer = TfidfVectorizer()
        self.feature_vectors = self.vectorizer.fit_transform(self.combined_features)

        # Pairwise cosine similarity between every pair of films.
        self.similarity = cosine_similarity(self.feature_vectors)

        # Cached for fuzzy matching so we do not rebuild the list per query.
        self.titles = self.movies_data[config.TITLE_COLUMN].tolist()

        return self

    def _require_fit(self):
        if self.similarity is None:
            raise RuntimeError(
                "The recommender has not been fitted. Call fit() before "
                "requesting recommendations."
            )

    # ------------------------------------------------------------------ #
    # Query resolution
    # ------------------------------------------------------------------ #

    def find_close_match(self, movie_name):
        """Resolve a free-text query to a title that exists in the catalogue.

        Users type ``bat man`` and ``iron man``; the catalogue holds ``Batman``
        and ``Iron Man``. difflib's Ratcliff/Obershelp matching absorbs the
        difference in spacing, case and minor misspellings.

        Parameters
        ----------
        movie_name : str

        Returns
        -------
        str or None
            The best matching catalogue title, or ``None`` when nothing clears
            the similarity cut-off.
        """
        self._require_fit()

        matches = difflib.get_close_matches(
            movie_name,
            self.titles,
            n=config.FUZZY_MAX_CANDIDATES,
            cutoff=config.FUZZY_CUTOFF,
        )

        if not matches:
            return None

        return matches[0]

    def get_movie_index(self, title):
        """Return the similarity-matrix row for an exact catalogue title."""
        self._require_fit()

        rows = self.movies_data[self.movies_data[config.TITLE_COLUMN] == title]
        if rows.empty:
            return None

        return int(rows[config.INDEX_COLUMN].values[0])

    # ------------------------------------------------------------------ #
    # Recommendation
    # ------------------------------------------------------------------ #

    def recommend(self, movie_name, top_n=None, include_query=False):
        """Recommend films similar to ``movie_name``.

        Parameters
        ----------
        movie_name : str
            Free-text film name as typed by the user.
        top_n : int, optional
            Number of recommendations to return. Defaults to
            ``config.DEFAULT_TOP_N``.
        include_query : bool, default False
            When False the query film itself (cosine similarity 1.0) is dropped
            from the results, since recommending the film the user just named
            carries no information.

        Returns
        -------
        list of (str, float)
            Titles paired with their cosine similarity, highest first. An empty
            list means the title could not be resolved.
        """
        self._require_fit()
        top_n = top_n or config.DEFAULT_TOP_N

        close_match = self.find_close_match(movie_name)
        if close_match is None:
            return []

        index_of_the_movie = self.get_movie_index(close_match)
        if index_of_the_movie is None:
            return []

        scores = self.similarity[index_of_the_movie].copy()

        if not include_query:
            # Mask the self-match rather than slicing it off, so that a film
            # whose duplicate title appears twice is still handled correctly.
            scores[index_of_the_movie] = -1.0

        # argsort on the negated scores gives descending order.
        ranked_indices = np.argsort(-scores)[:top_n]

        recommendations = []
        for idx in ranked_indices:
            title = self.movies_data.iloc[int(idx)][config.TITLE_COLUMN]
            recommendations.append((title, float(scores[idx])))

        return recommendations

    # ------------------------------------------------------------------ #
    # Introspection helpers
    # ------------------------------------------------------------------ #

    def vocabulary_size(self):
        """Number of distinct terms learned by the vectoriser."""
        self._require_fit()
        return len(self.vectorizer.vocabulary_)

    def matrix_shapes(self):
        """Shapes of the TF-IDF and similarity matrices, for reporting."""
        self._require_fit()
        return {
            "tfidf": tuple(self.feature_vectors.shape),
            "similarity": tuple(self.similarity.shape),
            "non_zero_tfidf_cells": int(self.feature_vectors.nnz),
        }
