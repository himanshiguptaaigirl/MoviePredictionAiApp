"""
config.py
---------
Central configuration for the Movie Recommendation System.

Every tunable constant used by the pipeline lives here so that the behaviour of
the system can be changed without editing the logic modules.
"""

import os

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

# Directory that contains this file (…/Movie Recommendation/src)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root (…/Movie Recommendation)
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# The dataset shipped with the project
DATASET_PATH = os.path.join(PROJECT_ROOT, "movies.csv")


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #

# The five metadata columns that describe a film's "content". These are fused
# into a single text document per film before vectorisation.
SELECTED_FEATURES = ["genres", "keywords", "tagline", "cast", "director"]

# Column holding the human-readable film name
TITLE_COLUMN = "title"

# Column holding the row position used to index the similarity matrix
INDEX_COLUMN = "index"

# Value substituted for missing metadata. The empty string contributes no
# tokens to the TF-IDF vocabulary, so a missing field simply carries no weight
# rather than corrupting the document.
NULL_REPLACEMENT = ""


# --------------------------------------------------------------------------- #
# Retrieval behaviour
# --------------------------------------------------------------------------- #

# How many films to return for a query by default
DEFAULT_TOP_N = 10

# difflib cut-off for fuzzy title resolution. Scores range 0.0–1.0; 0.6 is the
# difflib default and was retained after testing (see Chapter 6 of the report).
FUZZY_CUTOFF = 0.6

# Maximum number of candidate titles difflib should return
FUZZY_MAX_CANDIDATES = 3
