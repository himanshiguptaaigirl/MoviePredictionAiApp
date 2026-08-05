"""
data_loader.py
--------------
Data acquisition and pre-processing for the Movie Recommendation System.

Responsibilities
    1. Read movies.csv into a pandas DataFrame.
    2. Impute missing values in the five selected metadata columns.
    3. Fuse those columns into a single text document per film.

The module deliberately exposes small, independently testable functions so that
each stage of Chapter 3 of the report maps onto one callable.
"""

import os

import pandas as pd

import config


def load_dataset(path=None):
    """Read the movie dataset from disk.

    Parameters
    ----------
    path : str, optional
        Location of the CSV file. Defaults to ``config.DATASET_PATH``.

    Returns
    -------
    pandas.DataFrame
        The raw dataset, 4,803 rows x 24 columns for the shipped file.

    Raises
    ------
    FileNotFoundError
        If the dataset cannot be located, with a message naming the path that
        was tried so the problem is obvious to the user.
    """
    path = path or config.DATASET_PATH

    if not os.path.exists(path):
        raise FileNotFoundError(
            "Could not find the dataset at '{}'. Place movies.csv in the "
            "project root or pass an explicit path.".format(path)
        )

    movies_data = pd.read_csv(path)
    return movies_data


def handle_missing_values(movies_data, features=None):
    """Replace nulls in the selected metadata columns with the empty string.

    Only the columns used for recommendation are imputed; the remainder of the
    DataFrame is left untouched so that nothing else is silently altered.

    Parameters
    ----------
    movies_data : pandas.DataFrame
    features : list of str, optional
        Columns to impute. Defaults to ``config.SELECTED_FEATURES``.

    Returns
    -------
    pandas.DataFrame
        The same DataFrame with the selected columns free of nulls.
    """
    features = features or config.SELECTED_FEATURES

    for feature in features:
        movies_data[feature] = movies_data[feature].fillna(config.NULL_REPLACEMENT)

    return movies_data


def combine_features(movies_data, features=None):
    """Fuse the selected metadata columns into one text document per film.

    Concatenating the fields into a single string lets a single TF-IDF pass
    weight every signal (genre, keyword, tagline, cast, director) inside one
    shared vocabulary, which is what makes the resulting vectors directly
    comparable.

    Parameters
    ----------
    movies_data : pandas.DataFrame
    features : list of str, optional

    Returns
    -------
    pandas.Series
        One combined text document per film.
    """
    features = features or config.SELECTED_FEATURES

    combined = movies_data[features[0]].astype(str)
    for feature in features[1:]:
        combined = combined + " " + movies_data[feature].astype(str)

    return combined


def prepare_data(path=None):
    """Run the full pre-processing pipeline.

    Convenience wrapper that loads, imputes and fuses in one call.

    Returns
    -------
    (pandas.DataFrame, pandas.Series)
        The cleaned DataFrame and the fused text documents.
    """
    movies_data = load_dataset(path)
    movies_data = handle_missing_values(movies_data)
    combined_features = combine_features(movies_data)

    return movies_data, combined_features


def describe_dataset(movies_data):
    """Return a small dictionary of descriptive statistics.

    Used by the reporting layer to print a dataset summary; keeping it here
    means the numbers quoted in the report come from the same code path that
    the recommender uses.
    """
    summary = {
        "rows": int(movies_data.shape[0]),
        "columns": int(movies_data.shape[1]),
        "missing_by_feature": {
            feature: int(movies_data[feature].eq(config.NULL_REPLACEMENT).sum())
            for feature in config.SELECTED_FEATURES
        },
        "unique_directors": int(movies_data["director"].nunique()),
    }
    return summary
