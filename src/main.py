"""
main.py
-------
Command-line front end for the Movie Recommendation System.

Usage
    python main.py                      interactive mode
    python main.py "iron man"           one-shot query
    python main.py "iron man" --top 20  one-shot query, 20 results
"""

import argparse
import sys

import config
from recommender import MovieRecommender


BANNER = """
==========================================================
        CONTENT-BASED MOVIE RECOMMENDATION SYSTEM
==========================================================
"""


def print_recommendations(movie_name, recommendations, resolved_title=None):
    """Render a result set to the console."""
    if not recommendations:
        print(
            "\nNo match found for '{}'. The film may not be in the catalogue; "
            "please check the spelling and try again.".format(movie_name)
        )
        return

    if resolved_title and resolved_title.lower() != movie_name.lower():
        print("\nInterpreting '{}' as '{}'.".format(movie_name, resolved_title))

    print("\nMovies suggested for you:\n")
    for position, (title, score) in enumerate(recommendations, start=1):
        print("{:>3}. {:<45} similarity: {:.4f}".format(position, title, score))
    print()


def run_query(recommender, movie_name, top_n):
    """Resolve one query and print its results."""
    resolved = recommender.find_close_match(movie_name)
    recommendations = recommender.recommend(movie_name, top_n=top_n)
    print_recommendations(movie_name, recommendations, resolved)


def interactive_loop(recommender, top_n):
    """Prompt repeatedly until the user exits."""
    print("Type a film name, or 'quit' to exit.")

    while True:
        try:
            movie_name = input("\nEnter your favourite movie name : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if not movie_name:
            continue
        if movie_name.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            return

        run_query(recommender, movie_name, top_n)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Recommend films similar to one you already like."
    )
    parser.add_argument(
        "movie",
        nargs="?",
        help="Film name to query. Omit for interactive mode.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=config.DEFAULT_TOP_N,
        help="Number of recommendations to return (default: %(default)s).",
    )
    parser.add_argument(
        "--dataset",
        default=config.DATASET_PATH,
        help="Path to movies.csv (default: the copy in the project root).",
    )
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)

    print(BANNER)
    print("Loading dataset and building the similarity model...")

    try:
        recommender = MovieRecommender(dataset_path=args.dataset).fit()
    except FileNotFoundError as error:
        print("Error: {}".format(error))
        return 1

    shapes = recommender.matrix_shapes()
    print(
        "Model ready. {} films, {} vocabulary terms, "
        "{} x {} similarity matrix.".format(
            shapes["tfidf"][0],
            recommender.vocabulary_size(),
            shapes["similarity"][0],
            shapes["similarity"][1],
        )
    )

    if args.movie:
        run_query(recommender, args.movie, args.top)
    else:
        interactive_loop(recommender, args.top)

    return 0


if __name__ == "__main__":
    sys.exit(main())
