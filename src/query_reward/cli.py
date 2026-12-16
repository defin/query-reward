import argparse

from . import db


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m query_reward")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build-db", help="build the seeded SQLite database from the fixed seed")
    args = parser.parse_args(argv)

    if args.command == "build-db":
        receipts, lines = db.build()
        print(f"{db.DB_PATH}: {receipts} receipts, {lines} sales lines")
