"""Command-line interface for MIEU local memory store."""

from __future__ import annotations

import argparse
import json

from mieu.schema import MemoryAtom
from mieu.store import SQLiteMemoryStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="mieu", description="MIEU bi-temporal memory CLI")
    parser.add_argument("--db", type=str, default="mieu.sqlite", help="Path to SQLite store")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Add an atomic memory")
    p_add.add_argument("--entity", default="user")
    p_add.add_argument("--relation", required=True)
    p_add.add_argument("--value", required=True)
