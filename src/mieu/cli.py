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
    p_add.add_argument("--t-valid", required=True)

    p_query = sub.add_parser("query", help="Retrieve memories via FTS5 BM25")
    p_query.add_argument("text", type=str)
    p_query.add_argument("--top-k", type=int, default=5)
    p_query.add_argument("--active-only", action="store_true")

    sub.add_parser("stats", help="Show store statistics")

    args = parser.parse_args()
    store = SQLiteMemoryStore(args.db)

    if args.command == "add":
        aid = store.add_atom(
            MemoryAtom(
                entity=args.entity,
                relation=args.relation,
                value=args.value,
                t_valid=args.t_valid,
            )
        )
        print(json.dumps({"atom_id": aid, "status": "added"}))
    elif args.command == "query":
        atoms = store.retrieve(args.text, top_k=args.top_k, active_only=args.active_only)
        print(json.dumps([a.to_dict() for a in atoms], indent=2))
    elif args.command == "stats":
        active = store.list_atoms(active_only=True)
        total = store.list_atoms(active_only=False)
        print(
            json.dumps(
                {
                    "active_atoms": len(active),
                    "total_atoms": len(total),
                    "compact_chars": store.total_compact_chars(),
                },
                indent=2,
            )
        )
    store.close()


if __name__ == "__main__":
    main()
