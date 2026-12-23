import sys
from collections import Counter

from . import catalog, overview, scores


def main(cmd="check"):
    if cmd not in ("check", "overview", "missing"):
        sys.exit("python -m benchmark [check | overview | missing]")
    songs, history = catalog.load(), scores.load()
    wrong = catalog.problems(songs) + scores.problems(history)
    if wrong:
        sys.exit("\n".join(wrong))
    if cmd == "overview":
        overview.FILE.write_text(overview.text(songs, history), encoding="utf-8")
        print("wrote", overview.FILE)
    elif cmd == "missing":
        for s in songs:
            gone = [e for e in (".gp", ".json") if not (catalog.DATA / f"{s.id}{e}").exists()]
            if gone:
                print(s.id, *gone)
    else:
        print(f"{len(songs)} songs and {len(history)} scores: no problems")
        for head, of, order in [("Genre", lambda s: s.genre, catalog.GENRES), *overview.traits(songs)]:
            c = Counter(map(of, songs))
            print(f"{head:15s}", "  ".join(f"{v} {c[v]}" for v in order))


if __name__ == "__main__":
    main(*sys.argv[1:2])
