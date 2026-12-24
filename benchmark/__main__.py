import sys
from collections import Counter

from . import catalog, intake, overview, scores


def main(cmd="check", *folder):
    if cmd not in ("check", "overview", "missing", "import", "audio", "fetch") or len(folder) != (cmd == "import"):
        sys.exit("python -m benchmark [check | overview | missing | import <folder> | audio | fetch]")
    songs, history = catalog.load(), scores.load()
    wrong = catalog.problems(songs) + scores.problems(history)
    if wrong:
        sys.exit("\n".join(wrong))
    if cmd == "import":
        songs, lines = intake.take(songs, folder[0])
        print("\n".join(lines) or f"no .gp files in {folder[0]}")
        wrong = catalog.problems(songs)
        if wrong:
            sys.exit("\n".join(["songs.csv not changed:", *wrong]))
        catalog.save(songs)
        print(f"{intake.keep_links(songs)} links taken out of links.txt")
    if cmd in ("overview", "import"):
        overview.FILE.write_text(overview.text(songs, history), encoding="utf-8")
        print("wrote", overview.FILE)
    elif cmd == "audio":
        from . import recordings
        recordings.find_all(songs)
    elif cmd == "fetch":
        from . import recordings
        recordings.fetch()
    elif cmd == "missing":
        for s in songs:
            if not catalog.tab_of(s.id):
                print(s.id)
    else:
        print(f"{len(songs)} songs and {len(history)} scores: no problems")
        for head, of, order in [("Genre", lambda s: s.genre, catalog.GENRES), *overview.traits(songs)]:
            c = Counter(map(of, songs))
            print(f"{head:15s}", "  ".join(f"{v} {c[v]}" for v in order))


if __name__ == "__main__":
    main(*sys.argv[1:])
