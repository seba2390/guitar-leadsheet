import sys
from collections import Counter

from . import catalog, intake, overview, scores


COMMANDS = "check | overview | missing | import <folder> | admit [songs] | prune | audio | fetch"


def admit(songs, wanted):
    """Check these songs, or all whose files or rules are not those of their last check, and say how many pass."""
    from . import recordings
    from .admission import check, passes
    rows = passes.load()
    fresh = lambda sid: catalog.file_of(sid) and not passes.settled(sid, catalog.file_of(sid), recordings.file_of(sid), rows)
    if unknown := set(wanted) - {s.id for s in songs}:
        sys.exit(f"not in songs.csv: {', '.join(sorted(unknown))}")
    check.run([s for s in songs if (s.id in wanted if wanted else fresh(s.id))])
    print(f"{sum(not passes.why_not(s.id, passes.load()) for s in songs)} of {len(songs)} songs pass")


def main(cmd="check", *folder):
    if cmd not in [x.split()[0] for x in COMMANDS.split(" | ")] or cmd != "admit" and len(folder) != (cmd == "import"):
        sys.exit(f"python -m benchmark [{COMMANDS}]")
    songs, history = catalog.listed(), scores.load()
    wrong = catalog.problems(songs) + scores.problems(history)
    if wrong:
        sys.exit("\n".join(wrong))
    if cmd == "import":
        listed = {s.id for s in songs}  # a song that once failed is back when its new file passes
        songs, lines = intake.take(songs + [s for s in catalog.waiting() if s.id not in listed], folder[0])
        print("\n".join(lines) or f"no .gp files in {folder[0]}")
        wrong = catalog.problems(songs)
        if wrong:
            sys.exit("\n".join(["songs.csv not changed:", *wrong]))
        catalog.save(songs)
    if cmd == "admit":
        admit(songs, folder)
    if cmd == "import":
        admit(songs, [])
    if cmd in ("import", "prune"):
        from .admission import check
        songs, lines = check.prune(songs)
        print("\n".join(lines))
        catalog.save(songs)
    if cmd in ("overview", "import", "prune"):
        print("wrote", *overview.write(songs, history), sep="\n  ")
    elif cmd == "audio":
        from . import recordings
        recordings.find_all(songs)
    elif cmd == "fetch":
        from . import recordings
        recordings.fetch()
    elif cmd == "missing":
        for s in songs:
            if not catalog.file_of(s.id):
                print(s.id)
    elif cmd == "check":
        from .admission import collection, passes
        passes.demand([s.id for s in songs], "songs.csv")
        if wrong := collection.problems(songs, passes.load()):
            sys.exit("\n".join(wrong))
        print(f"{len(songs)} songs and {len(history)} scores: no problems")
        for head, of, order in [("Genre", lambda s: s.genre, catalog.GENRES), *overview.traits(songs)]:
            c = Counter(map(of, songs))
            print(f"{head:15s}", "  ".join(f"{v} {c[v]}" for v in order))


if __name__ == "__main__":
    main(*sys.argv[1:])
