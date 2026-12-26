import re
import sys
from collections import Counter

from . import catalog, intake, overview, scores


COMMANDS = "check | overview | missing | import <folder> | admit [songs] | passages [songs] | prune | audio | fetch"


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


def isolated_passages(songs, wanted):
    """Check the passages of waiting songs with several guitars in which one plays alone, and say what passes and why the rest doesn't."""
    from .admission import isolated, parts
    waiting = catalog.waiting()
    rows, why = isolated.run(waiting, songs, again=wanted)
    kept = parts.parts()
    print(f"{len(why)} songs with several guitars, {sum(map(bool, why.values()))} of them held back; {len(rows)} passages looked at")
    plain = lambda w: re.sub(r"[-+]?\d+(\.\d+)?%?", "#", w)
    reasons = Counter(plain(w) for r in rows if not why[r["id"]] for w in parts.why_not(r)[:1])
    print("\n".join(f"  {n:4d} fail first: {w}" for w, n in reasons.most_common()))
    print(f"admitted: {len(kept)} guitars of {len({p.song for p in kept.values()})} songs, "
          f"{sum(b - a for p in kept.values() for a, b in p.spans) / 60:.0f} minutes")


def main(cmd="check", *folder):
    if cmd not in [x.split()[0] for x in COMMANDS.split(" | ")] or cmd not in ("admit", "passages") and len(folder) != (cmd == "import"):
        sys.exit(f"python -m benchmark [{COMMANDS}]")
    songs, history = catalog.listed(), scores.load()
    wrong = catalog.problems(songs) + scores.problems(history)
    if wrong:
        sys.exit("\n".join(wrong))
    if cmd == "passages":
        return isolated_passages(songs, folder)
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
        catalog.supplement()
        if wrong := collection.problems(songs, passes.load()):
            sys.exit("\n".join(wrong))
        print(f"{len(songs)} songs and {len(history)} scores: no problems")
        for head, of, order in [("Genre", lambda s: s.genre, catalog.GENRES), *overview.traits(songs)]:
            c = Counter(map(of, songs))
            print(f"{head:15s}", "  ".join(f"{v} {c[v]}" for v in order))


if __name__ == "__main__":
    main(*sys.argv[1:])
