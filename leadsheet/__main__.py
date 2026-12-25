"""guitar-leadsheet: recording -> lead sheet (PDF/MIDI/Markdown/JSON).

    python -m leadsheet input/song.mp4 --title "Song"
    python -m leadsheet https://www.youtube.com/watch?v=...

Progress lines start with "n/5" (the app reads them).
"""
import argparse
import json
from pathlib import Path

from . import engine
from .page import render
from .sound import separate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="an audio/video file, or a YouTube / Instagram link")
    ap.add_argument("--title", default=None, help='also "Artist - Title"')
    ap.add_argument("--artist", default=None)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--device", default="cpu", help="Demucs device: cpu, mps or cuda")
    ap.add_argument("--cookies-from-browser", default=None,
                    help="for links that need you signed in (Instagram): chrome, brave, safari, firefox, ...")
    ap.add_argument("--keep-sign-in", type=Path, default=None, metavar="FILE",
                    help="keep a copy of that browser's YouTube and Instagram sign-in in FILE, and use it "
                         "until it no longer works: the browser is then not read for every song")
    ap.add_argument("--separation", default="htdemucs",
                    choices=["htdemucs", "htdemucs_ft", "htdemucs_6s", "none"],
                    help="how the guitar is isolated: Demucs two-stem (default), the fine-tuned "
                         "Demucs (slower), Demucs six-stem guitar (for band recordings) or none")
    ap.add_argument("--detail", default="full", choices=["triads", "sevenths", "full"],
                    help="chord symbols: triads only, up to sevenths, or full extensions")
    ap.add_argument("--meter", default="auto",
                    help="auto, or a fixed 2/4, 3/4, 4/4, 6/8, 9/8, 12/8")
    ap.add_argument("--tuning", default="auto",
                    help='auto, standard, or the six strings from the lowest, like "D A D G B E"')
    ap.add_argument("--capo", default="auto", help="auto, or the fret it is on (0: none)")
    ap.add_argument("--tab", action=argparse.BooleanOptionalAction, default=True,
                    help="every note on a staff with its tab below (default), or --no-tab: a chord chart only")
    ap.add_argument("--opt", action="append", default=[], help="engine option key=value (advanced)")
    args = ap.parse_args()

    info = None
    if separate.is_link(args.input):
        print("1/5 downloading the sound from the link", flush=True)
        sign_in = separate.SignIn(args.cookies_from_browser, args.keep_sign_in)
        info = separate.link_info(args.input, sign_in)
        title = args.title or info.get("title") or info.get("id") or "Song"
        out = args.work / separate.slug(f"{title}-{info.get('id', '')}")
        out.mkdir(parents=True, exist_ok=True)
        source = separate.download(args.input, out, sign_in)
    else:
        source = Path(args.input)
        out = args.work / source.stem
        out.mkdir(parents=True, exist_ok=True)
        title = args.title or source.stem

    title, artist = separate.song_names(title, info)
    if args.artist is not None:
        artist = args.artist
    print("1/5 extracting audio + separating voice / guitar (Demucs)", flush=True)
    try:
        mix = separate.extract_audio(source, out / "mix.wav")
    except SystemExit:
        if separate.is_link(args.input):
            source.unlink(missing_ok=True)  # don't reuse a silent download
        raise
    if args.separation == "none":
        guitar = mix
    else:
        guitar = separate.separate(mix, out / "stems", device=args.device, model=args.separation)["guitar"]

    print("2/5 tempo, beats, key, chords (madmom)", flush=True)
    options = {"detail": args.detail, "meter": args.meter, "separation": args.separation,
               "tuning": args.tuning, "capo": args.capo,
               **dict(o.split("=", 1) for o in args.opt)}
    res = engine.analyze_audio(mix, guitar, out, title, options,
                               progress=lambda m: print(m, flush=True))
    res["meta"]["artist"] = artist
    res["meta"]["source"] = args.input if separate.is_link(args.input) else Path(args.input).name
    res["meta"]["tab"] = bool(args.tab)

    print("5/5 rendering lead sheet (LilyPond)", flush=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1))
    (out / "leadsheet.md").write_text(render.markdown_summary(res))
    (out / "tab.txt").write_text(render.tablature(res))
    (out / "tab.json").write_text(json.dumps(render.tablature_data(res)))  # the app's Tab view
    pdf = render.render_pdf(render.lily_source(res, with_tab=args.tab), out)
    print(f"result: {out}")
    print(f"done: {pdf}\n      {out / 'leadsheet.md'}")


if __name__ == "__main__":
    main()
