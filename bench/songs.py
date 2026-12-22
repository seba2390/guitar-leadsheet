"""The real-song benchmark: well-known recordings across genres and meters, with
the most trusted Ultimate Guitar chord sheet as reference.

    .venv/bin/python -m bench.songs fetch      # chord sheets + audio into bench/data/songs
    .venv/bin/python -m bench.run --set songs --engine v2

The reference is the top "Chords" version by votes among those rated >= 4.5 with
at least 100 votes. Community sheets are usually right but not always (and
often simplified), so these scores are a sanity check across styles; GuitarSet
is the exact one. Meter and tempo come from the list below. Recordings and
sheets stay local (bench/data is gitignored).
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "data" / "songs"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124 Safari/537.36")

# artist, title, YouTube search, meter (as notated in most sheets), quarter-note-ish BPM
# as a tracker would count the beat (None: don't score tempo), genre
SONGS = [
    ("Bob Dylan", "Knockin On Heavens Door", "Bob Dylan Knockin on Heaven's Door official audio", "4/4", 69, "folk rock"),
    ("Oasis", "Wonderwall", "Oasis Wonderwall official audio", "4/4", 87, "britpop"),
    ("The Animals", "House Of The Rising Sun", "The Animals House of the Rising Sun 1964 audio", "6/8", None, "blues rock"),
    ("Ed Sheeran", "Perfect", "Ed Sheeran Perfect official audio", "6/8", None, "pop ballad"),
    ("Eagles", "Hotel California", "Eagles Hotel California 2013 remaster audio", "4/4", 75, "rock"),
    ("Ben E. King", "Stand By Me", "Ben E. King Stand By Me audio", "4/4", 118, "soul"),
    ("Bill Withers", "Aint No Sunshine", "Bill Withers Ain't No Sunshine official audio", "4/4", 78, "soul"),
    ("Radiohead", "Creep", "Radiohead Creep official audio", "4/4", 92, "alt rock"),
    ("Jason Mraz", "Im Yours", "Jason Mraz I'm Yours official audio", "4/4", 151, "pop reggae"),
    ("Simon & Garfunkel", "Scarborough Fair", "Simon Garfunkel Scarborough Fair Canticle audio", "3/4", None, "folk"),
    ("Santana", "Oye Como Va", "Santana Oye Como Va official audio", "4/4", 126, "latin rock"),
    ("Lynyrd Skynyrd", "Sweet Home Alabama", "Lynyrd Skynyrd Sweet Home Alabama audio", "4/4", 98, "southern rock"),
    ("Elvis Presley", "Cant Help Falling In Love", "Elvis Presley Can't Help Falling in Love audio", "6/8", None, "ballad"),
    ("Fleetwood Mac", "Landslide", "Fleetwood Mac Landslide official audio", "4/4", None, "folk"),
    ("Antonio Carlos Jobim", "The Girl From Ipanema", "Getz Gilberto The Girl from Ipanema audio", "4/4", None, "bossa nova"),
    ("Pink Floyd", "Wish You Were Here", "Pink Floyd Wish You Were Here 2011 remaster", "4/4", 61, "rock"),
    ("John Denver", "Take Me Home Country Roads", "John Denver Take Me Home Country Roads official audio", "4/4", 82, "country"),
    ("Jeff Buckley", "Hallelujah", "Jeff Buckley Hallelujah official audio", "6/8", None, "ballad"),
]

# Recordings that are essentially one acoustic guitar and a voice: the closest
# thing to a phone video of someone playing.
ACOUSTIC = [
    ("Eric Clapton", "Tears In Heaven", "Eric Clapton Tears in Heaven Unplugged audio", "4/4", 80, "acoustic"),
    ("Tracy Chapman", "Fast Car", "Tracy Chapman Fast Car official audio", "4/4", 104, "acoustic"),
    ("Kansas", "Dust In The Wind", "Kansas Dust in the Wind official audio", "4/4", 97, "acoustic"),
    ("Bob Dylan", "Blowin In The Wind", "Bob Dylan Blowin' in the Wind official audio", "4/4", None, "acoustic"),
    ("Neil Young", "Heart Of Gold", "Neil Young Heart of Gold official audio", "4/4", 85, "acoustic"),
    ("Plain White Ts", "Hey There Delilah", "Plain White T's Hey There Delilah official audio", "4/4", 104, "acoustic"),
    ("Jack Johnson", "Banana Pancakes", "Jack Johnson Banana Pancakes official audio", "4/4", None, "acoustic"),
    ("Simon & Garfunkel", "The Sound Of Silence", "Simon Garfunkel The Sound of Silence acoustic 1964 Wednesday Morning 3 AM", "4/4", None, "acoustic"),
    ("Bob Dylan", "The Times They Are A Changin", "Bob Dylan The Times They Are A-Changin' official audio", "3/4", None, "acoustic"),
    ("John Denver", "Annies Song", "John Denver Annie's Song official audio", "3/4", None, "acoustic"),
    ("Ed Sheeran", "Thinking Out Loud", "Ed Sheeran Thinking Out Loud acoustic live", "4/4", 79, "acoustic"),
    ("Passenger", "Let Her Go", "Passenger Let Her Go official audio", "4/4", 75, "acoustic"),
]


# A wider spread, added after the first two sets: jazz and bossa, blues, funk and
# neo-soul, Latin, metal, open and dropped tunings, odd meters, recent pop and
# indie, and songs not in English. Meter None: not scored (no clear consensus).
WIDE = [
    ("Frank Sinatra", "Fly Me To The Moon", "Frank Sinatra Fly Me To The Moon official audio", "4/4", None, "jazz"),
    ("Norah Jones", "Dont Know Why", "Norah Jones Don't Know Why official video", "4/4", None, "jazz pop"),
    ("Eva Cassidy", "Autumn Leaves", "Eva Cassidy Autumn Leaves", None, None, "jazz"),
    ("Joao Gilberto", "Chega De Saudade", "Joao Gilberto Chega de Saudade 1959", "4/4", None, "bossa nova"),
    ("Antonio Carlos Jobim", "Corcovado", "Joao Gilberto Corcovado Getz Gilberto", "4/4", None, "bossa nova"),
    ("Stevie Ray Vaughan", "Pride And Joy", "Stevie Ray Vaughan Pride and Joy official audio", "4/4", None, "blues"),
    ("B.B. King", "The Thrill Is Gone", "BB King The Thrill Is Gone official audio", "4/4", None, "blues"),
    ("Eric Clapton", "Before You Accuse Me", "Eric Clapton Before You Accuse Me unplugged", "4/4", None, "blues"),
    ("Stevie Wonder", "Isnt She Lovely", "Stevie Wonder Isn't She Lovely audio", "4/4", None, "soul"),
    ("Childish Gambino", "Redbone", "Childish Gambino Redbone official audio", "4/4", None, "neo-soul"),
    ("Red Hot Chili Peppers", "Snow Hey Oh", "Red Hot Chili Peppers Snow (Hey Oh) official audio", "4/4", None, "funk rock"),
    ("Bill Withers", "Lovely Day", "Bill Withers Lovely Day official audio", "4/4", None, "soul"),
    ("Amy Winehouse", "Valerie", "Amy Winehouse Valerie Mark Ronson official audio", "4/4", None, "soul"),
    ("John Mayer", "Gravity", "John Mayer Gravity official audio", "6/8", None, "blues pop"),
    ("Daniel Caesar", "Get You", "Daniel Caesar Get You official audio", "4/4", None, "r&b"),
    ("Gipsy Kings", "Bamboleo", "Gipsy Kings Bamboleo official audio", "4/4", None, "rumba flamenca"),
    ("Buena Vista Social Club", "Chan Chan", "Buena Vista Social Club Chan Chan", "4/4", None, "son cubano"),
    ("Manu Chao", "Clandestino", "Manu Chao Clandestino official audio", "4/4", None, "latin folk"),
    ("Juanes", "A Dios Le Pido", "Juanes A Dios Le Pido official audio", "4/4", None, "latin pop"),
    ("Metallica", "Nothing Else Matters", "Metallica Nothing Else Matters official audio", "6/8", None, "metal"),
    ("Nirvana", "Smells Like Teen Spirit", "Nirvana Smells Like Teen Spirit official audio", "4/4", None, "grunge"),
    ("Foo Fighters", "Everlong", "Foo Fighters Everlong official audio", "4/4", None, "alt rock"),
    ("AC/DC", "Highway To Hell", "AC/DC Highway to Hell official audio", "4/4", None, "hard rock"),
    ("Guns N Roses", "Sweet Child O Mine", "Guns N' Roses Sweet Child O' Mine official audio", "4/4", None, "hard rock"),
    ("Nick Drake", "Pink Moon", "Nick Drake Pink Moon", "4/4", None, "folk (open tuning)"),
    ("Joni Mitchell", "Big Yellow Taxi", "Joni Mitchell Big Yellow Taxi official audio", "4/4", None, "folk (open tuning)"),
    ("Led Zeppelin", "Going To California", "Led Zeppelin Going to California remaster", "4/4", None, "folk rock (double drop D)"),
    ("The Rolling Stones", "Honky Tonk Women", "Rolling Stones Honky Tonk Women official audio", "4/4", None, "rock (open G)"),
    ("Jose Gonzalez", "Heartbeats", "Jose Gonzalez Heartbeats official", "4/4", None, "indie folk"),
    ("Pink Floyd", "Money", "Pink Floyd Money 2011 remaster", "7/4", None, "odd meter"),
    ("Peter Gabriel", "Solsbury Hill", "Peter Gabriel Solsbury Hill official audio", "7/4", None, "odd meter"),
    ("Sting", "Seven Days", "Sting Seven Days official audio", "5/4", None, "odd meter"),
    ("The Beatles", "Norwegian Wood", "The Beatles Norwegian Wood remastered", "3/4", None, "waltz"),
    ("Chris Stapleton", "Tennessee Whiskey", "Chris Stapleton Tennessee Whiskey official audio", "6/8", None, "country soul"),
    ("Sam Cooke", "A Change Is Gonna Come", "Sam Cooke A Change Is Gonna Come official audio", "6/8", None, "soul"),
    ("Dolly Parton", "Jolene", "Dolly Parton Jolene official audio", "4/4", None, "country"),
    ("Johnny Cash", "Ring Of Fire", "Johnny Cash Ring of Fire official audio", "4/4", None, "country"),
    ("Phoebe Bridgers", "Motion Sickness", "Phoebe Bridgers Motion Sickness official audio", "4/4", None, "indie"),
    ("Arctic Monkeys", "Do I Wanna Know", "Arctic Monkeys Do I Wanna Know official audio", "4/4", None, "indie rock"),
    ("Tame Impala", "The Less I Know The Better", "Tame Impala The Less I Know The Better official audio", "4/4", None, "psych pop"),
    ("Vance Joy", "Riptide", "Vance Joy Riptide official audio", "4/4", None, "indie pop"),
    ("Harry Styles", "Watermelon Sugar", "Harry Styles Watermelon Sugar official audio", "4/4", None, "pop"),
    ("Billie Eilish", "Happier Than Ever", "Billie Eilish Happier Than Ever official audio", None, None, "pop"),
    ("Taylor Swift", "Love Story", "Taylor Swift Love Story official audio", "4/4", None, "country pop"),
    ("Extreme", "More Than Words", "Extreme More Than Words official audio", "4/4", None, "acoustic rock"),
    ("Simon & Garfunkel", "The Boxer", "Simon Garfunkel The Boxer audio", "4/4", None, "folk"),
    ("Bob Marley", "Redemption Song", "Bob Marley Redemption Song official audio", "4/4", None, "reggae folk"),
    ("Bob Marley", "Three Little Birds", "Bob Marley Three Little Birds official audio", "4/4", None, "reggae"),
    ("Edith Piaf", "La Vie En Rose", "Edith Piaf La Vie en Rose 1947", "4/4", None, "chanson"),
    ("Zaz", "Je Veux", "Zaz Je veux clip officiel", "4/4", None, "chanson"),
    ("Caetano Veloso", "Leaozinho", "Caetano Veloso Leaozinho", "4/4", None, "mpb"),
    ("Kyu Sakamoto", "Sukiyaki", "Kyu Sakamoto Ue o Muite Arukou", "4/4", None, "kayokyoku"),
]


# Never tuned on: added on 2026-12-22 to check that what was chosen on the sets
# above holds on songs the engine has not seen. Score it, don't decide on it.
HELDOUT = [
    ("Fleetwood Mac", "Dreams", "Fleetwood Mac Dreams official audio", "4/4", 120, "soft rock"),
    ("Green Day", "Good Riddance", "Green Day Good Riddance official audio", "4/4", 95, "acoustic punk"),
    ("Oasis", "Dont Look Back In Anger", "Oasis Dont Look Back In Anger official audio", "4/4", 82, "britpop"),
    ("The Beatles", "Let It Be", "The Beatles Let It Be official audio", "4/4", 72, "piano ballad"),
    ("The Beatles", "Hey Jude", "The Beatles Hey Jude official audio", "4/4", None, "pop rock"),
    ("The Beatles", "Yesterday", "The Beatles Yesterday official audio", "4/4", None, "acoustic"),
    ("The Beatles", "Blackbird", "The Beatles Blackbird official audio", None, None, "fingerstyle"),
    ("The Beatles", "Here Comes The Sun", "The Beatles Here Comes The Sun official audio", None, None, "folk rock"),
    ("Cat Stevens", "Father And Son", "Cat Stevens Father And Son official audio", "4/4", None, "folk"),
    ("Cat Stevens", "Wild World", "Cat Stevens Wild World official audio", "4/4", None, "folk"),
    ("Leonard Cohen", "Suzanne", "Leonard Cohen Suzanne official audio", "4/4", None, "folk"),
    ("Don McLean", "Vincent", "Don McLean Vincent official audio", "4/4", None, "fingerstyle"),
    ("Johnny Cash", "Hurt", "Johnny Cash Hurt official audio", "4/4", None, "acoustic"),
    ("Bon Iver", "Skinny Love", "Bon Iver Skinny Love official audio", "4/4", None, "indie folk"),
    ("Mumford & Sons", "I Will Wait", "Mumford & Sons I Will Wait official audio", "4/4", None, "folk rock"),
    ("The Lumineers", "Ho Hey", "The Lumineers Ho Hey official audio", "4/4", None, "folk pop"),
    ("Damien Rice", "The Blowers Daughter", "Damien Rice The Blowers Daughter official audio", None, None, "acoustic"),
    ("James Taylor", "Fire And Rain", "James Taylor Fire And Rain official audio", "4/4", None, "folk"),
    ("Carole King", "Youve Got A Friend", "Carole King Youve Got A Friend official audio", "4/4", None, "soft rock"),
    ("Elton John", "Your Song", "Elton John Your Song official audio", "4/4", None, "piano ballad"),
    ("Elton John", "Tiny Dancer", "Elton John Tiny Dancer official audio", "4/4", None, "soft rock"),
    ("Van Morrison", "Brown Eyed Girl", "Van Morrison Brown Eyed Girl official audio", "4/4", None, "rock"),
    ("Van Morrison", "Into The Mystic", "Van Morrison Into The Mystic official audio", "4/4", None, "soul folk"),
    ("Tom Petty", "Free Fallin", "Tom Petty Free Fallin official audio", "4/4", None, "rock"),
    ("Tom Petty", "Wildflowers", "Tom Petty Wildflowers official audio", "4/4", None, "acoustic"),
    ("Bruce Springsteen", "Im On Fire", "Bruce Springsteen Im On Fire official audio", "4/4", None, "rock"),
    ("R.E.M.", "Losing My Religion", "R.E.M. Losing My Religion official audio", "4/4", 126, "alt rock"),
    ("R.E.M.", "Everybody Hurts", "R.E.M. Everybody Hurts official audio", "6/8", None, "ballad"),
    ("Nirvana", "Come As You Are", "Nirvana Come As You Are official audio", "4/4", 120, "grunge"),
    ("Pearl Jam", "Black", "Pearl Jam Black official audio", "4/4", None, "grunge"),
    ("U2", "With Or Without You", "U2 With Or Without You official audio", "4/4", 110, "rock"),
    ("Coldplay", "Yellow", "Coldplay Yellow official audio", "4/4", 87, "alt rock"),
    ("Coldplay", "The Scientist", "Coldplay The Scientist official audio", "4/4", 74, "piano ballad"),
    ("Radiohead", "Karma Police", "Radiohead Karma Police official audio", "4/4", None, "alt rock"),
    ("Radiohead", "No Surprises", "Radiohead No Surprises official audio", "4/4", None, "alt rock"),
    ("The Cranberries", "Zombie", "The Cranberries Zombie official audio", "4/4", 84, "alt rock"),
    ("The Cranberries", "Linger", "The Cranberries Linger official audio", "4/4", None, "alt pop"),
    ("Goo Goo Dolls", "Iris", "Goo Goo Dolls Iris official audio", None, None, "rock ballad"),
    ("Adele", "Someone Like You", "Adele Someone Like You official audio", "4/4", None, "piano ballad"),
    ("John Legend", "All Of Me", "John Legend All Of Me official audio", "4/4", None, "piano ballad"),
    ("Hozier", "Cherry Wine", "Hozier Cherry Wine official audio", None, None, "fingerstyle"),
    ("George Ezra", "Budapest", "George Ezra Budapest official audio", "4/4", None, "pop"),
    ("Lady Gaga", "Shallow", "Lady Gaga Shallow official audio", "4/4", None, "pop"),
    ("Bill Withers", "Lean On Me", "Bill Withers Lean On Me official audio", "4/4", None, "soul"),
    ("Otis Redding", "Sittin On The Dock Of The Bay", "Otis Redding Sittin On The Dock Of The Bay official audio", "4/4", 104, "soul"),
    ("Al Green", "Lets Stay Together", "Al Green Lets Stay Together official audio", "4/4", None, "soul"),
    ("The Temptations", "My Girl", "The Temptations My Girl official audio", "4/4", 104, "soul"),
    ("Percy Sledge", "When A Man Loves A Woman", "Percy Sledge When A Man Loves A Woman official audio", "6/8", None, "soul"),
    ("Bob Marley", "No Woman No Cry", "Bob Marley No Woman No Cry official audio", "4/4", None, "reggae"),
    ("Bob Marley", "Is This Love", "Bob Marley Is This Love official audio", "4/4", None, "reggae"),
    ("Jimmy Cliff", "The Harder They Come", "Jimmy Cliff The Harder They Come official audio", "4/4", None, "reggae"),
    ("Willie Nelson", "Blue Eyes Crying In The Rain", "Willie Nelson Blue Eyes Crying In The Rain official audio", "4/4", None, "country"),
    ("Hank Williams", "Im So Lonesome I Could Cry", "Hank Williams Im So Lonesome I Could Cry official audio", "3/4", None, "country waltz"),
    ("Garth Brooks", "Friends In Low Places", "Garth Brooks Friends In Low Places official audio", "4/4", None, "country"),
    ("Patsy Cline", "Crazy", "Patsy Cline Crazy official audio", "4/4", None, "country"),
    ("Luke Combs", "Beautiful Crazy", "Luke Combs Beautiful Crazy official audio", None, None, "country"),
    ("Zach Bryan", "Something In The Orange", "Zach Bryan Something In The Orange official audio", None, None, "country folk"),
    ("Creedence Clearwater Revival", "Have You Ever Seen The Rain", "Creedence Clearwater Revival Have You Ever Seen The Rain official audio", "4/4", 116, "rock"),
    ("Creedence Clearwater Revival", "Bad Moon Rising", "Creedence Clearwater Revival Bad Moon Rising official audio", "4/4", None, "rock"),
    ("Neil Young", "Harvest Moon", "Neil Young Harvest Moon official audio", "4/4", None, "folk rock"),
    ("Neil Young", "Old Man", "Neil Young Old Man official audio", "4/4", None, "folk rock"),
    ("Jimi Hendrix", "Hey Joe", "Jimi Hendrix Hey Joe official audio", "4/4", None, "blues rock"),
    ("Jimi Hendrix", "Little Wing", "Jimi Hendrix Little Wing official audio", "4/4", None, "blues rock"),
    ("Led Zeppelin", "Stairway To Heaven", "Led Zeppelin Stairway To Heaven official audio", "4/4", None, "rock"),
    ("Scorpions", "Wind Of Change", "Scorpions Wind Of Change official audio", "4/4", None, "hard rock"),
    ("Metallica", "The Unforgiven", "Metallica The Unforgiven official audio", None, None, "metal"),
    ("Green Day", "Boulevard Of Broken Dreams", "Green Day Boulevard Of Broken Dreams official audio", "4/4", None, "punk rock"),
    ("Blink 182", "I Miss You", "Blink 182 I Miss You official audio", "4/4", None, "punk pop"),
    ("The Police", "Every Breath You Take", "The Police Every Breath You Take official audio", "4/4", 117, "new wave"),
    ("The Police", "Roxanne", "The Police Roxanne official audio", "4/4", None, "new wave"),
    ("David Bowie", "Space Oddity", "David Bowie Space Oddity official audio", "4/4", None, "rock"),
    ("Louis Armstrong", "What A Wonderful World", "Louis Armstrong What A Wonderful World official audio", None, None, "jazz ballad"),
    ("Frank Sinatra", "The Way You Look Tonight", "Frank Sinatra The Way You Look Tonight official audio", "4/4", None, "jazz"),
    ("Ella Fitzgerald", "Summertime", "Ella Fitzgerald Summertime official audio", "4/4", None, "jazz"),
    ("Antonio Carlos Jobim", "Wave", "Antonio Carlos Jobim Wave official audio", "4/4", None, "bossa nova"),
    ("Antonio Carlos Jobim", "Desafinado", "Antonio Carlos Jobim Desafinado official audio", "4/4", None, "bossa nova"),
    ("Astrud Gilberto", "Agua De Beber", "Astrud Gilberto Agua De Beber official audio", "4/4", None, "bossa nova"),
    ("Ritchie Valens", "La Bamba", "Ritchie Valens La Bamba official audio", "4/4", None, "latin rock"),
    ("Luis Fonsi", "Despacito", "Luis Fonsi Despacito official audio", "4/4", 89, "latin pop"),
    ("Mercedes Sosa", "Gracias A La Vida", "Mercedes Sosa Gracias A La Vida official audio", None, None, "latin folk"),
    ("Jacques Brel", "Ne Me Quitte Pas", "Jacques Brel Ne Me Quitte Pas official audio", None, None, "chanson"),
    ("Stevie Wonder", "Superstition", "Stevie Wonder Superstition official audio", "4/4", 100, "funk"),
    ("Daft Punk", "Get Lucky", "Daft Punk Get Lucky official audio", "4/4", 116, "disco funk"),
    ("Ed Sheeran", "The A Team", "Ed Sheeran The A Team official audio", "4/4", None, "acoustic"),
    ("Ed Sheeran", "Photograph", "Ed Sheeran Photograph official audio", "4/4", None, "pop"),
    ("Taylor Swift", "Cardigan", "Taylor Swift Cardigan official audio", "4/4", None, "indie folk"),
    ("Billie Eilish", "Ocean Eyes", "Billie Eilish Ocean Eyes official audio", "4/4", None, "pop"),
    ("Mac Demarco", "My Kind Of Woman", "Mac Demarco My Kind Of Woman official audio", None, None, "indie"),
    ("Cigarettes After Sex", "Apocalypse", "Cigarettes After Sex Apocalypse official audio", "4/4", None, "dream pop"),
    ("Arctic Monkeys", "I Wanna Be Yours", "Arctic Monkeys I Wanna Be Yours official audio", "4/4", None, "indie rock"),
    ("Arctic Monkeys", "505", "Arctic Monkeys 505 official audio", "4/4", None, "indie rock"),
    ("Tracy Chapman", "Baby Can I Hold You", "Tracy Chapman Baby Can I Hold You official audio", "4/4", None, "acoustic"),
]


def _get(url):
    import ssl
    import certifi
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(req, timeout=30, context=ctx) as r:
        return r.read().decode("utf-8", "replace")


def _store(page):
    m = re.search(r'class="js-store" data-content="([^"]*)"', page)
    return json.loads(html.unescape(m.group(1)))["store"]["page"]["data"]


def _norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower().replace("'", ""))


def best_sheet(artist, title, min_votes=100, min_rating=4.5):
    q = urllib.parse.quote(f"{artist} {title}")
    data = _store(_get(f"https://www.ultimate-guitar.com/search.php?search_type=title&value={q}"))
    res = [r for r in data["results"] if r.get("type") == "Chords" and (r.get("votes") or 0) >= min_votes
           and (r.get("rating") or 0) >= min_rating
           and artist.split()[-1].lower() in r.get("artist_name", "").lower()
           and _norm(r.get("song_name", "")).startswith(_norm(title))]
    if not res:
        return None
    best = max(res, key=lambda r: r["votes"])
    tab = _store(_get(best["tab_url"]))
    view = tab["tab_view"]
    meta = view.get("meta") or {}
    return {"url": best["tab_url"], "rating": best["rating"], "votes": best["votes"],
            "tonality": tab["tab"].get("tonality_name") or best.get("tonality_name") or "",
            "capo": int(meta.get("capo") or 0),
            "tuning": (meta.get("tuning") or {}).get("value", "E A D G B E"),
            "content": view["wiki_tab"]["content"]}


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def fetch(only=None):
    import yt_dlp
    ROOT.mkdir(parents=True, exist_ok=True)
    for group, songs in (("band", SONGS), ("acoustic", ACOUSTIC), ("wide", WIDE), ("heldout", HELDOUT)):
        if only and group != only:
            continue
        for artist, title, query, meter, bpm, genre in songs:
            try:
                _fetch_one(yt_dlp, group, artist, title, query, meter, bpm, genre)
            except Exception as e:  # network, removed video, layout change: skip it
                print(f"!! {title}: {str(e)[:200]}", flush=True)


def _fetch_one(yt_dlp, group, artist, title, query, meter, bpm, genre):
    d = ROOT / slug(f"{artist} {title}")
    d.mkdir(exist_ok=True)
    if not (d / "sheet.json").exists():
        sheet = best_sheet(artist, title)
        if not sheet:
            print(f"!! {title}: no trusted sheet", flush=True)
            return
        (d / "sheet.json").write_text(json.dumps(sheet))
        time.sleep(1.5)
    sheet = json.loads((d / "sheet.json").read_text())
    if not list(d.glob("download.*")):
        opts = {"format": "bestaudio/best", "quiet": True, "no_warnings": True, "noplaylist": True,
                "noprogress": True, "outtmpl": str(d / "download.%(ext)s"), "default_search": "ytsearch1",
                # the song, not an album or a live medley
                "match_filter": yt_dlp.utils.match_filter_func("duration < 600")}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(query, download=True)
            if "entries" in info:
                info = info["entries"][0]
            (d / "youtube.json").write_text(json.dumps(
                {"url": info.get("webpage_url"), "title": info.get("title"), "duration": info.get("duration")}))
    truth = {"artist": artist, "title": title, "meter": meter, "bpm": bpm, "genre": genre, "set": group,
             **{k: sheet[k] for k in ("url", "rating", "votes", "tonality", "capo", "tuning")},
             "chords": sheet_chords(sheet)}
    (d / "truth.json").write_text(json.dumps(truth, indent=1))
    yt = json.loads((d / "youtube.json").read_text()) if (d / "youtube.json").exists() else {}
    print(f"{title:32s} capo {sheet['capo']}  key {sheet['tonality']:4s} votes {sheet['votes']:6d} "
          f"tuning {sheet['tuning']:12s} {len(truth['chords'])} chords   {yt.get('url')}  {yt.get('title')}", flush=True)


# ---------------------------------------------------------------- parsing

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CHORD_RE = re.compile(r"^([A-G])([#b]?)([^/]*)(?:/([A-G][#b]?))?$")


def parse_chord(sym):
    """'F#m7/C#' -> (root pc, quality text, bass pc or None)."""
    m = CHORD_RE.match(sym.strip())
    if not m:
        return None
    root = (NOTE[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12
    bass = None
    if m.group(4):
        b = m.group(4)
        bass = (NOTE[b[0]] + {"#": 1, "b": -1}.get(b[1:], 0)) % 12
    return root, m.group(3), bass


def tuning_offset(tuning):
    """Semitones the strings sound from standard: 'Eb Ab Db Gb Bb Eb' -> -1."""
    names = (tuning or "").replace(",", " ").split()
    if len(names) != 6:
        return 0
    p = parse_chord(names[-1])
    if not p:
        return 0
    off = (p[0] - 4 + 6) % 12 - 6
    return off if off in (-1, -2, 1) else 0


def sheet_chords(sheet):
    """Chord symbols in reading order, transposed to sounding pitch (capo, tuning)."""
    out = []
    for sym in re.findall(r"\[ch\](.*?)\[/ch\]", sheet["content"]):
        p = parse_chord(sym)
        if p:
            r, q, b = p
            c = sheet.get("capo", 0) + tuning_offset(sheet.get("tuning"))
            out.append([(r + c) % 12, q, None if b is None else (b + c) % 12])
    return out


MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)


def sounding_key(truth):
    """The sheet's key at sounding pitch: (tonic pitch class, 'major'/'minor'), or None.
    Ultimate Guitar's tonality names the key of the chord shapes on some sheets
    (as played with the capo, or in a lowered tuning) and the sounding key on
    others; whichever of the two the sheet's chords fit is the one meant."""
    p = parse_chord(truth.get("tonality") or "")
    if not p:
        return None
    r, q, _ = p
    minor = family(q) == "min"
    shift = truth.get("capo", 0) + tuning_offset(truth.get("tuning"))
    if truth.get("key_is_shape"):
        return (r + shift) % 12, "minor" if minor else "major"
    if shift % 12 == 0:
        return r, "minor" if minor else "major"
    chords = truth.get("chords") or []  # sounding

    def fit(tonic):  # chords whose root and third the scale has
        major = (tonic + 3) % 12 if minor else tonic
        n = 0.0
        for r, q, _ in chords:
            deg = (r - major) % 12
            if deg in MAJOR_SCALE:
                fam = family(q)
                want = "min" if deg in (2, 4, 9) else "other" if deg == 11 else "maj"
                n += 1.0 if fam == want or fam == "other" else 0.4
        return n

    best = max((r, (r + shift) % 12), key=fit)
    return best, "minor" if minor else "major"


def family(q):
    """Quality text (UG or ours) -> 'maj' / 'min' / 'other' (majmin reduction)."""
    q = q.replace("(", "").replace(")", "")
    if q.startswith("m") and not q.startswith("maj"):
        return "min" if "b5" not in q else "other"
    if q.startswith(("dim", "aug", "sus", "5", "+", "°", "ø")) or q in ("5",):
        return "other"
    return "maj"


def seventh(q):
    q = q.replace("(", "").replace(")", "")
    if "maj7" in q or "maj9" in q or "M7" in q:
        return "maj7"
    if re.search(r"(^|[^a-z])(7|9|11|13)", q) or q.startswith(("7", "9", "13", "11")) or "m7" in q:
        return "7"
    if "6" in q:
        return "6"
    return ""


def score_song(truth, res):
    """Vocabulary and transition agreement with the sheet, key, meter, tempo."""
    ug = truth["chords"]
    ug_mm = [(r, family(q)) for r, q, b in ug]
    ug_7 = [(r, family(q), seventh(q)) for r, q, b in ug]
    est = res["segments"]
    est_mm = [(s["root"], family(s["quality"])) for s in est]
    est_7 = [(s["root"], family(s["quality"]), seventh(s["quality"])) for s in est]
    est_w = [s["end"] - s["start"] for s in est]

    def vocab_f1(ref, hyp, w):
        rc = Counter(ref)
        ref_set = {c for c, n in rc.items() if n >= max(2, 0.03 * len(ref))} or set(rc)
        hc = Counter()
        for c, x in zip(hyp, w):
            hc[c] += x
        tot = sum(hc.values()) or 1
        hyp_set = {c for c, x in hc.items() if x >= 0.03 * tot}
        tp = len(ref_set & hyp_set)
        p = tp / len(hyp_set) if hyp_set else 0
        r = tp / len(ref_set) if ref_set else 0
        # share of the recording's time on chords the sheet uses at all
        covered = sum(x for c, x in hc.items() if c in set(rc)) / tot
        return (2 * p * r / (p + r) if p + r else 0.0), covered

    def transitions(seq):
        out = set()
        for a, b in zip(seq, seq[1:]):
            if a != b:
                out.add((a, b))
        return out

    # a recording pitched away from the sheet (tuned down, a live version in
    # another key): the transposition that fits best, to tell that apart from
    # wrong chords
    shift_cov = []
    for t in range(12):
        shifted = [((r + t) % 12, f) for r, f in est_mm]
        shift_cov.append(vocab_f1(ug_mm, shifted, est_w)[1])
    best_t = int(np.argmax(shift_cov))
    pitched = best_t != 0 and shift_cov[best_t] > shift_cov[0] + 0.3
    if pitched:  # score the chords as the recording has them, moved to the sheet's key
        est_mm = [((r + best_t) % 12, f) for r, f in est_mm]
        est_7 = [((r + best_t) % 12, f, sv) for r, f, sv in est_7]
    f_mm, cov_mm = vocab_f1(ug_mm, est_mm, est_w)
    f_7, cov_7 = vocab_f1(ug_7, est_7, est_w)
    tr_ref, tr_est = transitions(ug_mm), transitions(est_mm)
    tp = len(tr_ref & tr_est)
    tr_p = tp / len(tr_est) if tr_est else 0
    tr_r = tp / len(tr_ref) if tr_ref else 0
    sc = {"vocab_majmin_f1": f_mm, "time_on_sheet_chords": cov_mm, "vocab_sevenths_f1": f_7,
          "time_on_sheet_chords_7": cov_7,
          "transition_f1": 2 * tr_p * tr_r / (tr_p + tr_r) if tr_p + tr_r else 0.0,
          "transition_p": tr_p, "transition_r": tr_r,
          "time_on_sheet_chords_any_key": shift_cov[best_t],
          "pitched_away": float(pitched)}
    # key: the sheet's tonality (sounding), compared on tonic + major/minor
    sk = sounding_key(truth)
    if sk:
        r, mode = sk
        if sc["pitched_away"]:  # the recording's key is the sheet's, moved as its chords are
            r = (r - best_t) % 12
        PCN = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        from . import metrics
        sc.update(metrics.key_scores(f"{PCN[r]} {mode}", res["key"]))
    if truth.get("meter"):
        same = {"6/8": "12/8"}  # the same compound feel, written in bars of 2 or 4
        sc["meter_acc"] = float(same.get(res.get("meter_label"), res.get("meter_label"))
                                == same.get(truth["meter"], truth["meter"]))
    if truth.get("bpm"):
        from . import metrics
        sc.update(metrics.tempo_scores(truth["bpm"], res["bpm"]))
    sc["seconds"] = res.get("seconds", float("nan"))
    return sc


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        fetch(sys.argv[2] if len(sys.argv) > 2 else None)
