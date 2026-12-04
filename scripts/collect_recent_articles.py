"""Recover game notes and matchup previews published on official NBA team websites."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import gzip
import hashlib
import html
import json
import re
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

from capture_pregame_notes import DEST, atomic_save, fetch, preserve, slate_lock
from collect_notes_v2 import CONFIG_PATH, blocks_text, records_before
from collect_pilot import iso, normalize_game, stamp
from postgame_screen import postgame_flags
from validate_notes_v2 import article_state, inline_text

DIRECTORY = DEST.parent / "recent_notes"
TITLE = re.compile(r"\bpreview\b|\bgame notes\b|^Nuggets (?:play|take on|host|look to|conclude).*\b", re.I)
NICKNAMES = {"CLE": ["Cavs"], "DEN": ["Nugs"], "DAL": ["Mavs"], "PHI": ["Sixers"],
             "MIN": ["Wolves"], "POR": ["Blazers"], "GSW": ["Dubs"]}
SITE = {"DAL": "mavs", "PHI": "sixers", "CHA": "hornets", "POR": "blazers"}
SLUGS = {team: slug for slug, team in json.loads(CONFIG_PATH.read_text())["slugs"].items()}
EXTRA_FEEDS = {"NYK": "category/game-notes", "POR": "tag/preview", "DEN": "category/game-preview",
               "DAL": "category/inside-report", "GSW": "category/gameday", "BOS": "tag/game-preview"}


def article_body(team, item):
    """Prefer the team's labeled scouting notes. Keep other previews identifiable by genre."""
    blocks = [b for b in item.get("contentExpanded") or [] if b["type"] in {"heading", "paragraph", "list", "table"}]
    if "game notes" in item["title"].lower():
        return "game_notes", blocks_text(blocks)
    labels = {"PHX": {"Series Notes", "Notes"}, "LAC": {"FIVE THINGS TO KNOW"},
              "IND": {"Noteworthy"}}
    parts = []
    if team in labels:
        inside = False
        for block in blocks:
            if block["type"] == "heading":
                inside = blocks_text([block]).strip() in labels[team]
            if inside:
                parts.append(block)
    elif team == "ORL":
        parts = [b for b in blocks if b["type"] == "paragraph"
                 and re.match(r"^(?:IN AND OUT|KEY STATS?):", inline_text(b.get("html") or ""), re.I)]
    elif team == "PHI":
        inside = False
        for block in blocks:
            line = blocks_text([block]).strip()
            if re.match(r"By The Numbers$|Here are the RAV4 Things to Know", line, re.I):
                inside = True
            if inside and re.search(r"^(Tonight.s Uniforms|Injury Report|How to Watch)", line, re.I):
                break
            if inside:
                parts.append(block)
    elif team == "GSW":
        for i, block in enumerate(blocks):
            if re.match(r"^COMPELLING NOTE:", blocks_text([block]), re.I):
                parts.append(block)
                if i + 1 < len(blocks) and re.match(r"^[\w ]{2,24}:", blocks_text([blocks[i + 1]])):
                    parts.append(blocks[i + 1])
    if parts:
        section = html.unescape(blocks_text(parts))
        if len(section.split()) >= 20:
            return "notes_section", section
    return "matchup_preview", blocks_text(blocks)


def season_games(directory):
    games = []
    for path in sorted((directory / "raw").glob("????-??-??.json")):
        for event in json.loads(path.read_bytes())["events"]:
            game = normalize_game(event, path.name)
            if game:
                games.append(game)
    return sorted(games, key=lambda g: (g["scheduled_start_utc"], g["game_id"]))


def article_record(team, url, raw, games, before, cutoff_minutes):
    """Reproduce the game assignment, eligible revision and fixed article body from original bytes."""
    item = article_state(raw.decode())
    title = html.unescape(item["title"]).strip()
    site = SITE.get(team, SLUGS[team])
    if (not url.startswith(f"https://www.nba.com/{site}/") or item["permalink"].rstrip("/") != url.rstrip("/")
            or item["status"] != "publish"
            or item["type"] not in ("article", "post") or not TITLE.search(title)):
        return None
    published, modified = stamp(item["date"]), stamp(item["modified"])
    tags = (item.get("taxonomy") or {}).get("games") or {}
    upcoming = [g for g in games if team in (g["away_abbr"], g["home_abbr"])
                and published < stamp(g["scheduled_start_utc"]) <= published + timedelta(days=7 if tags else 2)]
    if tags:
        def tagged(g):
            date = datetime.fromisoformat(g["game_date_et"])
            expected = f"{date:%m/%d/%Y} {g['away_abbr']}@{g['home_abbr']} "
            return any(" ".join(label.split()).startswith(expected) for label in tags.values())
        upcoming = [g for g in upcoming if tagged(g)]
        if len(upcoming) != 1:
            return None
    if not upcoming:
        return None
    game = upcoming[0]
    tip = stamp(game["scheduled_start_utc"])
    cutoff = tip - timedelta(minutes=cutoff_minutes)
    if max(published, modified) > cutoff:
        return None
    other = "home" if team == game["away_abbr"] else "away"
    opponent = game[other + "_abbr"]
    aliases = [game[other + "_team"].split()[-1], *NICKNAMES.get(opponent, [])]
    if not any(re.search(r"\b" + re.escape(name) + r"\b", title, re.I) for name in aliases):
        return None
    day = game["game_date_et"]
    # Check dates printed in titles as well as the next opponent. Two games
    # against the same team can be scheduled just a day apart.
    for month, dom, year in re.findall(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b", title):
        if (int(month), int(dom)) != (int(day[5:7]), int(day[8:])) or (year and day[:4][-len(year):] != year):
            return None
    for printed in re.findall(r"\b[A-Z][a-z]+ \d{1,2}, 20\d{2}\b", title):
        if datetime.strptime(printed, "%B %d, %Y").date().isoformat() != day:
            return None
    kind, body = article_body(team, item)
    if len(body.split()) < (20 if kind == "notes_section" else 80):
        return None
    gid = game["game_id"]
    if postgame_flags(body, dict(game, home_record_before=before[gid, "home"], away_record_before=before[gid, "away"])):
        return None
    digest = hashlib.sha256(raw).hexdigest()
    return dict(game_id=gid, game_date_et=day, publisher=team, title=title, url=url,
                kind=kind,
                byline=(item.get("author") or {}).get("name"), published_utc=iso(published),
                modified_utc=iso(modified), cutoff_utc=iso(cutoff), sha256=digest,
                path=f"articles/{digest}.html.gz", text=body)


def xml_locations(raw):
    tree = ElementTree.fromstring(raw)
    return [node.text for node in tree.findall(".//{*}loc")]


def discover(team, slug, start, end):
    """Search the league's news sitemaps and paged team feeds, which can differ in coverage."""
    site = SITE.get(team, slug)
    sitemap = {"CHA": "hornets", "PHI": "76ers", "POR": "trail blazers"}.get(team, slug)
    urls, failures = set(), {}
    index = f"https://www.nba.com/sitemap_team_{quote(sitemap)}_index.xml"
    try:
        maps = xml_locations(fetch(index)[0])
        for url in maps:
            if "_news" not in url:
                continue
            for entry in ElementTree.fromstring(fetch(url.replace(" ", "%20"))[0]):
                day = entry.findtext(".//{*}publication_date") or ""
                if start <= day[:10] <= end and TITLE.search(entry.findtext(".//{*}title") or ""):
                    urls.add(entry.findtext("{*}loc"))
    except (OSError, ElementTree.ParseError, ValueError) as error:
        failures[index] = str(error)
    feeds = ["category/news"]
    if team in EXTRA_FEEDS:
        feeds.append(EXTRA_FEEDS[team])
    for feed in feeds:
        for page in range(1, 501):
            url = f"https://www.nba.com/{site}/api/content/{feed}?page={page}"
            try:
                data = json.loads(fetch(url)[0])
            except (OSError, ValueError) as error:
                failures[url] = str(error)
                break
            items = data.get("items") or []
            urls.update(i["permalink"] for i in items if start <= i["date"][:10] <= end and TITLE.search(i["title"] or ""))
            if not items or items[-1]["date"][:10] < start or not data.get("pageNext"):
                break
    return sorted(u for u in urls if urlsplit(u).netloc == "www.nba.com" and urlsplit(u).path.startswith(f"/{site}/")), failures


def validate_articles(directory, games, config):
    before = records_before(games)
    seen = set()
    with (directory / "articles.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            raw = gzip.decompress((directory / row["path"]).read_bytes())
            checked = article_record(row["publisher"], row["url"], raw, games, before, config["cutoff_minutes"])
            key = row["publisher"], row["url"]
            if checked != {k: v for k, v in row.items() if k != "retrieved_at_utc"} or key in seen:
                raise ValueError(f"Article no longer verifies: {key}")
            seen.add(key)
    return len(seen)


def collect(directory, config):
    games = season_games(directory)
    before = records_before(games)
    start = (stamp(games[0]["scheduled_start_utc"]) - timedelta(days=2)).date().isoformat()
    end = games[-1]["game_date_et"]
    path = directory / "articles.jsonl"
    records = {}
    if path.exists():
        records = {(r["publisher"], r["url"]): r for r in map(json.loads, path.read_text().splitlines())}
    (directory / "articles").mkdir(exist_ok=True)
    def scan(pair):
        team, slug = pair
        urls, failures = discover(team, slug, start, end)
        found = []
        for url in urls:
            if (team, url) in records:
                continue
            try:
                raw, meta = fetch(url)
                row = article_record(team, url, raw, games, before, config["cutoff_minutes"])
                if row:
                    preserve(directory, row["path"], gzip.compress(raw, mtime=0))
                    found.append(dict(row, retrieved_at_utc=meta["retrieved_at_utc"]))
            except (OSError, ValueError, KeyError, AssertionError) as error:
                failures[url] = str(error)
        print(f"{team}: {len(urls)} candidate URLs, {len(found)} new eligible articles", flush=True)
        return team, found, dict(candidate_urls=len(urls), failures=failures)
    audit = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for team, rows, diagnostics in pool.map(scan, SLUGS.items()):
            audit[team] = diagnostics
            for row in rows:
                records[team, row["url"]] = row
    rows = sorted(records.values(), key=lambda r: (r["game_date_et"], r["game_id"], r["publisher"], r["url"]))
    atomic_save(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    atomic_save(directory / "article_search.json", json.dumps(audit, indent=2, sort_keys=True).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    if args.validate:
        print(validate_articles(DIRECTORY, season_games(DIRECTORY), config))
    else:
        with slate_lock(DIRECTORY):
            collect(DIRECTORY, config)
