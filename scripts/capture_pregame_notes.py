"""Stage official full-game PDFs for a prospective holdout before the prediction cutoff."""
import argparse
import csv
from datetime import date, datetime, timedelta, timezone
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.request

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from collect_notes_v2 import CONFIG_PATH, header_checks
from collect_pilot import ABBR, ET, ROOT, iso, normalize_game, stamp

DEST = ROOT / "data/supplements/prospective_notes"
CLIPPERS_MEDIA_ROOT = "1omK7D6gMxgZR3UKKCIY9UoCfVz-rfPAz"


def clippers_media_files(day, game):
    """Find the two named team packets in this game's public media folder."""
    def children(folder_id):
        raw, _ = fetch(f"https://drive.google.com/drive/folders/{folder_id}")
        return [(fid, html.unescape(title).lower()) for fid, title in re.findall(
            r'data-id="([\w-]+)" jsname="vtaz5c"[^>]*?data-tooltip="([^"]+)"', raw.decode())]

    home = game["home_abbr"] == "LAC"
    other = "away" if home else "home"
    opponent = game[other + "_team"].split()[-1].lower()
    date_label = f"{day.month}/{day.day}/{day:%y}"
    folder_title = f"{date_label}:{'home' if home else 'road'}:{opponent} shared folder"
    game_folder = next((fid for fid, title in children(CLIPPERS_MEDIA_ROOT) if title == folder_title), None)
    if not game_folder:
        return {}
    notes = next((fid for fid, title in children(game_folder) if title.startswith("game notes and statistics ")), None)
    if not notes:
        return {}
    packets = {}
    for fid, title in children(notes):
        for side in ("home", "away"):
            team = game[side + "_abbr"]
            nickname = game[side + "_team"].split()[-1]
            if re.match(rf"^(?:{team}|{re.escape(nickname)}) game notes\b", title, re.I):
                packets[team] = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    return packets


def slate_header_flags(front, game, team, before, config):
    reasons, _ = header_checks(front, game, team, before, config)
    # The schedule lower on a stale cover can contain the requested game.
    # Prefer a fully spelled-out, dated masthead when it contradicts the schedule.
    masthead = re.search(
        r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+"
        r"(January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})\b",
        " ".join(front.split())[:400], re.I)
    if masthead:
        month, day, year = masthead.groups()
        printed = datetime.strptime(f"{month} {day} {year}", "%B %d %Y").date()
        if printed.isoformat() != game["game_date_et"]:
            reasons.append("masthead_date_mismatch")
    return reasons


def scoreboard_url(day):
    return "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=" + day.strftime("%Y%m%d")


def fetch(url, *, pdf=False):
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
               "Accept": "application/pdf,*/*" if pdf else "application/json"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as response:
        body = response.read()
        return body, {"url": url, "resolved_url": response.geturl(), "retrieved_at_utc": iso(datetime.now(timezone.utc)),
                      "last_modified": response.headers.get("Last-Modified"), "sha256": hashlib.sha256(body).hexdigest()}


def scheduled_games(schedule, day):
    for event in schedule["events"]:
        if event["season"]["type"] != 2 or event["status"]["type"]["state"] != "pre":
            continue
        tip = stamp(event["date"])
        if tip.astimezone(ET).date() != day:
            continue
        game = {"game_id": "espn:" + event["id"], "game_date_et": day.isoformat(), "tipoff_utc": iso(tip)}
        for team in event["competitions"][0]["competitors"]:
            side = team["homeAway"]
            abbr = team["team"]["abbreviation"]
            game[side + "_abbr"] = ABBR.get(abbr, abbr)
            game[side + "_team"] = team["team"]["displayName"]
            game[side + "_record"] = next((r["summary"] for r in team.get("records", []) if r["type"] == "total"), None)
        yield game


def atomic_save(path, body):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        output.write(body)
    Path(output.name).replace(path)


def preserve(directory, name, body):
    path = directory / name
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Saved source differs: {path}")
    else:
        atomic_save(path, body)


@contextmanager
def slate_lock(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def capture(day, directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    with slate_lock(directory):
        capture_slate(day, directory, config)


def capture_slate(day, directory, config):
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"date": day.isoformat(), "games": {}}
    slugs = {team: slug for slug, team in config["slugs"].items()}
    slugs.update(CHA="hornets", POR="blazers", PHI="sixers")
    date_key = day.strftime("%Y%m%d")
    body, schedule = fetch(scoreboard_url(day))
    schedule["path"] = f"schedule-{schedule['sha256']}.json"
    for game in scheduled_games(json.loads(body), day):
        gid = game["game_id"]
        cutoff = stamp(game["tipoff_utc"]) - timedelta(minutes=config["cutoff_minutes"])
        if datetime.now(timezone.utc) > cutoff:
            continue
        before = {(gid, side): tuple(map(int, game[side + "_record"].split("-")))
                  for side in ("home", "away") if game[side + "_record"]}
        entry = manifest["games"].setdefault(gid, {**game, "cutoff_utc": iso(cutoff), "sources": {}})
        if entry["cutoff_utc"] != iso(cutoff) or any(entry[s] != game[s] for s in ("home_abbr", "away_abbr")):
            raise ValueError(f"Schedule changed for {gid}. Review existing captures.")
        media_files = {}
        if "LAC" in (game["home_abbr"], game["away_abbr"]):
            try:
                media_files = clippers_media_files(day, game)
            except (OSError, ValueError) as error:
                print(f"{gid} Clippers media folder: {error}", flush=True)
        for side in ("home", "away"):
            team = game[side + "_abbr"]
            saved = entry["sources"].get(team)
            if saved and saved["header_status"] in ("matched", "manually_matched"):
                continue
            base = f"https://www.nba.com/gamenotes/{slugs[team]}.pdf"
            urls = [base + "?date=" + date_key, base]
            if team in media_files:
                urls.append(media_files[team])
            if team == config["dated_team"]:
                pair = (game["away_abbr"] + game["home_abbr"]).lower()
                urls.insert(0, config["dated_url"].format(day=day, pair=pair))
            for url in urls:
                if datetime.now(timezone.utc) > cutoff:
                    break
                try:
                    pdf, source = fetch(url, pdf=True)
                    if stamp(source["retrieved_at_utc"]) > cutoff or not pdf.startswith(b"%PDF-"):
                        continue
                    reader = PdfReader(io.BytesIO(pdf))
                    if len(reader.pages) < 2:
                        continue
                    front = reader.pages[0].extract_text() or ""
                    reasons = slate_header_flags(front, game, team, before, config) if len(before) == 2 else ["missing_pregame_record"]
                except (OSError, ValueError, PyPdfError) as error:
                    print(f"{gid} {team}: {error}", flush=True)
                    continue
                if reasons and saved and source["sha256"] == saved["sha256"]:
                    continue
                source.update(path=f"{team}-{source['sha256']}.pdf", pages=len(reader.pages), schedule=schedule,
                              header_status="needs_review" if reasons else "matched", header_flags=reasons)
                if saved and source["sha256"] != saved["sha256"]:
                    previous = {k: v for k, v in saved.items() if k != "prior_candidates"}
                    history = {c["sha256"]: c for c in saved.get("prior_candidates", [])}
                    history[previous["sha256"]] = previous
                    history.pop(source["sha256"], None)
                    source["prior_candidates"] = list(history.values())
                preserve(directory, source["path"], pdf)
                preserve(directory, schedule["path"], body)
                entry["sources"][team] = saved = source
                atomic_save(path, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
                print(f"{gid} {team}: {source['pages']} pages, {source['header_status']}", flush=True)
                if not reasons:
                    break
    if manifest["games"]:
        atomic_save(path, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())


def save_outcomes(day, directory):
    """Resolve captured game IDs against the final scoreboard. Keep labels separate from notes."""
    url = scoreboard_url(day)
    with slate_lock(directory):
        games = json.loads((directory / "manifest.json").read_text())["games"]
        source_path = directory / "final-scoreboard.json"
        body = source_path.read_bytes() if source_path.exists() else fetch(url)[0]
        if not games:
            raise ValueError("No captured games for this date")
        outcomes = final_records(day, games, body, url)
        preserve(directory, source_path.name, body)
        preserve(directory, "outcomes.jsonl", "".join(json.dumps(r) + "\n" for r in outcomes).encode())
    print(f"Saved outcomes for {len(outcomes)} completed games")


def final_records(day, games, body, url):
    digest = hashlib.sha256(body).hexdigest()
    outcomes = {}
    for event in json.loads(body)["events"]:
        game = normalize_game(event, "final-scoreboard.json")
        if game is None or game["game_id"] not in games:
            continue
        gid = game["game_id"]
        if (gid in outcomes or game["game_date_et"] != day.isoformat() or
                any(game[k] != games[gid][k] for k in ("home_abbr", "away_abbr", "game_date_et"))):
            raise ValueError(f"{gid}: unexpected final matchup")
        home, away = game["home_score"], game["away_score"]
        outcomes[gid] = dict(game_id=gid, home_abbr=game["home_abbr"], away_abbr=game["away_abbr"],
                             home_points=home, away_points=away, home_win=int(home > away),
                             official_game_status=event["status"]["type"]["description"],
                             source_url=url, source_path=game["schedule_source"], source_sha256=digest)
    missing = games.keys() - outcomes.keys()
    if missing:
        raise ValueError(f"Still awaiting confirmed finals for {sorted(missing)}")
    return [outcomes[k] for k in sorted(outcomes)]


def validate_slate(day, directory, config):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["date"] != day.isoformat():
        raise ValueError("Prospective capture date mismatch")
    counts = Counter()
    schedules = {}
    for gid, game in manifest["games"].items():
        matched = set()
        hashes = set()
        cutoff = stamp(game["tipoff_utc"]) - timedelta(minutes=config["cutoff_minutes"])
        if gid != game["game_id"] or cutoff != stamp(game["cutoff_utc"]):
            raise ValueError(f"{gid}: invalid game or cutoff")
        for team, source in game["sources"].items():
            evidence = source["schedule"]
            if evidence["sha256"] not in schedules:
                raw = (directory / evidence["path"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != evidence["sha256"]:
                    raise ValueError(f"{gid}: schedule checksum failed")
                schedules[evidence["sha256"]] = {g["game_id"]: g for g in scheduled_games(json.loads(raw), day)}
            scheduled = schedules[evidence["sha256"]][gid]
            # Team records may change between early and game-day captures. The
            # header check below uses the schedule actually fetched with this PDF.
            if any(scheduled[k] != game[k] for k in scheduled if k not in ("away_record", "home_record")):
                raise ValueError(f"{gid}: saved matchup differs from the pregame schedule")
            if team not in (game["home_abbr"], game["away_abbr"]) or not (
                    stamp(evidence["retrieved_at_utc"]) <= stamp(source["retrieved_at_utc"]) <= cutoff):
                raise ValueError(f"{gid} {team}: publisher or pregame time mismatch")
            raw = (directory / source["path"]).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != source["sha256"] or digest in hashes:
                raise ValueError(f"{gid} {team}: repeated or changed PDF")
            hashes.add(digest)
            reader = PdfReader(io.BytesIO(raw))
            if len(reader.pages) != source["pages"] or len(reader.pages) < 2:
                raise ValueError(f"{gid} {team}: incomplete PDF")
            status = source["header_status"]
            if status == "matched":
                before = {(gid, s): tuple(map(int, scheduled[s + "_record"].split("-"))) for s in ("home", "away")}
                reasons = slate_header_flags(reader.pages[0].extract_text() or "", scheduled, team, before, config)
                if reasons:
                    raise ValueError(f"{gid} {team}: header mismatch: {reasons}")
            elif status == "manually_matched":
                if not source.get("header_review") or not source["header_flags"]:
                    raise ValueError(f"{gid} {team}: missing visual review")
            elif status != "needs_review":
                raise ValueError(f"{gid} {team}: unknown header status")
            counts["pdfs"] += 1
            if status != "needs_review":
                matched.add(team)
        counts["matched_pairs"] += len(matched) == 2
    page_file = directory / "pages.jsonl"
    if page_file.exists():
        last_page = Counter()
        with page_file.open() as handle:
            for line in handle:
                page = json.loads(line)
                key = (page["game_id"], page["publisher"])
                source = manifest["games"][key[0]]["sources"][key[1]]
                last_page[key] += 1
                if (source["header_status"] not in ("matched", "manually_matched")
                        or page["page"] != last_page[key] or page["source_sha256"] != source["sha256"]
                        or hashlib.sha256(page["text"].encode()).hexdigest() != page["text_sha256"]):
                    raise ValueError(f"{key}: cached page or source mismatch")
        for (gid, team), n in last_page.items():
            if n != manifest["games"][gid]["sources"][team]["pages"]:
                raise ValueError(f"{gid} {team}: incomplete cached packet")
        counts["extracted_pages"] = sum(last_page.values())
    labels = directory / "outcomes.jsonl"
    if labels.exists():
        body = (directory / "final-scoreboard.json").read_bytes()
        expected = final_records(day, manifest["games"], body, scoreboard_url(day))
        if [json.loads(line) for line in labels.read_text().splitlines()] != expected:
            raise ValueError("Saved outcomes differ from the final scoreboard")
        counts["finals"] = len(expected)
    print(json.dumps(dict(counts)))
    return counts


def season_finals(directory):
    """Rebuild scoring labels from saved daily scoreboards, keeping outcomes out of the note manifest."""
    records = {}
    for path in sorted((directory / "raw").glob("????-??-??.json")):
        day = date.fromisoformat(path.stem)
        raw = path.read_bytes()
        games = {}
        for event in json.loads(raw)["events"]:
            game = normalize_game(event, str(path.relative_to(directory)))
            if game is None:
                continue
            gid = game["game_id"]
            if gid in records or gid in games or game["game_date_et"] != day.isoformat():
                raise ValueError(f"{path}: duplicate game or unexpected date for {gid}")
            games[gid] = game
        if games:
            for result in final_records(day, games, raw, scoreboard_url(day)):
                gid = result["game_id"]
                # final_records also serves prospective slates that store the scoreboard at their root.
                result.update(game_date_et=day.isoformat(), source_path=str(path.relative_to(directory)))
                records[gid] = result
    return records


def extend_recent_finals(directory, through):
    """Append complete daily scoreboards for the 2026–27 supplement and rebuild its separate labels."""
    first = date(2026, 10, 20)
    if not first <= through < min(datetime.now(ET).date(), date(2027, 7, 1)):
        raise ValueError("Choose a completed Eastern date in the 2026–27 season")
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with slate_lock(directory), tempfile.TemporaryDirectory(dir=directory) as staging:
        for offset in range((through - first).days + 1):
            day = first + timedelta(days=offset)
            name = day.isoformat() + ".json"
            if (raw / name).exists():
                continue
            body, _ = fetch(scoreboard_url(day))
            events = json.loads(body)["events"]
            if any(e["season"]["type"] == 2 and not e["status"]["type"]["completed"] for e in events):
                raise ValueError(f"{day}: still awaiting a final scoreboard")
            Path(staging, name).write_bytes(body)
        for candidate in sorted(Path(staging).glob("*.json")):
            candidate.replace(raw / candidate.name)
        outcomes = season_finals(directory).values()
        ordered = sorted(outcomes, key=lambda r: (r["game_date_et"], r["game_id"]))
        atomic_save(directory / "outcomes.jsonl", "".join(json.dumps(r) + "\n" for r in ordered).encode())


def check_drive_source(directory, source, digest, published, cutoff):
    """Bind the downloaded bytes to the file in the Clippers' public, game-specific folder."""
    path = directory / source["metadata_path"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["metadata_sha256"]:
        raise ValueError("Changed Drive metadata")
    metadata = json.loads(raw)
    files = metadata["files"]
    chain = [source[key] for key in ("media_root_id", "game_folder_id", "notes_folder_id", "file_id")]
    if not chain[0] == CLIPPERS_MEDIA_ROOT == metadata["media_root_id"] == metadata["publisher_site"]["observed_root_id_in_script"]:
        raise ValueError("Unknown publisher media folder")
    for parent, child in zip(chain, chain[1:]):
        receipt = metadata["listings"][parent]
        listing = path.with_name(receipt["path"]).read_bytes()
        if (files[parent]["mime_type"] != "application/vnd.google-apps.folder"
                or hashlib.sha256(listing).hexdigest() != receipt["sha256"]
                or f'data-id="{child}"'.encode() not in listing):
            raise ValueError("Drive file or folder absent from publisher listing")
    file = files[chain[-1]]
    times = [stamp(files[fid][field]) for fid in chain for field in ("created_time", "modified_time")]
    if (file["mime_type"] != "application/pdf" or file["sha256_checksum"] != digest
            or published != max(times) or published > cutoff):
        raise ValueError("Drive file digest or publisher timestamps differ")


def validate_recent(directory, config):
    """Check retrospective publication evidence, original PDF bytes, and all scoring labels."""
    from base64 import b32encode
    from email.utils import parsedate_to_datetime

    records = season_finals(directory)
    labels = [json.loads(line) for line in (directory / "outcomes.jsonl").read_text().splitlines()]
    if not records or len(labels) != len(records) or {r["game_id"]: r for r in labels} != records:
        raise ValueError("Season outcomes differ from archived scoreboards")
    games = json.loads((directory / "manifest.json").read_text())["games"]
    pending = directory / "pending.jsonl"
    singles = {}
    for line in pending.read_text().splitlines() if pending.exists() else ():
        row = json.loads(line)
        gid = row["game_id"]
        if gid in games or gid in singles:
            raise ValueError(f"{gid}: repeated pending game")
        singles[gid] = {**row, "sources": {row["publisher"]: row}}
    for gid, game in (games | singles).items():
        result = records[gid]
        events = json.loads((directory / result["source_path"]).read_bytes())["events"]
        event = next(e for e in events if "espn:" + e["id"] == gid)
        cutoff = stamp(game["cutoff_utc"])
        teams = {game["away_abbr"], game["home_abbr"]}
        if (any(game[k] != result[k] for k in ("game_date_et", "home_abbr", "away_abbr"))
                or (gid in games and game["schedule_url"] != result["source_url"])
                or stamp(game["tipoff_utc"]) != stamp(event["competitions"][0]["date"])
                or cutoff != stamp(game["tipoff_utc"]) - timedelta(minutes=config["cutoff_minutes"])
                or len(teams) != 2 or not game["sources"].keys() <= teams
                or (gid in games and game["sources"].keys() != teams)):
            raise ValueError(f"{gid}: wrong matchup, cutoff or publishers")
        hashes = set()
        for team, source in game["sources"].items():
            raw = (directory / source["path"]).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != source["sha256"] or digest in hashes or len(PdfReader(io.BytesIO(raw)).pages) != source["pages"] or source["pages"] < 2:
                raise ValueError(f"{gid} {team}: PDF identity, length or integrity mismatch")
            hashes.add(digest)
            if "cdx_digest" in source and b32encode(hashlib.sha1(raw).digest()).decode() != source["cdx_digest"]:
                raise ValueError(f"{gid} {team}: archive digest mismatch")
            published = stamp(source["source_time_utc"])
            if source["evidence"] in ("publisher_last_modified", "archived_publisher_last_modified", "dated_publisher_last_modified"):
                if parsedate_to_datetime(source["last_modified"]) != published:
                    raise ValueError(f"{gid} {team}: publisher timestamp mismatch")
            elif source["evidence"] == "publisher_drive_metadata":
                check_drive_source(directory, source, digest, published, cutoff)
            elif source["evidence"] == "archive_cdx":
                capture = published.strftime("%Y%m%d%H%M%S")
                if not source.get("cdx_digest") or f"/{capture}id_/" not in source["replay_url"]:
                    raise ValueError(f"{gid} {team}: archive capture mismatch")
            else:
                raise ValueError(f"{gid} {team}: unsupported publication evidence")
            if published > cutoff:
                raise ValueError(f"{gid} {team}: source published after cutoff")
            if "text_path" in source and hashlib.sha256((directory / source["text_path"]).read_bytes()).hexdigest() != source["text_sha256"]:
                raise ValueError(f"{gid} {team}: extracted text checksum mismatch")
    summary = {"completed_games": len(records), "retrospective_pairs": len(games), "unpaired_games": len(singles)}
    if (directory / "articles.jsonl").exists():
        from collect_recent_articles import season_games, validate_articles
        summary["site_articles"] = validate_articles(directory, season_games(directory), config)
    print(json.dumps(summary))


def write_coverage(directory, prospective):
    """Index verified team sources for completed games, keeping scores out of the CSV."""
    from collect_recent_articles import season_games

    pdfs, articles = {}, {}
    paired = directory / "manifest.json"
    for gid, game in json.loads(paired.read_text())["games"].items():
        for team, source in game["sources"].items():
            pdfs[gid, team] = directory / source["path"]
    for row in map(json.loads, (directory / "pending.jsonl").read_text().splitlines()):
        pdfs[row["game_id"], row["publisher"]] = directory / row["path"]
    for path in sorted(prospective.glob("????-??-??/manifest.json")):
        for gid, game in json.loads(path.read_text())["games"].items():
            for team, source in game["sources"].items():
                if source["header_status"] in ("matched", "manually_matched"):
                    pdfs[gid, team] = path.parent / source["path"]
    journal = directory / "articles.jsonl"
    rank = {"game_notes": 0, "notes_section": 1, "matchup_preview": 2}
    for article in map(json.loads, journal.read_text().splitlines() if journal.exists() else []):
        key = article["game_id"], article["publisher"]
        if key not in articles or rank[article["kind"]] < rank[articles[key]["kind"]]:
            articles[key] = article
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    fields = ["team", "pdf_path", "article_kind", "article_url"]
    writer.writerow(["game_id", "game_date_et"] + [f"{side}_{k}" for side in ("away", "home") for k in fields])
    for game in season_games(directory):
        row = [game["game_id"], game["game_date_et"]]
        for side in ("away", "home"):
            team = game[side + "_abbr"]
            key = game["game_id"], team
            pdf = pdfs.get(key)
            article = articles.get(key, {})
            row.extend((team, pdf.relative_to(directory.parent) if pdf else "",
                        article.get("kind", ""), article.get("url", "")))
        writer.writerow(row)
    atomic_save(directory / "coverage.csv", buffer.getvalue().encode())


def scheduled_pass(now, directory, config):
    """Capture the current Eastern slate and catch up on every unfinished prior slate."""
    now = now.astimezone(ET)
    today = now.date()
    failures = []
    if 6 <= now.hour < 23:
        try:
            capture(today, directory / today.isoformat(), config)
        except (OSError, ValueError, KeyError) as exc:
            failures.append(f"Capture {today}: {exc}")
    for manifest in sorted(directory.glob("????-??-??/manifest.json")):
        slate = manifest.parent
        day = date.fromisoformat(slate.name)
        if day < today and not (slate / "outcomes.jsonl").exists():
            try:
                save_outcomes(day, slate)
            except (OSError, ValueError, KeyError) as exc:
                failures.append(f"Finals {day}: {exc}")
    if failures:
        raise RuntimeError("\n".join(failures))
    print(f"Completed scheduled pass {now.isoformat()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=datetime.now(ET).date(), help="Eastern NBA schedule date")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="Check saved PDFs, schedule, timestamps and header reviews offline")
    mode.add_argument("--outcomes", action="store_true", help="Save the final scores separately after the captured games finish")
    mode.add_argument("--validate-recent", action="store_true", help="Verify the retrospective PDF manifest and season finals offline")
    mode.add_argument("--recent-finals-through", type=date.fromisoformat, metavar="YYYY-MM-DD",
                      help="Extend the 2026–27 scoreboard archive through a completed Eastern date")
    mode.add_argument("--write-coverage", action="store_true", help="Index reviewed team PDFs and articles across both supplements")
    mode.add_argument("--scheduled-pass", action="store_true", help="Capture today's Eastern slate and finalize unfinished prior slates")
    args = parser.parse_args()
    directory = DEST / args.date.isoformat()
    if args.scheduled_pass:
        scheduled_pass(datetime.now(ET), DEST, json.loads(CONFIG_PATH.read_text()))
    elif args.recent_finals_through:
        extend_recent_finals(DEST.parent / "recent_notes", args.recent_finals_through)
    elif args.validate_recent:
        validate_recent(DEST.parent / "recent_notes", json.loads(CONFIG_PATH.read_text()))
    elif args.write_coverage:
        write_coverage(DEST.parent / "recent_notes", DEST)
    elif args.outcomes:
        save_outcomes(args.date, directory)
    else:
        action = validate_slate if args.validate else capture
        action(args.date, directory, json.loads(CONFIG_PATH.read_text()))
