"""Stage official full-game PDFs for a prospective holdout before the prediction cutoff."""
import argparse
from datetime import date, datetime, timedelta, timezone
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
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
        for side in ("home", "away"):
            team = game[side + "_abbr"]
            saved = entry["sources"].get(team)
            if saved and saved["header_status"] in ("matched", "manually_matched"):
                continue
            base = f"https://www.nba.com/gamenotes/{slugs[team]}.pdf"
            urls = [base + "?date=" + date_key, base]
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


def validate_recent(directory, config):
    """Check retrospective publication evidence, original PDF bytes, and all scoring labels."""
    from base64 import b32encode
    from email.utils import parsedate_to_datetime

    records = season_finals(directory)
    labels = [json.loads(line) for line in (directory / "outcomes.jsonl").read_text().splitlines()]
    if not records or len(labels) != len(records) or {r["game_id"]: r for r in labels} != records:
        raise ValueError("Season outcomes differ from archived scoreboards")
    games = json.loads((directory / "manifest.json").read_text())["games"]
    for gid, game in games.items():
        result = records[gid]
        events = json.loads((directory / result["source_path"]).read_bytes())["events"]
        event = next(e for e in events if "espn:" + e["id"] == gid)
        cutoff = stamp(game["cutoff_utc"])
        teams = {game["away_abbr"], game["home_abbr"]}
        if (any(game[k] != result[k] for k in ("game_date_et", "home_abbr", "away_abbr"))
                or game["schedule_url"] != result["source_url"]
                or stamp(game["tipoff_utc"]) != stamp(event["competitions"][0]["date"])
                or cutoff != stamp(game["tipoff_utc"]) - timedelta(minutes=config["cutoff_minutes"])
                or len(teams) != 2 or set(game["sources"]) != teams):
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
            if source["evidence"] in ("publisher_last_modified", "archived_publisher_last_modified"):
                if parsedate_to_datetime(source["last_modified"]) != published:
                    raise ValueError(f"{gid} {team}: publisher timestamp mismatch")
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
    pending = directory / "pending.jsonl"
    singles = set()
    for line in pending.read_text().splitlines() if pending.exists() else ():
        row = json.loads(line)
        gid, team = row["game_id"], row["publisher"]
        score = records[gid]
        if (gid in singles or gid in games or team not in (score["home_abbr"], score["away_abbr"])
                or any(row[k] != score[k] for k in ("game_date_et", "home_abbr", "away_abbr"))
                or stamp(row["source_time_utc"]) > stamp(row["cutoff_utc"])
                or stamp(row["cutoff_utc"]) != stamp(row["tipoff_utc"]) - timedelta(minutes=config["cutoff_minutes"])
                or hashlib.sha256((directory / row["path"]).read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError(f"{gid} {team}: inconsistent pending game or PDF")
        singles.add(gid)
    print(json.dumps({"completed_games": len(records), "retrospective_pairs": len(games), "unpaired_games": len(singles)}))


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
    mode.add_argument("--scheduled-pass", action="store_true", help="Capture today's Eastern slate and finalize unfinished prior slates")
    args = parser.parse_args()
    directory = DEST / args.date.isoformat()
    if args.scheduled_pass:
        scheduled_pass(datetime.now(ET), DEST, json.loads(CONFIG_PATH.read_text()))
    elif args.validate_recent:
        validate_recent(DEST.parent / "recent_notes", json.loads(CONFIG_PATH.read_text()))
    elif args.outcomes:
        save_outcomes(args.date, directory)
    else:
        action = validate_slate if args.validate else capture
        action(args.date, directory, json.loads(CONFIG_PATH.read_text()))
