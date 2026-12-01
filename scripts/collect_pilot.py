"""Collect NBA schedules and outcomes. Share cached source and injury-report readers."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
UTC = timezone.utc
ABBR = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def iso(value):
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


class Cache:
    """Retain source bytes, URL, retrieval time, HTTP status and SHA-256."""
    def __init__(self, offline=False, delay=0.35):
        self.offline = offline
        self.delay = delay

    def get(self, url, kind, suffix):
        from nba_dataset import remap_raw_path
        key = hashlib.sha256(url.encode()).hexdigest()[:24]
        # Existing sidecars keep their original bytes/paths; the resolver maps them
        # to the source-organized cache after migration.
        base = ROOT / remap_raw_path(f"data/raw/{kind}/{key}")
        meta_path = base.with_suffix(".meta.json")
        body_path = base.with_suffix(suffix)
        legacy = ROOT / "data/raw" / kind / key
        if not meta_path.exists() and legacy.with_suffix(".meta.json").exists():
            meta_path, body_path = legacy.with_suffix(".meta.json"), legacy.with_suffix(suffix)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["status"] == 200 and body_path.exists():
                body = body_path.read_bytes()
                if hashlib.sha256(body).hexdigest() != meta["sha256"]:
                    raise ValueError(f"Cache checksum mismatch: {body_path}")
                return body, meta
            if meta["status"] in (400, 403, 404, 410) or self.offline:
                return None, meta
        if self.offline:
            return None, {"url": url, "status": "not_cached"}
        base.parent.mkdir(parents=True, exist_ok=True)
        meta = {"url": url, "retrieved_at_utc": iso(datetime.now(UTC))}
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "CS230-academic-data-pilot/0.1"})
            with urllib.request.urlopen(request, timeout=15) as response:
                body = response.read()
                meta.update(status=response.status, content_type=response.headers.get("Content-Type"),
                            last_modified=response.headers.get("Last-Modified"),
                            sha256=hashlib.sha256(body).hexdigest(),
                            bytes=len(body), raw_path=str(body_path.relative_to(ROOT)))
                body_path.write_bytes(body)
        except urllib.error.HTTPError as exc:
            body = None
            meta.update(status=exc.code, error=str(exc))
        except (OSError, TimeoutError) as exc:
            body = None
            meta.update(status="network_error", error=str(exc))
        write_json(meta_path, meta)
        time.sleep(self.delay)
        return body, meta


def normalize_game(event, source):
    if event.get("season", {}).get("type") != 2:
        return None
    comp = event["competitions"][0]
    if not comp.get("status", event.get("status", {})).get("type", {}).get("completed"):
        return None
    sides = {x["homeAway"]: x for x in comp["competitors"]}
    if set(sides) != {"home", "away"} or not comp.get("timeValid", True):
        return None
    game = {"game_id": "espn:" + event["id"], "espn_id": event["id"],
            "season": event["season"]["year"] - 1,
            "scheduled_start_utc": iso(stamp(comp["date"])),
            "game_date_et": stamp(comp["date"]).astimezone(ET).date().isoformat(),
            "schedule_source": source}
    for side, item in sides.items():
        team = item["team"]
        game[side + "_team"] = team["displayName"]
        game[side + "_abbr"] = ABBR.get(team["abbreviation"], team["abbreviation"])
        game[side + "_score"] = int(item["score"])
    if game["home_score"] == game["away_score"]:
        return None
    return game


def sample_windows(config):
    """Resolve season-relative windows without confusing January with season start."""
    windows = []
    for season in config["seasons"]:
        year = season["start_year"]
        specs = config.get("sample_windows", [{
            "name": "early_season", "year_offset": 0,
            "start_month_day": config.get("sample_start_month_day"),
            "end_month_day": config.get("sample_end_month_day"),
            "sample_size": season.get("sample_size"),
        }])
        for spec in specs:
            calendar_year = year + spec["year_offset"]
            start = f'{calendar_year}-{spec["start_month_day"]}'
            end = f'{calendar_year}-{spec["end_month_day"]}'
            if not (f"{year}-10-01" <= start <= end < f"{year + 1}-10-01"):
                raise ValueError(f"Invalid window for season {year}: {start} through {end}")
            if spec["sample_size"] <= 0:
                raise ValueError("Sample sizes must be positive")
            windows.append(dict(season=year, name=spec["name"], start=start, end=end,
                                sample_size=spec["sample_size"]))
    for i, left in enumerate(windows):
        for right in windows[i + 1:]:
            if left["season"] == right["season"] and left["start"] <= right["end"] and right["start"] <= left["end"]:
                raise ValueError("Sample windows must not overlap")
    return windows


def collect_games(cache, config, *, failure_path=None):
    games, failures = {}, []
    windows = sample_windows(config)
    for season in config["seasons"]:
        year = season["start_year"]
        day = datetime.fromisoformat(f'{year}-{config["history_start_month_day"]}')
        end = datetime.fromisoformat(max(w["end"] for w in windows if w["season"] == year))
        while day <= end:
            url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=" + day.strftime("%Y%m%d") + "&limit=100"
            body, meta = cache.get(url, "scoreboards", ".json")
            if body is None:
                failures.append(meta)
            else:
                for event in json.loads(body).get("events", []):
                    game = normalize_game(event, meta["raw_path"])
                    if game:
                        games[game["game_id"]] = game
            if day.day % 10 == 0:
                print(f"Schedules through {day.date()}: {len(games)} completed regular-season games", flush=True)
            day += timedelta(days=1)
    if failures:
        if failure_path is not None:
            write_json(failure_path, failures)
        raise RuntimeError(f"Incomplete schedule history: {len(failures)} missing days. First failure: {failures[0]}")
    if failure_path is not None:
        failure_path.unlink(missing_ok=True)
    return sorted(games.values(), key=lambda x: (x["scheduled_start_utc"], x["game_id"]))


def select_sample(games, config):
    rng = random.Random(config["seed"])
    selected = []
    for window in sample_windows(config):
        candidates = [g for g in games if g["season"] == window["season"] and
                      window["start"] <= g["game_date_et"] <= window["end"]]
        if len(candidates) < window["sample_size"]:
            raise ValueError(f"Insufficient completed games for {window}: {len(candidates)}")
        selected.extend(rng.sample(candidates, window["sample_size"]))
    return sorted(selected, key=lambda x: (x["scheduled_start_utc"], x["game_id"]))


def prior_features(game, games, side):
    # Earlier ET calendar dates only: a prior game's scheduled start alone
    # does not establish that it finished before this game's cutoff.
    team = game[side + "_abbr"]
    history = [g for g in games if g["season"] == game["season"] and
               g["game_date_et"] < game["game_date_et"] and team in (g["home_abbr"], g["away_abbr"])]
    margins = [(g["home_score"] - g["away_score"]) * (1 if g["home_abbr"] == team else -1) for g in history]
    days = (datetime.fromisoformat(game["game_date_et"]) - datetime.fromisoformat(history[-1]["game_date_et"])).days if history else None
    return {"previous_games": len(history), "prior_game_ids": [g["game_id"] for g in history],
            "days_since_previous_game": days, "back_to_back": days == 1 if days is not None else None,
            "season_win_rate": sum(m > 0 for m in margins) / len(margins) if margins else None,
            "last_5_games": len(margins[-5:]),
            "last_5_win_rate": sum(m > 0 for m in margins[-5:]) / len(margins[-5:]) if margins else None,
            "last_5_point_differential": sum(margins[-5:]) / len(margins[-5:]) if margins else None}


REPORT_TIME = r"Injury\s+Report:\s*(\d{2}/\d{2}/\d{2})\s+(\d{2}:\d{2})\s*(AM|PM)"
GAME_HEADER = re.compile(r"(?:(\d{2}/\d{2}/\d{4})\s+)?(?:(\d{2}:\d{2})\s*\(ET\)\s*)?([A-Z]{2,3}@[A-Z]{2,3})")


def parse_injury(body):
    reader = PdfReader(io.BytesIO(body))
    pages = [" ".join((p.extract_text() or "").split()) for p in reader.pages]
    return parse_injury_pages(pages)


def parse_injury_pages(pages):
    found = re.search(REPORT_TIME, pages[0])
    if not found:
        raise ValueError("Missing internal injury-report timestamp")
    report_time = datetime.strptime(" ".join(found.groups()), "%m/%d/%y %I:%M %p").replace(tzinfo=ET)
    cleaned = []
    for page in pages:
        page = re.sub(REPORT_TIME, "", page)
        page = re.sub(r"Page\s+\d+\s+of\s+\d+", "", page)
        page = re.sub(r"Game\s+Date\s+Game\s+Time\s+Matchup\s+Team\s+Player\s+Name\s+Current\s+Status\s+Reason", "", page)
        cleaned.append(page)
    text = " ".join(cleaned)
    headers = list(GAME_HEADER.finditer(text))
    date = None
    blocks = []
    for i, match in enumerate(headers):
        if match.group(1):
            date = datetime.strptime(match.group(1), "%m/%d/%Y").date().isoformat()
        blocks.append({"game_date_et": date, "matchup": match.group(3),
                       "text": " ".join(text[match.end():headers[i + 1].start() if i + 1 < len(headers) else len(text)].split())})
    return iso(report_time), blocks


def injury_urls(cutoff):
    local = cutoff.astimezone(ET).replace(minute=0, second=0, microsecond=0)
    # Probe a bounded window. Legacy filenames can contain a report 30 minutes
    # later than the filename suggests, so every candidate is checked internally.
    for hours_back in range(4):
        t = local - timedelta(hours=hours_back)
        for fmt in ("%I%p", "%I_00%p", "%I_30%p"):
            yield f'https://ak-static.cms.nba.com/referee/injury/Injury-Report_{t:%Y-%m-%d}_{t.strftime(fmt)}.pdf'


def get_injuries(cache, game, cutoff):
    attempts, eligible = [], []
    expected = game["away_abbr"] + "@" + game["home_abbr"]
    for url in injury_urls(cutoff):
        body, meta = cache.get(url, "injuries", ".pdf")
        attempt = {"url": url, "status": meta["status"]}
        if body is not None:
            try:
                report_time, blocks = parse_injury(body)
                attempt["report_time_utc"] = report_time
                if stamp(report_time) > cutoff:
                    attempt["decision"] = "after_cutoff"
                elif cutoff - stamp(report_time) > timedelta(hours=6):
                    attempt["decision"] = "stale"
                else:
                    matches = [b for b in blocks if b["game_date_et"] == game["game_date_et"] and b["matchup"] == expected]
                    if len(matches) == 1 and matches[0]["text"]:
                        block = matches[0]
                        attempt["decision"] = "eligible"
                        eligible.append(dict(block, report_time_utc=report_time, source=meta,
                                             not_yet_submitted="NOT YET SUBMITTED" in block["text"].upper(),
                                             teams_with_rows=[game[s + "_team"] for s in ("home", "away") if game[s + "_team"] in block["text"]]))
                    else:
                        attempt["decision"] = "matchup_not_found_or_ambiguous"
            except Exception as exc:
                attempt["decision"] = "parse_error"
                attempt["error"] = str(exc)
        attempts.append(attempt)
        # A valid candidate within 60 minutes of cutoff is sufficient for this
        # audit. We explicitly do NOT claim it is the latest possible snapshot.
        if eligible and cutoff - stamp(eligible[-1]["report_time_utc"]) <= timedelta(hours=1):
            break
    if eligible:
        return max(eligible, key=lambda x: x["report_time_utc"]), attempts
    return None, attempts


def main():
    from nba_dataset import write_table
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Rebuild entirely from saved source responses")
    parser.add_argument("--stage", choices=("schedules",), default="schedules", help=argparse.SUPPRESS)
    parser.add_argument("--config", required=True, help="Config path relative to repository root")
    parser.add_argument("--output", required=True, type=Path, help="Empty unpublished collection directory")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    processed_dir = args.output.resolve()
    failure_path = processed_dir / "schedule_failures.json"
    if processed_dir.is_relative_to((ROOT / "data/processed").resolve()):
        parser.error("Use an unpublished output directory outside the frozen dataset")
    if processed_dir.exists() and (not processed_dir.is_dir() or failure_path.is_symlink()
            or any(entry != failure_path or not entry.is_file() for entry in processed_dir.iterdir())):
        parser.error("Use an empty unpublished output directory; existing shared datasets are immutable")
    cache = Cache(offline=args.offline)
    games = collect_games(cache, config, failure_path=failure_path)
    selected = select_sample(games, config)
    write_table(processed_dir / "games.parquet", [
        {k: v for k, v in game.items() if k not in ("home_score", "away_score")} for game in games])
    write_table(processed_dir / "outcomes.parquet", [
        {"game_id": game["game_id"], "home_score": game["home_score"], "away_score": game["away_score"],
         "home_win": int(game["home_score"] > game["away_score"])} for game in games])
    write_table(processed_dir / "sample_manifest.parquet", [
        {k: v for k, v in game.items() if k not in ("home_score", "away_score")} for game in selected])
    print(f"Saved {len(selected)} sampled games and {len(games)} historical results", flush=True)


if __name__ == "__main__":
    main()
