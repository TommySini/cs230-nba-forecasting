"""Validate game-notes v2 from saved sources: checksums, pre-cutoff evidence, no results, no outcome fields."""
import argparse
import base64
import csv
from collections import defaultdict
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qsl, urlsplit

from collect_notes_v2 import DATA, CONFIG_PATH, REPLAY, ROOT, blocks_text, load_history, post_game, read_rows, records_before, strip_html, team_for_slug, utc, note_text, note_texts
from collect_pilot import stamp
from postgame_screen import postgame_flags

OUTCOME_FIELDS = {"home_score", "away_score", "home_win", "winner", "margin", "result"}
NOTES_HEADINGS = {"SERIES NOTES", "NEWS AND NOTES", "TRAIL BLAZERS NOTES", "INJURY NOTES"}
PAIR_FORMATS = {".pdf": "pdf", ".html": "html_notes", ".json": "html_notes",
                ".png": "image_excerpt", ".pdfpart": "pdf_excerpt"}


PAIR_COLUMNS = (
    "game_id", "date", "split", "new_pair", "home", "home_url", "home_sha256", "home_raw_path",
    "away", "away_url", "away_sha256", "away_raw_path", "home_format", "home_pages", "away_format", "away_pages",
)


def paired_game_rows(processed, approved):
    """Derive the raw-file index from the frozen publishers and the verified supplement."""
    import pyarrow.parquet as pq
    from notes_snapshot import canonical
    from nba_dataset import resolve_source_path

    sources = defaultdict(dict)
    columns = ["game_id", "publisher", "raw_path", "url", "sha256", "source_kind", "active_for_research"]
    for note in pq.read_table(processed / "notes.parquet", columns=columns).to_pylist():
        if note["active_for_research"]:
            sources[note["game_id"]][note["publisher"]] = note
    supplements = {doc["game_id"]: doc for doc in approved}
    for doc in approved:
        teams = sources[doc["game_id"]]
        assert len(teams) == 1 and doc["team"] not in teams, "Supplement must complete a one-publisher game"
        teams[doc["team"]] = doc["source"]
    schedule = pq.read_table(processed / "games.parquet", columns=[
        "game_id", "game_date_et", "split", "away_abbr", "home_abbr"]).to_pylist()
    rows = []
    for game in sorted(schedule, key=lambda g: (g["game_date_et"], g["game_id"])):
        gid = game["game_id"]
        teams = sources.get(gid, {})
        if len(teams) != 2:
            continue
        supplement = supplements.get(gid)
        if supplement:
            assert supplement["split"] == game["split"]
        attachment = supplement["source"] if supplement else {}
        row = dict(game_id=gid, date=str(game["game_date_et"]), split=game["split"], new_pair=str(bool(supplement)))
        for side in ("home", "away"):
            team = game[side + "_abbr"]
            src = teams[team]
            raw = resolve_source_path(ROOT, src["raw_path"])
            body = raw.read_bytes()
            checksum = hashlib.sha256(body).hexdigest()
            if src.get("source_kind") == "html":
                # The frozen note hash covers one article inside the saved API response.
                api = json.loads(body)
                article, = [a for a in api.get("items") or api["results"] if a["permalink"] == src["url"]]
                assert hashlib.sha256(canonical(article)).hexdigest() == src["sha256"]
            else:
                assert checksum == src["sha256"], f"Raw file hash mismatch for {gid} {team}"
            row[side] = team
            row[side + "_url"] = src["url"]
            row[side + "_sha256"] = checksum
            row[side + "_raw_path"] = str(raw.relative_to(ROOT))
            row[side + "_format"] = "pdf_excerpt" if src.get("raw_format") == "pdf_prefix" else PAIR_FORMATS[raw.suffix]
            row[side + "_pages"] = ""
            if "host_page_range" in attachment:
                assert checksum == attachment["sha256"]
                key = "page_range" if team == supplement["team"] else "host_page_range"
                row[side + "_pages"] = "-".join(map(str, attachment[key]))
        rows.append(row)
    assert {row["game_id"] for row in rows} == {gid for gid, teams in sources.items() if len(teams) == 2}
    return rows


def validate_pairs(path, processed, approved, rebuild=False):
    from nba_dataset import resolve_source_path

    expected = {row["game_id"]: row for row in paired_game_rows(processed, approved)}
    if rebuild:
        output = NamedTemporaryFile("w", dir=path.parent, newline="", delete=False)
        tmp = Path(output.name)
        try:
            with output:
                writer = csv.DictWriter(output, fieldnames=PAIR_COLUMNS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(expected.values())
            tmp.chmod(0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        assert columns in (list(PAIR_COLUMNS), list(PAIR_COLUMNS[:12])), "Unexpected pair-index columns"
        pairs = list(reader)
    assert len(pairs) == len(expected) and {row["game_id"] for row in pairs} == expected.keys()
    for row in pairs:
        for side in ("home", "away"):
            key = side + "_raw_path"
            row[key] = str(resolve_source_path(ROOT, row[key]).relative_to(ROOT))
        assert row == {k: expected[row["game_id"]][k] for k in columns}, f"Pair-index mismatch for {row['game_id']}"


def archived_article_sections(markup, sections):
    """Read the named headings and their text up to the next HTML heading."""
    assert sections and set(sections) <= NOTES_HEADINGS | {"GAME NOTES"}
    headings = list(re.finditer(r"<h([1-6])\b[^>]*>(.*?)</h\1>", markup, re.I | re.S))
    parts = {}
    for current, following in zip(headings, headings[1:]):
        title = strip_html(current[2]).strip().upper()
        if title in sections:
            assert title not in parts, f"Repeated article section: {title}"
            raw = strip_html(markup[current.end():following.start()])
            lines = [" ".join(line.split()) for line in raw.splitlines() if line.strip()]
            parts[title] = title + "\n" + "\n".join(lines)
    assert list(parts) == sections, "Saved headings differ from the archived article"
    return "\n\n".join(parts.values())


def article_state(markup):
    script = re.search(r'<script\b[^>]*\bid="__NEXT_DATA__"[^>]*>(.*?)</script>', markup, re.S)
    assert script, "Missing original NBA article"
    return json.loads(script[1])["props"]["pageProps"]["pageObject"]


def inline_text(markup):
    # Preserve spacing around inline tags without inserting spaces inside words or before punctuation.
    markup = re.sub(r"<br\b[^>]*>", " ", markup, flags=re.I)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", markup)).split())


def api_notes_blocks(item, game, team):
    blocks = item["contentExpanded"]
    indices, headings = [], []
    if team == "PHX":
        day = date.fromisoformat(game["game_date_et"]).strftime("%m/%d/%Y")
        matchup = f"{day} {game['away_abbr']}@{game['home_abbr']}"
        tags = item["taxonomy"]["games"]
        assert any(" ".join(tag.split()) == f"{matchup} {gid}" for gid, tag in tags.items())
        for i, block in enumerate(blocks):
            label = block.get("text", "").strip() if block["type"] == "heading" else ""
            if label in {"Series Notes", "Notes"} or re.fullmatch(r"Suns\s*[-–]\s*[\w. ]+ Series Notes", label):
                assert blocks[i + 1]["type"] == "list"
                headings.append(label)
                indices.extend((i, i + 1))
        assert headings and headings[-1] == "Notes" and len(headings) <= 2
    else:
        heading = None
        for i, block in enumerate(blocks):
            if block["type"] == "heading":
                heading = blocks_text([block]).upper()
                if heading in NOTES_HEADINGS:
                    headings.append(heading)
            if heading in NOTES_HEADINGS and block["type"] in {"heading", "list", "paragraph"}:
                indices.append(i)
    return indices, headings


def archived_notes_list(markup, team, sections):
    """Read just the bullet list following the team's game-notes heading."""
    label = {"IND": "Noteworthy", "MIA": "Game Notes:"}[team]
    heading = r"<(?P<tag>h[1-6]|strong|b)\b[^>]*>\s*(?:<strong>)?\s*(?P<label>" + re.escape(label) + r")\s*(?:</strong>)?\s*</(?P=tag)>"
    wrappers = r"\s*(?:</?(?:div|p|h[1-6])\b[^>]*>\s*)*"
    pattern = re.compile(heading + wrappers + r"<ul\b[^>]*>(?P<items>.*?)</ul>", re.I | re.S)
    matches = list(pattern.finditer(markup))
    if not matches:
        blocks = article_state(markup)["contentExpanded"]
        for title, following in zip(blocks, blocks[1:]):
            if title["type"] == "heading" and following["type"] == "list":
                matches.extend(pattern.finditer(title["html"] + following["html"]))
    match, = matches
    assert [match["label"]] == sections
    bullets = [inline_text(item) for item in re.findall(r"<li\b[^>]*>(.*?)</li>", match["items"], re.I | re.S)]
    assert len(bullets) >= 2 and all(bullets)
    return match["label"] + "\n" + "\n".join("• " + bullet for bullet in bullets)


def magic_notes(item, game, source):
    day = date.fromisoformat(game["game_date_et"])
    home = game["home_abbr"] == "ORL"
    assert home or game["away_abbr"] == "ORL"
    opponent = game["away_team" if home else "home_team"]
    assert item["title"].strip().casefold() == f"Orlando Magic {'vs.' if home else 'at'} {opponent}: Game Preview".casefold()
    tags = item.get("taxonomy", {}).get("games") or {}
    assert list(tags) == source["taxonomy_game_ids"]
    if tags:
        pairing = f"{game['away_abbr']}@{game['home_abbr']}"
        expected = f"{day:%m/%d/%Y} {pairing}"
        if not any(" ".join(t.split()).startswith(expected + " ") for t in tags.values()):
            # Orlando's older tags give only a date, opponent and NBA game ID.
            fixture = source["league_fixture"]
            game_id = fixture["gameId"]
            assert fixture["gameCode"] == f"{day:%Y%m%d}/{game['away_abbr']}{game['home_abbr']}"
            assert (fixture["away"], fixture["home"]) == (game["away_abbr"], game["home_abbr"])
            tag = " ".join(tags[game_id].split())
            tag_date, tag_opponent, tag_id = re.fullmatch(r"(\d+/\d+/\d+) @ ([A-Z]{2,3}) \((\d+)\)", tag).groups()
            assert tuple(map(int, tag_date.split("/"))) == (day.month, day.day, day.year)
            assert tag_opponent == game["away_abbr" if home else "home_abbr"] and tag_id == game_id
    else:
        assert day.strftime("%Y%m%d") in urlsplit(source["url"]).path
    sections, indices, paragraphs = [], [], []
    for i, block in enumerate(item.get("contentExpanded") or item["contentStructured"]):
        if block["type"] == "paragraph":
            paragraph = inline_text(block["html"])
            heading = re.match(r"^(IN AND OUT|KEY STATS?):", paragraph, re.I)
            if heading:
                sections.append(heading[1].upper())
                indices.append(i)
                paragraphs.append(paragraph)
    assert len(sections) == 2 and "IN AND OUT" in sections and any(s.startswith("KEY STAT") for s in sections)
    assert sections == source["game_notes_sections"] and indices == source["block_indices"]
    return "\n\n".join(paragraphs)


def clippers_notes(item, source):
    assert item["status"] == "publish" and item["type"] in {"article", "post", "gallery"}
    found = []
    for index, block in enumerate(item["contentExpanded"]):
        if block["type"] == "paragraph":
            paragraph = block.get("text") or ""
        elif block["type"] == "image":
            paragraph = block["attributes"].get("caption") or ""
        else:
            continue
        if re.match(r"^\s*NOTES:\s+\S", paragraph, re.I):
            found.append((index, block["type"], " ".join(html.unescape(paragraph).split())))
    (index, kind, paragraph), = found
    assert (index, kind) == (source["notes_block_index"], source["notes_block_type"])
    assert source["game_notes_sections"] == ["NOTES:"]
    return paragraph


def validate_archived_article(doc, body, cutoff, history, config, text):
    source = doc["source"]
    assert hashlib.sha256(body).hexdigest() == source["sha256"]
    assert source["url"] == doc["url"]
    if "warc" in source:
        warc = source["warc"]
        assert base64.b32encode(hashlib.sha1(body).digest()).decode() == warc["digest"]
        assert warc["url"] == doc["url"]
        if doc["tier"] == "archive_proven":
            assert utc(warc["timestamp"]) <= cutoff
    elif source.get("replay_url"):
        replay = REPLAY.fullmatch(source["replay_url"])
        assert replay and source["replay_url"].endswith("id_/" + doc["url"])
        assert utc(replay[1]) == parsedate_to_datetime(source["memento_datetime"])
        if doc["tier"] == "archive_proven":
            assert utc(replay[1]) <= cutoff
    else:
        assert doc["tier"] == "site_timestamped", "Archive-proven articles require a dated capture"
    url = urlsplit(doc["url"])
    assert url.hostname == "www.nba.com" and team_for_slug(url.path.split("/")[1], cutoff, config) == doc["team"]
    markup = body.decode("utf-8")
    article_body = source.get("article_body")
    if article_body in {"orl_sections", "clippers_notes"}:
        item = article_state(markup)
        game, = [g for g in history if g["game_id"] == doc["game_id"]]
        assert item["permalink"].rstrip("/") == doc["url"].rstrip("/") and item["title"].strip() == doc["title"]
        assert stamp(item["date"]) == stamp(doc["published_utc"]) <= cutoff
        assert stamp(item["modified"]) == stamp(doc["modified_utc"]) <= cutoff
        if article_body == "orl_sections":
            assert doc["team"] == "ORL"
            assert text == magic_notes(item, game, source)
        else:
            assert doc["team"] == "LAC" and item["id"] == source["post_id"]
            assert text == clippers_notes(item, source)
            opponent = game["away_team" if game["home_abbr"] == "LAC" else "home_team"].split()[-1]
            assert opponent.lower() in text.lower()
            matchup = post_game(dict(doc, title=opponent), history, config)
            assert matchup and matchup["game_id"] == doc["game_id"]
        return
    metadata = [json.loads(item) for item in re.findall(
        r'<script\b[^>]*type="application/ld\+json"[^>]*>(.*?)</script>', markup, re.I | re.S)]
    articles = [item for item in metadata if isinstance(item, dict) and item.get("@type") in {"Article", "NewsArticle"}]
    if source.get("article_body") == "game_notes_list":
        game, = [g for g in history if g["game_id"] == doc["game_id"]]
        assert url.path.rstrip("/").endswith(game["game_date_et"].replace("-", "")[2:])
        assert all(game[side + "_team"].split()[-1].lower() in doc["title"].lower() for side in ("away", "home"))
        canonical_urls = re.findall(r'<link\b[^>]*\brel="canonical"\s+href="([^"]+)"', markup, re.I)
        canonical_urls.extend(re.findall(r'<meta\b[^>]*\bproperty="og:url"\s+content="([^"]+)"', markup, re.I))
        if articles:
            article, = [item for item in articles if item.get("headline") == doc["title"]]
            page = article.get("mainEntityOfPage")
            if page:
                canonical_urls.append(page["@id"] if isinstance(page, dict) else page)
            for key, field in (("datePublished", "published_utc"), ("dateModified", "modified_utc")):
                if doc["tier"] == "site_timestamped" or field in doc or article.get(key):
                    assert stamp(article[key]) == stamp(doc[field]) <= cutoff
        else:
            assert doc["tier"] == "archive_proven"
            title, = re.findall(r"<title\b[^>]*>(.*?)</title>", markup, re.I | re.S)
            assert html.unescape(title).split(" | ")[0].strip() == doc["title"]
            assert "published_utc" not in doc and "modified_utc" not in doc
        urls = [urlsplit(html.unescape(u)) for u in canonical_urls]
        assert any((u.hostname, u.path.rstrip("/")) == (url.hostname, url.path.rstrip("/")) for u in urls)
        assert text == archived_notes_list(markup, doc["team"], source["game_notes_sections"])
        return
    article, = [item for item in articles if item.get("headline") == doc["title"]]
    page = article["mainEntityOfPage"]
    canonical = page["@id"] if isinstance(page, dict) else page
    if canonical != doc["url"]:
        assert canonical == url._replace(query="").geturl()
        assert all(k == "src" or k.startswith("utm_") for k, _ in parse_qsl(url.query, keep_blank_values=True))
    assert stamp(article["datePublished"]) == stamp(doc["published_utc"])
    assert stamp(article["dateModified"]) == stamp(doc["modified_utc"]) <= cutoff
    matchup = doc
    if source.get("article_body") == "hornets_additional_notes":
        lines = [inline_text(v) for v in re.findall(r"<li\b[^>]*>(.*?)</li>", markup, re.I | re.S)]
        fixture, = [line for line in lines if re.fullmatch(
            r"Charlotte Hornets\s*\(\d+-\d+\)\s+(?:vs\.?|at|@)\s+[^()]+\(\d+-\d+\)", line, re.I)]
        assert source["fixture_line"] == fixture
        matchup = dict(doc, title=fixture)
    game = post_game(matchup, history, config)
    if game is None and text.startswith("SERIES NOTES\n"):
        # Some headlines name only the city. The first series note identifies the dated fixture.
        first_note = text.splitlines()[1]
        official_game, = [g for g in history if g["game_id"] == doc["game_id"]]
        day = date.fromisoformat(official_game["game_date_et"])
        if re.search(rf"\b(?:{day:%B}|{day:%b}\.?)\s+{day.day}\b", first_note, re.I):
            game = post_game(dict(doc, title=doc["title"] + " " + first_note), history, config)
    assert game and game["game_id"] == doc["game_id"], "Archived article refers to another matchup"
    if source.get("article_body") == "contentExpanded":
        assert "game notes" in article["headline"].lower(), "Expected a dedicated game notes article"
        item = article_state(markup)
        assert item["permalink"] == doc["url"] and item["title"] == doc["title"]
        assert stamp(item["modified"]) == stamp(doc["modified_utc"])
        blocks = [b for b in item["contentExpanded"] if b["type"] in {"heading", "paragraph", "list", "table"}]
        assert text == blocks_text(blocks)
    elif source.get("article_body") == "hornets_additional_notes":
        assert doc["team"] == "CHA" and source["game_notes_sections"] == ["Additional Notes"]
        heading = (r"(?:<h[1-6]\b[^>]*>\s*(?:<strong>)?Additional Notes(?:</strong>)?\s*</h[1-6]>"
                   r"|<p\b[^>]*>\s*<strong>\s*Additional Notes\s*</strong>\s*</p>)")
        paragraph, = re.findall(heading + r"\s*<p\b[^>]*>(.*?)</p>", markup, re.I | re.S)
        assert text == "Additional Notes\n" + inline_text(paragraph)
    else:
        assert text == archived_article_sections(markup, source["game_notes_sections"])


def validate(directory=DATA, history_directory=None, *, rebuild_pairs=False):
    if rebuild_pairs and (history_directory is None or Path(history_directory).resolve() == Path(directory).resolve()):
        raise ValueError("Rebuilding the pair index requires a separate supplement and frozen history directory")
    directory = Path(directory)
    config = json.loads(CONFIG_PATH.read_text())
    history = load_history(config, directory=history_directory or directory)
    games, before = {g["game_id"]: g for g in history}, records_before(history)
    approved = read_rows(directory / "approved.jsonl")
    from nba_dataset import resolve_source_path
    if (directory / "bam_manifest.json").exists():
        from notes_snapshot import _verify_shared_files
        _verify_shared_files(directory)
    texts = note_texts(directory) if (directory / "note_texts.parquet").exists() else None
    keys = [(d["game_id"], d["team"]) for d in approved]
    assert len(keys) == len(set(keys)), "More than one approved document per team-game"
    for d in approved:
        assert not d["reasons"], d
        assert not OUTCOME_FIELDS.intersection(d), f"Outcome field in document record: {d['game_id']}"
        game, cutoff = games[d["game_id"]], stamp(d["cutoff_utc"])
        assert cutoff == stamp(game["scheduled_start_utc"]) - timedelta(minutes=config["cutoff_minutes"])
        text = note_text(d, directory=directory, texts=texts)
        if d["kind"] == "html_post":
            source = d["source"]
            if d.get("published_utc"):
                assert stamp(d["published_utc"]) <= cutoff, f"Post published after cutoff: {d['url']}"
            else:
                assert d["tier"] == "archive_proven" and source.get("article_body") == "game_notes_list"
            if source.get("raw_format") == "html":
                raw = resolve_source_path(ROOT, source["raw_path"]).read_bytes()
                validate_archived_article(d, raw, cutoff, history, config, text)
            elif "game_notes_sections" in source:
                from notes_snapshot import article_item
                item = article_item(d)
                assert item["title"] == d["title"] and item["id"] == source["post_id"]
                assert stamp(item["date"]) == stamp(d["published_utc"])
                assert stamp(item["modified"]) == stamp(d["modified_utc"]) <= cutoff
                blocks = item["contentExpanded"]
                assert urlsplit(d["url"]).hostname == "www.nba.com"
                assert team_for_slug(urlsplit(d["url"]).path.split("/")[1], cutoff, config) == d["team"]
                article = dict(d, title=item["title"] + " " + blocks_text(blocks[:3]))
                if d["team"] != "PHX":
                    matchup = post_game(article, history, config)
                    assert matchup and matchup["game_id"] == d["game_id"]
                indices, headings = api_notes_blocks(item, game, d["team"])
                assert headings == source["game_notes_sections"] and indices == source["content_expanded_block_indices"]
                assert text == blocks_text([blocks[i] for i in indices])
            if source.get("raw_format") != "html":
                api = resolve_source_path(ROOT, source["api_raw_path"])
                assert hashlib.sha256(api.read_bytes()).hexdigest() == source["api_sha256"], "API response checksum changed"
        else:
            source = d["source"]
            body = resolve_source_path(ROOT, source["raw_path"]).read_bytes()
            assert hashlib.sha256(body).hexdigest() == source["sha256"], \
                f"Raw document checksum changed: {source['raw_path']}"
            if "host_page_range" in source:
                first, last = source["page_range"]
                host_first, host_last = source["host_page_range"]
                assert 1 <= host_first <= host_last < first <= last
                assert {d["team"], source["host_team"]} == {game["away_abbr"], game["home_abbr"]}
                assert source["issuing_team"] == d["team"]
                pages = re.findall(r"^=== PDF PAGE (\d+) ===$", text, re.M)
                assert list(map(int, pages)) == list(range(first, last + 1))
            if d["kind"] == "archived_origin":
                headers = source["archived_response_headers"]
                assert d["tier"] == "site_timestamped"
                assert source["last_modified"] == (headers.get("x-archive-orig-last-modified") or headers.get("last-modified"))
                if "replay_url" in source:
                    replay = re.fullmatch(r"https://(?:web\.archive\.org/web|arquivo\.pt/noFrame/replay)/(\d{14})id_/(.+)", source["replay_url"])
                    assert replay and replay[2] == source["url"]
                    captured = parsedate_to_datetime(source["memento_datetime"])
                    assert utc(replay[1]) == captured
                else:
                    assert urlsplit(source["warc_url"]).hostname == "data.commoncrawl.org"
                    assert int(source["warc_offset"]) >= 0 and int(source["warc_length"]) > 0
                    captured = stamp(source["warc_date"])
                assert parsedate_to_datetime(source["last_modified"]) <= captured
            if "cdx_digest" in source:
                assert base64.b32encode(hashlib.sha1(body).digest()).decode() == source["cdx_digest"]
            if source.get("raw_format") == "pdf_prefix":
                assert source["warc_truncated"] == "length" and source["scope"] == "first_page_excerpt"
                assert len(body) == source["captured_bytes"] < source["original_bytes"]
                preview = (ROOT / source["preview_path"]).read_bytes()
                assert hashlib.sha256(preview).hexdigest() == source["preview_sha256"]
            if d["tier"] == "archive_proven":
                match = REPLAY.fullmatch(source["replay_url"].replace("http://", "https://", 1))
                assert match and utc(match[1]) == parsedate_to_datetime(source["memento_datetime"]) <= cutoff, \
                    f"Archive replay not before cutoff: {source['replay_url']}"
            else:
                assert parsedate_to_datetime(source["last_modified"]) <= cutoff, f"CDN file modified after cutoff: {source['url']}"
        if d.get("text_sha256"):
            assert hashlib.sha256(text.encode()).hexdigest() == d["text_sha256"], "Extracted text checksum changed"
        flags = postgame_flags(text, dict(game, home_record_before=before[d["game_id"], "home"],
                                          away_record_before=before[d["game_id"], "away"]))
        assert not flags, f"Result of the game found in {d['text_path']}: {flags}"
    if rebuild_pairs or (directory / "pairs.csv").exists():
        validate_pairs(directory / "pairs.csv", Path(history_directory or DATA), approved, rebuild_pairs)
    tiers = {t: sum(d["tier"] == t for d in approved) for t in ("archive_proven", "site_timestamped")}
    print(f"PASS: {len(approved)} team-game documents ({len({d['game_id'] for d in approved})} games; {tiers}); "
          "checksums reproduce, evidence predates every cutoff, no game results in text, no outcome fields.")
    return {"documents": len(approved), "games": len({d["game_id"] for d in approved}), "tiers": tiers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA, help="Shared processed directory, including a staged candidate")
    parser.add_argument("--history-dataset", type=Path, help="Shared game history for a standalone notes supplement")
    parser.add_argument("--rebuild-pairs", action="store_true", help="Rebuild the supplement CSV from verified source records")
    args = parser.parse_args()
    validate(args.dataset, args.history_dataset, rebuild_pairs=args.rebuild_pairs)


if __name__ == "__main__":
    main()
