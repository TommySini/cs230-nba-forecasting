"""Checks for game-notes v2 matching: team slugs, stale versions, windows, dated files and header checks."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from datetime import date
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_notes_v2 as notes
import capture_pregame_notes as prospective
import collect_recent_articles as articles
from notes_snapshot import availability_time
from collect_pilot import stamp
from validate_notes_v2 import api_notes_blocks, archived_notes_list

CONFIG = json.loads(notes.CONFIG_PATH.read_text())


def game(game_id, start, home, away, season=2024, home_score=110, away_score=100, date=None):
    return {"game_id": game_id, "scheduled_start_utc": start, "game_date_et": date or start[:10], "season": season,
            "home_abbr": home, "away_abbr": away, "home_team": {"BOS": "Boston Celtics", "NYK": "New York Knicks",
            "PHI": "Philadelphia 76ers", "CLE": "Cleveland Cavaliers"}[home],
            "away_team": {"BOS": "Boston Celtics", "NYK": "New York Knicks", "PHI": "Philadelphia 76ers",
                          "CLE": "Cleveland Cavaliers"}[away], "home_score": home_score, "away_score": away_score}


def capture(ts, original, digest, status="200"):
    return {"timestamp": ts, "original": original, "digest": digest, "statuscode": status, "cdx_source": "x"}


class NotesV2Tests(unittest.TestCase):
    def test_team_site_revision_and_game_tag(self):
        first = game("g1", "2026-11-01T23:00Z", "BOS", "CLE")
        second = game("g2", "2026-11-03T23:00Z", "NYK", "BOS")
        games = [first, second]
        url = "https://www.nba.com/celtics/news/knicks-preview"
        item = dict(title="11/3 Game Preview: Celtics at Knicks", date="2026-11-01T12:00Z",
                    modified="2026-11-03T22:00Z", type="article", status="publish", permalink=url,
                    taxonomy={"games": {"2": "11/03/2026 BOS@NYK 2"}},
                    contentExpanded=[{"type": "paragraph", "text": "A pregame matchup. " * 30},
                                     {"type": "nba/standings", "text": "live scores"}])

        def record():
            props = {"props": {"pageProps": {"pageObject": item}}}
            raw = ('<script id="__NEXT_DATA__">' + json.dumps(props) + '</script>').encode()
            return articles.article_record("BOS", url, raw, games, notes.records_before(games), 60)

        self.assertEqual(record()["game_id"], "g2")
        self.assertNotIn("live scores", record()["text"])
        item["modified"] = "2026-11-03T22:00:01Z"
        self.assertIsNone(record())
        item["modified"] = item["date"]
        item["title"] = "11/1 Game Preview: Celtics at Knicks"
        self.assertIsNone(record())

    def test_game_notes_section_stops_at_end_of_list(self):
        blocks = [{"type": "heading", "text": "Noteworthy"},
                  {"type": "list", "html": "<ul><li>" + "Three-point defense " * 12 + "</li></ul>"},
                  {"type": "heading", "text": "Broadcast information"},
                  {"type": "paragraph", "text": "Buy tickets"}]
        genre, body = articles.article_body("IND", {"title": "Game Preview", "contentExpanded": blocks})
        self.assertEqual(genre, "notes_section")
        self.assertIn("Three-point defense", body)
        self.assertNotIn("Buy tickets", body)

    def test_scheduled_pass_uses_eastern_date_and_retries_only_unfinished_prior_slates(self):
        with tempfile.TemporaryDirectory() as staging:
            directory = Path(staging)
            for day in ("2026-11-26", "2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30"):
                (directory / day).mkdir()
                (directory / day / "manifest.json").write_text("{}")
            (directory / "2026-11-26/outcomes.jsonl").touch()
            with patch.object(prospective, "capture") as capture, patch.object(prospective, "save_outcomes") as finals:
                finals.side_effect = [ValueError("unfinished"), None]
                with self.assertRaisesRegex(RuntimeError, "unfinished"):
                    prospective.scheduled_pass(stamp("2026-11-30T01:30Z"), directory, CONFIG)
                capture.assert_called_once_with(date(2026, 11, 29), directory / "2026-11-29", CONFIG)
                self.assertEqual([c.args[0].day for c in finals.call_args_list], [27, 28])

    def test_prospective_stale_masthead_overrides_future_schedule_mention(self):
        g = game("g", "2026-12-04T23:00Z", "PHI", "CLE")
        before = {("g", "home"): (9, 8), ("g", "away"): (8, 9)}
        front = ("Cleveland Cavaliers at Boston Celtics Tuesday, December 1st, 2026. "
                 "Upcoming: December 4 Philadelphia 76ers. " + "notes " * 110)
        self.assertIn("masthead_date_mismatch", prospective.slate_header_flags(front, g, "CLE", before, CONFIG))

    def test_final_scoreboard_requires_completed_matching_games_and_keeps_labels_separate(self):
        day = date(2026, 11, 23)
        teams = [{"homeAway": side, "score": score, "team": {"abbreviation": team, "displayName": team}}
                 for side, score, team in (("home", "99", "PHI"), ("away", "104", "POR"))]
        event = {"id": "1", "season": {"type": 2, "year": 2027},
                 "status": {"type": {"completed": False, "description": "Final"}},
                 "competitions": [{"date": "2026-11-24T01:00Z", "competitors": teams}]}
        games = {"espn:1": {"game_date_et": day.isoformat(), "home_abbr": "PHI", "away_abbr": "POR"}}
        def records():
            return prospective.final_records(day, games, json.dumps({"events": [event]}).encode(), "scoreboard")
        with self.assertRaisesRegex(ValueError, "awaiting confirmed finals"):
            records()
        event["status"]["type"]["completed"] = True
        result, = records()
        self.assertEqual((result["home_points"], result["away_points"], result["home_win"]), (99, 104, 0))
        games["espn:1"].update(home_abbr="POR", away_abbr="PHI")
        with self.assertRaisesRegex(ValueError, "unexpected final matchup"):
            records()

    def test_prospective_capture_excludes_finished_games_and_pdfs_received_after_cutoff(self):
        day = date(2099, 11, 23)
        event = {"id": "123", "season": {"type": 2}, "date": "2099-11-24T00:00Z", "status": {"type": {"state": "pre"}},
                 "competitions": [{"competitors": [
                     {"homeAway": side, "team": {"abbreviation": team, "displayName": name}, "records": []}
                     for side, team, name in (("home", "PHI", "Philadelphia 76ers"), ("away", "POR", "Portland Trail Blazers"))]}]}
        slate = {"events": [event, dict(event, id="final", status={"type": {"state": "post"}})]}
        def fetch(url, *, pdf=False):
            if pdf:
                return b"%PDF-1.5", {"retrieved_at_utc": "2099-11-23T23:00:01Z"}
            return json.dumps(slate).encode(), {"sha256": "a" * 64}
        with tempfile.TemporaryDirectory() as staging, patch.object(prospective, "fetch", side_effect=fetch):
            prospective.capture(day, Path(staging), CONFIG)
            games = json.loads((Path(staging) / "manifest.json").read_text())["games"]
            self.assertEqual(set(games), {"espn:123"})
            self.assertEqual(games["espn:123"]["sources"], {})

    def test_archived_section_uses_only_the_list_next_to_its_heading(self):
        markup = ("<h3>Game recap</h3><ul><li>Other game</li></ul>"
                  "<h3>Noteworthy</h3><ul><li>First &amp; second</li><li>Third</li></ul>"
                  "<h3>Tickets</h3><ul><li>Promotions</li></ul>")
        self.assertEqual(archived_notes_list(markup, "IND", ["Noteworthy"]),
                         "Noteworthy\n• First & second\n• Third")
        with self.assertRaises(AssertionError):
            archived_notes_list(markup.replace("Noteworthy", "Preview"), "IND", ["Noteworthy"])

    def test_archived_html_with_no_revision_date_uses_its_capture_time(self):
        article = {"kind": "html_post", "tier": "archive_proven",
                   "source": {"memento_datetime": "Fri, 01 Mar 2024 18:30:00 GMT"}}
        self.assertEqual(availability_time(article), stamp("2024-03-01T18:30:00Z"))

    def test_suns_notes_require_the_dated_home_and_away_pairing(self):
        fixture = {"game_date_et": "2025-03-21", "away_abbr": "CLE", "home_abbr": "PHX"}
        item = {"taxonomy": {"games": {"123": "03/21/2025 CLE@PHX 123"}},
                "contentExpanded": [{"type": "heading", "text": "Notes"}, {"type": "list"},
                                    {"type": "heading", "text": "Tickets"}, {"type": "list"}]}
        self.assertEqual(api_notes_blocks(item, fixture, "PHX"), ([0, 1], ["Notes"]))
        with self.assertRaises(AssertionError):
            api_notes_blocks(item, dict(fixture, home_abbr="CLE", away_abbr="PHX"), "PHX")

    def test_slugs_follow_franchise_history_and_query_variants(self):
        when = stamp("2013-01-05T12:00:00Z")
        self.assertEqual(notes.slug_team("http://www.nba.com/gamenotes/hornets.pdf", when, CONFIG), "NOP")
        self.assertEqual(notes.slug_team("https://www.nba.com/gamenotes/hornets.pdf", stamp("2016-01-05T12:00:00Z"), CONFIG), "CHA")
        self.assertIsNone(notes.slug_team("https://www.nba.com/gamenotes/hornets.pdf", stamp("2014-01-05T12:00:00Z"), CONFIG))
        self.assertEqual(notes.slug_team("https://www.nba.com/gamenotes/lakers.pdf?ls=footer_nav", when, CONFIG), "LAL")
        self.assertEqual(notes.slug_team("http://www.nba.com/gamenotes//warriors.pdf", when, CONFIG), "GSW")

    def test_placeholder_shared_across_teams_is_dropped(self):
        caps = [capture("20250101120000", "https://www.nba.com/gamenotes/celtics.pdf", "EMPTY"),
                capture("20250101120500", "https://www.nba.com/gamenotes/knicks.pdf", "EMPTY"),
                capture("20250101121000", "https://www.nba.com/gamenotes/knicks.pdf", "REAL")]
        self.assertEqual([v["digest"] for v in notes.rolling_versions(caps, CONFIG)], ["REAL"])

    def test_stale_previous_game_packet_is_not_matched(self):
        history = [game("g1", "2025-01-02T00:30:00Z", "BOS", "NYK", date="2025-01-01"),
                   game("g2", "2025-01-04T00:30:00Z", "BOS", "PHI", date="2025-01-03")]
        caps = [capture("20250101150000", "https://www.nba.com/gamenotes/celtics.pdf", "D1"),   # notes for g1
                capture("20250102150000", "https://www.nba.com/gamenotes/celtics.pdf", "D1")]   # same file, after g1
        matched = notes.match_rolling(notes.rolling_versions(caps, CONFIG), history, CONFIG)
        self.assertEqual([(m["game_id"], m["digest"]) for m in matched], [("g1", "D1")])

    def test_latest_new_version_before_cutoff_wins_and_after_cutoff_is_ignored(self):
        history = [game("g1", "2025-01-02T00:30:00Z", "BOS", "NYK", date="2025-01-01")]
        caps = [capture("20250101140000", "https://www.nba.com/gamenotes/celtics.pdf", "A"),
                capture("20250101210000", "https://www.nba.com/gamenotes/celtics.pdf", "B"),
                capture("20250101233500", "https://www.nba.com/gamenotes/celtics.pdf", "C")]  # after 23:30 cutoff
        matched = notes.match_rolling(notes.rolling_versions(caps, CONFIG), history, CONFIG)
        self.assertEqual([(m["digest"], m["alternates"]) for m in matched if m["team"] == "BOS"], [("B", 1)])

    def test_dated_file_maps_to_exact_game(self):
        history = [game("g9", "2025-02-22T00:30:00Z", "CLE", "NYK", date="2025-02-21")]
        caps = [capture("20250221150000", "https://cdn.nba.com/teams/uploads/sites/1610612739/2025/02/250221-nykcle-notes.pdf", "X")]
        archived, live = notes.match_dated(caps, history, CONFIG)
        self.assertEqual([(c["game_id"], c["tier"]) for c in archived], [("g9", "archive_proven")])
        self.assertTrue(live[0]["url"].endswith("2025/02/250221-nykcle-notes.pdf"))

    def test_header_checks_accept_matching_and_reject_contradicting_records(self):
        g = game("g1", "2025-01-02T00:30:00Z", "BOS", "NYK", date="2025-01-01")
        before = {("g1", "home"): (20, 10), ("g1", "away"): (18, 12)}
        front = "BOSTON CELTICS (20-10) vs NEW YORK KNICKS (18-12) January 1, 2025 TD Garden " + "word " * 120
        self.assertEqual(notes.header_checks(front, g, "BOS", before, CONFIG)[0], [])
        stale = "BOSTON CELTICS (19-10) vs NEW YORK KNICKS (18-12) January 1, 2025 " + "word " * 120
        self.assertIn("home_record_contradicts_history", notes.header_checks(stale, g, "BOS", before, CONFIG)[0])
        wrong_day = "BOSTON CELTICS vs NEW YORK KNICKS December 30, 2024 " + "word " * 120
        self.assertIn("header_date_missing", notes.header_checks(wrong_day, g, "BOS", before, CONFIG)[0])
        undated = "BOSTON CELTICS (20-10) vs NEW YORK KNICKS (18-12) Game #31 TD Garden " + "word " * 120
        self.assertEqual(notes.header_checks(undated, g, "BOS", before, CONFIG)[0], [])
        undated_stale = "BOSTON CELTICS (19-10) vs NEW YORK KNICKS (18-12) Game #30 " + "word " * 120
        self.assertIn("header_date_missing", notes.header_checks(undated_stale, g, "BOS", before, CONFIG)[0])

    def test_one_document_per_team_game_prefers_archive_proof(self):
        site = {"game_id": "g1", "team": "CLE", "tier": "site_timestamped", "reasons": [], "words": 900}
        archive = {"game_id": "g1", "team": "CLE", "tier": "archive_proven", "reasons": [], "words": 500,
                   "capture_timestamp": "20250101120000"}
        rejected = {"game_id": "g1", "team": "CLE", "tier": "archive_proven", "reasons": ["postgame_content"],
                    "capture_timestamp": "20250101220000"}
        self.assertIs(notes.choose([site, rejected, archive])[0], archive)

    def test_post_title_date_maps_to_game(self):
        history = [game("g5", "2026-10-31T00:00:00Z", "NYK", "PHI", season=2026, date="2026-10-30")]
        post = {"team": "NYK", "title": "Knicks vs 76ers Game Notes | October 30, 2026"}
        self.assertEqual(notes.post_game(post, history, CONFIG)["game_id"], "g5")
        post = {"team": "NYK", "title": "Game Notes: Knicks at 76ers (Oct. 30, 2026)"}
        self.assertEqual(notes.post_game(post, history, CONFIG)["game_id"], "g5")

    def test_undated_post_maps_to_next_game_against_named_opponent(self):
        history = [game("g5", "2026-10-31T00:00:00Z", "NYK", "PHI", season=2026, date="2026-10-30")]
        post = {"team": "NYK", "title": "Game Notes: Knicks (3-2) vs. 76ers (2-3)", "published_utc": "2026-10-30T15:00:00Z"}
        self.assertEqual(notes.post_game(post, history, CONFIG)["game_id"], "g5")
        self.assertIsNone(notes.post_game(dict(post, title="Game Notes: Knicks vs. Celtics"), history, CONFIG))
        self.assertIsNone(notes.post_game(dict(post, published_utc="2026-10-31T01:00:00Z"), history, CONFIG))


if __name__ == "__main__":
    unittest.main()
