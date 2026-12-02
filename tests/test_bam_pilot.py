"""End-to-end pilot orchestration on synthetic games: research rounds, rows, Bedrock teacher stages, bundle."""
import copy
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bam_bedrock as bedrock
import bam_concepts as concepts
import bam_pilot as pilot
import bam_research as research
import bam_train_contract as contract
import local_research
import test_bam_research as research_fixture
import test_bam_train_contract as contract_fixture

TAXONOMY = concepts.load_taxonomy()


def role(provider, model, bedrock_id):
    return {"api": {"provider": provider, "model": model, "context_window_tokens": 128000, "max_output_tokens": 16000},
            "bedrock_model_id": bedrock_id, "region": "us-west-2",
            "price_per_million_input_usd": 0.15, "price_per_million_output_usd": 0.6}


def ready_config():
    config = pilot.load_config()
    config.update(candidate_games=24, pilot_games=16)
    config["teacher"] = role("openai", "gpt-oss-120b", "openai.gpt-oss-120b-1:0")
    config["reviewer"] = role("deepseek", "deepseek-v3.2", "deepseek.v3-2")
    return config


class FakeBedrock:
    def __init__(self, fail_stage=None):
        self.calls, self.fail_stage = [], fail_stage

    def converse(self, **params):
        payload = json.loads(params["messages"][0]["content"][0]["text"])
        self.calls.append(params["modelId"])
        if "normalized_postgame_sources" in payload:
            text = {"general": [{"observation": "Brown did not play.", "foreseeable_signal": "Pregame rotation uncertainty.",
                                 "unforeseeable": "The outcome was uncertain.", "citations": [{"source_id": "p1", "page": 1, "lines": [1]}]}],
                    "timeline": ["Observed after tipoff."], "market_view": "Unavailable."}
        elif "concept_definitions" in payload:
            items = [{"name": n, "score": 0, "evidence_present": False, "decisive": False, "citations": [],
                      "rationale": "Not addressed."} for n in concepts.candidate_names(TAXONOMY)]
            items[0] = {"name": items[0]["name"], "score": .5, "evidence_present": True, "decisive": True,
                        "citations": [{"source_id": "s1", "page": 1, "lines": [1]}], "rationale": "Brown is questionable."}
            text = {"concepts": items}
        elif "candidate" in payload:
            text = {"decisions": [research_fixture.review_decision(f) for f in research.all_findings(payload["candidate"])],
                    "report_verdict": "supported", "report_reason": "Supported and qualified."}
        else:
            text = {"modules": [research_fixture.module_output(m) for m in research.MODULES]}
        return {"output": {"message": {"content": [{"text": json.dumps(text)}]}}, "stopReason": "end_turn",
                "usage": {"inputTokens": 1000, "outputTokens": 200}}


class FakeNumeric:
    def __init__(self, games):
        self.games = games
        self.booster_seasons = []

    def features(self, game_id):
        features = {name: 0.0 for name in contract.FEATURE_NAMES}
        return features, {"history_max_date": "2024-01-01", "history_game_ids": ["prior-feature-game"],
                          "normalized_history_sha256": "d" * 64, "features_sha256": research.value_hash(features)}

    def booster(self, season):
        self.booster_seasons.append(season)
        return {"training_max_date": "2023-12-01", "imputer_fit_max_date": "2023-12-01", "training_game_ids": ["earlier-game"],
                "training_inputs_sha256": "b" * 64, "feature_schema_sha256": research.value_hash(list(contract.FEATURE_NAMES)),
                "model_sha256": "c" * 64}


def run_scouting(run, config, games):
    prepared = pilot.stage_research(run, config, games)
    directory = Path(prepared["round"])
    def generate(batch, limit):
        # Deliberately short, uncited text checks that raw responses are retained.
        return [{"text": "  Original writer output.  ", "finish_reason": "length"} for messages in batch]
    pilot.generate_scouting(directory, pilot.read_json(directory / "request.json"), str.split, generate)
    return pilot.stage_ingest(run, directory, games)


class PilotEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games = {f"g{i}": contract_fixture.fixture_game(f"g{i}") for i in range(16)}
        for game in cls.games.values():
            home = game["sources"][0]
            home["source_kind"] = "pdf"
            home["pages"][1]["lines"] = [{"line": 1, "text": "Second page of the original notes about the home team."}]
            away = copy.deepcopy(home)
            away.update(source_id="s2", publisher="MIA", sha256="b"*64)
            game["sources"].append(away)
        cls.config = ready_config()

    def test_teacher_first_inference_reuses_exact_pregame_messages(self):
        games = {"g0": self.games["g0"]}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(pilot.stage_research(temp, self.config, games)["round"])
            spec = pilot.read_json(directory / "request.json")
            spec["config"]["teacher_first"] = True
            game = spec["games"][0]
            expected = [pilot.direct_scout_messages(game, game["packets"], role)[0]
                        for role in research.SCOUT_ROLES]
            def final(batch, limit):
                self.assertEqual(batch, expected)
                return [{"text": "scout report", "finish_reason": "stop"} for _ in batch]
            pilot.generate_scouting(directory, spec, str.split, self.fail, generate_final=final)

    def test_production_writer_keeps_base_reads_and_adapts_all_three_final_sections(self):
        games = {"g0": self.games["g0"]}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(pilot.stage_research(temp, self.config, games)["round"])
            spec = pilot.read_json(directory / "request.json")
            def response(text):
                return lambda batch, limit: [{"text": text, "finish_reason": "stop"} for _ in batch]
            pilot.generate_scouting(directory, spec, str.split, response("source reading"),
                                    generate_final=response("adapted report"))
            trace = pilot.read_json(directory / "output/g0/trace.json")
            self.assertTrue(all(c["text"] == "source reading" for c in trace["calls"] if "publisher" in c))
            final = [c["text"] for c in trace["calls"] if "publisher" not in c]
            self.assertEqual(final, ["adapted report"] * 3)

    def postgame(self):
        records = {}
        for game_id in self.games:
            record = json.loads(json.dumps(research_fixture.postgame()).replace("2025", "2024"))
            record["game_id"] = game_id
            records[game_id] = record
        return records

    def test_deferred_controller_uses_only_packed_inputs_and_scout_files(self):
        games = dict(list(self.games.items())[:2])
        numeric = FakeNumeric({gid: {"season": 2023} for gid in games})
        with tempfile.TemporaryDirectory() as directory:
            run, remote = Path(directory) / "local", Path(directory) / "controller"
            run_scouting(run, self.config, games)
            pilot.write_json(run / "games.json", {"game_ids": list(games)})
            (run / "postgame").mkdir()
            (run / "postgame/records.jsonl").write_bytes(pilot.encode(self.postgame()[gid] for gid in games))
            with patch.object(pilot, "load_games", return_value=games), patch.object(pilot, "Numeric", return_value=numeric):
                bundle = pilot.stage_teacher_pack(run, after_scouting=True)
            with tarfile.open(bundle["input"]) as archive:
                archive.extractall(remote, filter="data")
            outputs = Path("research/rounds/000-researcher/output")
            (remote / outputs).symlink_to(run / outputs, target_is_directory=True)
            with (patch.dict(sys.modules, {"nba_dataset": None, "pyarrow": None}),
                  patch.object(pilot, "Numeric", side_effect=AssertionError("unavailable on controller"))):
                self.assertEqual(pilot.stage_rows(remote, self.config), {"rows": 2})
            self.assertEqual(list(sorted(pilot.load_rows(remote))), sorted(games))

    def test_pilot_uses_four_teacher_calls_per_game_at_learning_run_size(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            progress = run_scouting(run, self.config, self.games)
            self.assertEqual(len(progress["reports"]), 16)
            seasons = [2022, 2023] * 8
            numeric = FakeNumeric({gid: {"season": season} for gid, season in zip(self.games, seasons)})
            self.assertEqual(pilot.stage_rows(run, self.config, self.games, numeric=numeric)["rows"], 16)
            self.assertEqual(numeric.booster_seasons, seasons)
            rows, postgame = pilot.load_rows(run), self.postgame()
            dry = pilot.stage_teacher(run, self.config, dry_run=True, rows=rows, postgame=postgame)
            self.assertTrue(dry["dry_run"]); self.assertEqual(dry["requests"], 16); self.assertGreater(dry["worst_case_cents"], 0)
            client = FakeBedrock()
            result = pilot.stage_teacher(run, self.config, client=client, rows=rows, postgame=postgame)
            self.assertEqual(result["games"], {"ready_for_manual_review": 16})
            self.assertEqual(client.calls, [self.config["teacher"]["bedrock_model_id"]] * 64)
            again = FakeBedrock()
            self.assertEqual(pilot.stage_teacher(run, self.config, client=again, rows=rows, postgame=postgame), result)
            self.assertEqual(again.calls, [])

    def test_scouting_completes_once_and_retains_raw_uncited_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            result = run_scouting(run, self.config, {"g0": self.games["g0"]})
            report = Path(result["reports"][0])
            self.assertEqual(report.read_text().count("  Original writer output.  "), 3)
            trace = pilot.read_json(report.with_name("trace.json"))
            self.assertEqual([r["role"] for r in trace["calls"] if "publisher" not in r],
                             list(research.SCOUT_ROLES))
            self.assertEqual(len(trace["calls"]), 7)
            self.assertFalse((run / "teacher").exists())

    def test_single_selected_game_continues_truncated_output_and_pairs_role_scoped_examples(self):
        selected = dict(list(self.games.items())[:2])

        class Teacher(FakeBedrock):
            def converse(self, **params):
                self.calls.append(params)
                continuation = len(params["messages"][0]["content"]) > 1
                return {"output": {"message": {"content": [{"text": "complete." if continuation else "Original <draft> "}] }},
                        "stopReason": "end_turn" if continuation else "max_tokens",
                        "usage": {"inputTokens": 100, "outputTokens": 30}}

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            run_scouting(run, self.config, selected)
            pilot.stage_rows(run, self.config, games=selected, numeric=FakeNumeric(selected),
                             seasons={gid: 2023 for gid in selected})
            client = Teacher()
            result = pilot.stage_teacher(run, self.config, client=client, postgame=self.postgame(), game_id="g1")
            self.assertEqual(result["games"], {"ready_for_manual_review": 1})
            self.assertEqual(len(client.calls), 8)
            roots = [json.loads(call["messages"][0]["content"][0]["text"]) for call in client.calls[::2]]
            self.assertTrue(all(p["game"]["game_id"] == "g1" and p["output_schema"] == "prose" for p in roots))
            self.assertEqual([p["role"] for p in roots[1:]], list(research.SCOUT_ROLES))
            for payload in roots[1:]:
                self.assertEqual(payload["training_only_postmortem"], "Original <draft> complete.")
                evidence = payload["pregame_evidence"]
                for team in (payload["game"]["home_abbr"], payload["game"]["away_abbr"]):
                    self.assertEqual(f"[{team} packet p." in evidence, team in payload["publishers"])
            review = Path(pilot.stage_inspect(run)["review"]).read_text()
            self.assertEqual(review.count("Original &lt;draft&gt; complete."), 4)
            self.assertEqual(review.count("Teacher rewrite"), 3)
            self.assertNotIn("Concept labels", review)
            self.assertFalse((run / "teacher/reviews/g0.json").exists())
            self.assertFalse((run / "bundle").exists())

    def test_unready_config_blocks_paid_teacher_work(self):
        config = pilot.load_config()
        config["teacher"]["price_per_million_input_usd"] = None
        blockers = pilot.readiness(config)
        self.assertTrue(any(b.startswith("teacher") for b in blockers))
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "not ready"):
            pilot.stage_teacher(directory, config, rows={}, postgame={})
        self.assertEqual(pilot.readiness(ready_config()), [])

    def test_candidate_selection_is_deterministic_and_spread(self):
        rows = [{"game_id": f"x{i}", "split": "train", "season": 2022 + i % 2, "p_boost": (i % 10) / 10 + .05, "forecast_eligible": True,
                 "game_date_et": f"{2023 + i % 2}-01-{i % 28 + 1:02d}",
                 "home_abbr": ["CLE", "DET", "MEM"][i % 3], "away_abbr": "PHI",
                 "sources": [{"publisher": ["CLE", "DET", "MEM"][i % 3], "source_kind": "pdf"}]} for i in range(60)]
        pairs = {r["game_id"]: {"home": r["home_abbr"], "away": "PHI", "home_format": "pdf", "away_format": "pdf"}
                 for r in rows[1:]}
        pairs["x1"]["away_format"] = "pdf_excerpt"
        pairs["x2"]["away_format"] = "html_notes"
        for split, season in (("dev", 2024), ("test", 2025)):
            rows.append(dict(rows[3], game_id=split, split=split, season=season))
            pairs[split] = pairs["x3"]
        config = dict(self.config, candidate_games=12)
        first, second = pilot.choose_candidates(rows, config, pairs), pilot.choose_candidates(rows, config, pairs)
        self.assertEqual([r["game_id"] for r in first], [r["game_id"] for r in second])
        self.assertEqual(len({r["sources"][0]["publisher"] for r in first}), 3)
        self.assertLess(min(r["p_boost"] for r in first), .2); self.assertGreater(max(r["p_boost"] for r in first), .8)
        all_pdf = pilot.choose_candidates(rows, dict(config, candidate_games=57), pairs)
        self.assertEqual({r["game_id"] for r in all_pdf}, set(pairs) - {"x1", "x2", "dev", "test"})
        self.assertEqual({r["season"] for r in all_pdf}, {2022, 2023})
        all_formats = pilot.choose_candidates(rows, dict(config, candidate_games=59, pdf_only=False), pairs)
        self.assertEqual({r["game_id"] for r in all_formats}, set(pairs) - {"dev", "test"})

    def test_one_publisher_cannot_be_used_for_both_teams(self):
        game = self.games["g0"]
        source = game["sources"][0]
        with self.assertRaisesRegex(ValueError, "requires both teams"):
            pilot.with_team_notes(dict(game, sources=[source, dict(source, source_id="second")]))

    def test_local_research_keeps_role_evidence_separate(self):
        calls = []
        def answer(requests, limit, **context):
            calls.append(requests)
            if "publisher" not in context:
                return {role: "supported " * 155 + "[CLE p.1] [PHI p.1]" for role in requests}
            return {role: f"observation by {role} from {context.get('publisher', 'final')}" for role in requests}
        local_research.research({"home_abbr": "CLE", "away_abbr": "PHI", "game_date_et": "2024-02-12"},
                                {"CLE": ["home source"], "PHI": ["away source"]}, str.split, answer)
        self.assertEqual([list(c) for c in calls], [["Home team", "Matchup"], ["Away team", "Matchup"],
                                                   ["Home team", "Away team", "Matchup"]])
        for call in calls[:2]:
            a, b = call.values()
            self.assertEqual(a.split("End of source.")[0], b.split("End of source.")[0])
        self.assertNotIn("away source", calls[2]["Home team"])
        self.assertNotIn("home source", calls[2]["Away team"])
        self.assertIn("Passage: home source", calls[2]["Matchup"])
        self.assertIn("Passage: away source", calls[2]["Matchup"])
        self.assertNotIn("observation by", calls[2]["Matchup"])

    def test_mostly_unreadable_pdf_stops_local_scouting(self):
        pages = [{"lines": [{"text": line}]} for line in
                 ("➢", "%26\x02\x07\x01" * 250, "Boston 11–5 at Golden State 8–8 " * 5)]
        source = {"publisher": "PHI", "source_kind": "pdf", "pages": pages}
        with patch.object(local_research, "with_team_notes", return_value={"sources": [source]}):
            with self.assertRaisesRegex(ValueError, "2/3 PDF pages"):
                local_research.packets_for({})


class BedrockTransportTests(unittest.TestCase):
    def setUp(self):
        self.row, _, self.gold = contract_fixture.fixture_case()
        self.spec = role("openai", "gpt-oss-120b", "openai.gpt-oss-120b-1:0")
        self.request = concepts.build_concept_request(self.gold["teacher_request"], TAXONOMY)
        self.registry = pilot.registry_for({self.row["game_id"]: self.row}, [self.request], "f" * 64)

    def test_cached_answer_cap_and_stop_reasons(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeBedrock()
            record = bedrock.submit(self.request, self.spec, self.registry, directory, cap_cents=100, client=client)
            self.assertEqual((record["status"], record["finish_reason"]), ("complete", "end_turn"))
            self.assertEqual(record["cost_cents"], 1)  # ceil(1000*0.15 + 200*0.6 per million -> 0.027 cents)
            self.assertEqual(bedrock.submit(self.request, self.spec, self.registry, directory, cap_cents=100, client=client), record)
            self.assertEqual(len(client.calls), 1)
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "Spend cap"):
            bedrock.submit(self.request, self.spec, self.registry, directory, cap_cents=0, client=FakeBedrock())
        self.assertEqual(bedrock.STOP_REASONS["max_tokens"], "length")

    def test_provider_errors_are_retried_then_recorded_without_cost(self):
        class Throttled(Exception):
            response = {"Error": {"Code": "ThrottlingException"}}
        class Failing:
            calls = 0
            def converse(self, **params):
                Failing.calls += 1
                raise Throttled("slow down")
        with tempfile.TemporaryDirectory() as directory:
            record = bedrock.submit(self.request, self.spec, self.registry, directory, cap_cents=100, client=Failing(),
                                    sleep=lambda seconds: None)
            self.assertEqual((record["status"], record["cost_cents"], Failing.calls), ("error", 0, 4))
            self.assertIn("ThrottlingException", record["error"])
            recovered = bedrock.submit(self.request, self.spec, self.registry, directory, cap_cents=100,
                                       client=FakeBedrock(), retry_throttled=True)
            self.assertEqual(recovered["status"], "complete")
            self.assertEqual(recovered["prior_errors"][0]["error"], record["error"])

    def test_unauthorized_requests_never_reach_bedrock(self):
        client = FakeBedrock()
        registry = dict(self.registry, authorized_training_requests={})
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            bedrock.submit(self.request, self.spec, registry, directory, cap_cents=100, client=client)
        self.assertEqual(client.calls, [])

    def test_converse_params_merge_user_turns(self):
        envelope = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "A"}, {"role": "user", "content": "B"}],
                    "max_output_tokens": 50}
        params = bedrock.converse_params(envelope, self.spec)
        self.assertEqual(params["messages"], [{"role": "user", "content": [{"text": "A"}, {"text": "B"}]}])
        self.assertEqual(params["inferenceConfig"], {"maxTokens": 50, "temperature": 0})


if __name__ == "__main__":
    unittest.main()
