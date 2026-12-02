"""Three-writer scouting prompts shared by the local and AWS pilots, with a local MLX runner."""
import argparse
from os.path import commonprefix
from pathlib import Path
import re
from time import perf_counter

from bam_pilot import OPPONENT_NOTES, load_games, read_json, with_team_notes, write_json

MODEL = "mlx-community/Qwen2.5-14B-Instruct-4bit"
REVISION = "dad510143ae5cdb1466778bde3161460f9e9f604"
SYSTEM = ("You are a basketball scout writing before tipoff. Use only the supplied notes. "
          "Keep prior games, season statistics and current availability distinct. "
          "Only describe a player as out or available if the notes explicitly say so for today's game.")


REPORT_GUIDANCE = ("Treat the game notes as the source of relevant availability news. Carry forward explicit "
                   "game-day statuses for rotation players and keep the team's designation. Discuss an injury's "
                   "impact only when the evidence supports a specific basketball consequence. If the notes give "
                   "no relevant status, move on without speculating about injuries, declaring players healthy, "
                   "or commenting on missing information. Develop the most important basketball ideas in your own "
                   "voice. Finish when further detail would repeat a point or add little to the matchup.")


def chat_messages(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def unreadable_page(page):
    # Broken PDF font mappings can produce thousands of control characters on a full page.
    content = "".join(page.split())
    if len(content) < 40:
        return True
    corrupt = sum(not char.isprintable() or char == "\ufffd" for char in content)
    return corrupt * 10 >= len(content)


def packets_for(game, supplement=None):
    packets = {}
    for source in with_team_notes(game, supplement)["sources"]:
        pages = ["\n".join(line["text"].rstrip() for line in page["lines"]) for page in source["pages"]]
        unreadable = sum(unreadable_page(page) for page in pages)
        if source["source_kind"] == "pdf" and 2 * unreadable >= len(pages):
            raise ValueError(f"{source['publisher']}: {unreadable}/{len(pages)} PDF pages have sparse or garbled text. "
                             "Review the PDF extraction or supply verified OCR before inference.")
        packets.setdefault(source["publisher"], []).extend(pages)
    return packets


def packet_chunks(pages, encode):
    chunk, size, first = [], 0, 1
    for page in pages:
        length = len(encode(page)) + 4
        if chunk and size + length > 23000:
            yield first, chunk
            first += len(chunk)
            chunk, size = [], 0
        chunk.append(page)
        size += length
    if chunk:
        yield first, chunk


def reading_excerpt(publisher, first, pages, observation):
    """Select a source passage using a role's reading. Only source text goes to the writer."""
    terms = set(re.findall(r"[a-z]{4,}", observation.lower()))
    best_score = -1
    for number, page in enumerate(pages, start=first):
        words = page.split()
        for start in range(0, len(words), 40):
            passage = " ".join(words[start:start + 70])
            score = len(terms.intersection(re.findall(r"[a-z]{4,}", passage.lower())))
            if score > best_score:
                heading = " ".join(words[:12])
                best = f"[{publisher} packet p.{number}] Page opening: {heading}. Passage: {passage}"
                best_score = score
    return best if best_score >= 0 else f"[{publisher} packet p.{first}] No readable passage."


def team_excerpts(publisher, pages):
    """Give the writer direct context for checking identities and the date of a lineup."""
    normalized = [re.sub(r"\s+", " ", page).strip() for page in pages]
    excerpts = [f"[{publisher} packet p.1, opening] {normalized[0][:1000]}"]
    for pattern, length, search_pages in (
        (r"\b(?:numerical|alphabetical|20\d{2}[-–]\d{2,4}|current|team) roster\b", 1600, normalized),
        (r"\b(?:last game|projected|probable) starters\b", 650, normalized[:2]),
        (r"\binjury(?:/status)? report\b", 250, normalized[:2]),
    ):
        for page, text in enumerate(search_pages, start=1):
            marker = re.search(pattern, text, re.I)
            if marker:
                if "roster" in marker.group().lower() and re.search(
                        r"table of contents|how the .{1,30} were built", text, re.I):
                    continue
                excerpts.append(f"[{publisher} packet p.{page}] {text[marker.start():marker.end() + length]}")
                break
    return "\n".join(excerpts)


def research(game, packets, encode, answer):
    home, away = game["home_abbr"], game["away_abbr"]
    context = f"{away} at {home} on {game['game_date_et']}"
    focus = {"Home team": f"Analyze {home}'s personnel and tactics.",
             "Away team": f"Analyze {away}'s personnel and tactics.",
             "Matchup": f"Analyze how {home} and {away} interact on the court."}
    observations = {role: [] for role in focus}
    for publisher, team_role in ((home, "Home team"), (away, "Away team")):
        for number, (first, pages) in enumerate(packet_chunks(packets[publisher], encode), start=1):
            chunk = "\n\n".join(pages)
            prefix = f"Pregame: {context}. Source: {publisher}.\n\n{chunk}\n\nEnd of source.\n"
            requests = {role: prefix + focus[role] + " Record up to 140 words of useful observations from this section."
                        for role in (team_role, "Matchup")}
            for role, response in answer(requests, 350, publisher=publisher, chunk=number).items():
                observations[role].append(reading_excerpt(publisher, first, pages, response))

    prompts = {}
    evidence = {team: team_excerpts(team, packets[team]) for team in (home, away)}
    for role, instruction in focus.items():
        teams = [home] if role == "Home team" else [away] if role == "Away team" else [home, away]
        prompt = (f"Pregame: {context}. {instruction} {REPORT_GUIDANCE} "
                  "Use only the direct source passages below. Cite each factual claim with its publisher and packet "
                  "page in brackets, e.g. [TEAM p.1]. Use the roster to verify identities. Last-game starters, "
                  "old head-to-heads and season averages do not establish tonight's participants. An injury report "
                  "link supplies no player statuses. Omit historical "
                  "scores and precise statistics if column alignment is unclear. Ground tactical implications in "
                  "the cited passages.\n\n" + "\n".join(evidence[t] for t in teams)
                  + "\n\nPassages selected from the packet reads:\n" + "\n\n".join(observations[role]))
        prompt += (f"\n\nWrite the {role.lower()} section now. End each paragraph with specific bracketed page "
                   f"citations. Use evidence from {', '.join(teams)}. Name the date or opponent when citing a "
                   "prior game. If a passage omits the date and opponent, leave the event out. A roster entry "
                   "alone does not support a projected starting lineup or a player-specific game plan.")
        prompts[role] = prompt
    drafts = answer(prompts, 4096)
    return format_report(game, drafts)


def format_report(game, drafts):
    context = f"{game['away_abbr']} at {game['home_abbr']} on {game['game_date_et']}"
    sections = [f"## {role}\n\n{text}" for role, text in drafts.items()]
    return f"# {context}\n\n" + "\n\n".join(sections) + "\n"



def generate_roles(model, tokenizer, requests, limit, timings, *, publisher=None, chunk=None, attempt=1):
    from mlx_lm import stream_generate
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    cache = make_prompt_cache(model) if publisher and len(requests) > 1 else None
    previous_ids = []
    outputs = {}
    for role, prompt in requests.items():
        start = perf_counter()
        ids = tokenizer.apply_chat_template(chat_messages(prompt), tokenize=True, add_generation_prompt=True)
        ids = list(getattr(ids, "input_ids", ids))
        if len(ids) + limit > 32768:
            raise ValueError("Research context is too long")
        reused = 0
        if cache is not None and previous_ids:
            # Retain only identical input tokens. Discard the previous role's instructions and generated answer.
            reused = min(len(commonprefix([previous_ids, ids])), len(ids) - 1)
            discard = cache[0].offset - reused
            if discard < 0 or trim_prompt_cache(cache, discard) != discard:
                raise ValueError("Unable to restore the exact common prompt prefix")
        parts = []
        for response in stream_generate(model, tokenizer, prompt=ids[reused:], max_tokens=limit, prompt_cache=cache):
            parts.append(response.text)
        outputs[role] = "".join(parts)
        if not outputs[role].strip():
            raise ValueError(f"{role} produced an empty answer")
        record = {"role": role, "publisher": publisher, "chunk": chunk, "attempt": attempt, "prompt_tokens": len(ids),
                  "reused_tokens": reused, "generated_tokens": response.generation_tokens,
                  "prefill_seconds": response.prompt_tokens / response.prompt_tps,
                  "seconds": perf_counter() - start, "peak_memory_gb": response.peak_memory,
                  "finish_reason": response.finish_reason}
        timings.append(record)
        print(f"{role} / {publisher or 'report'} {chunk or ''}: {len(ids)} input, {reused} reused, "
              f"{response.generation_tokens} output, {record['seconds']:.1f}s ({response.finish_reason})", flush=True)
        previous_ids = ids
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--redraft", action="store_true", help="Reuse verified reading outputs and rerun only final writing")
    parser.add_argument("--supplement", type=Path, default=OPPONENT_NOTES / "approved.jsonl",
                        help="Approved opponent notes manifest for the selected games")
    args = parser.parse_args()
    start = perf_counter()
    games = load_games(args.run, supplement_path=args.supplement)
    input_seconds = perf_counter() - start
    model_start = perf_counter()
    from huggingface_hub import snapshot_download
    import mlx.core as mx
    from mlx_lm import load
    model, tokenizer = load(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    model_seconds = perf_counter() - model_start
    for gid, game in games.items():
        game_start = perf_counter()
        timings = []
        replay = []
        readings = {}
        packets = packets_for(game)
        directory = args.run if len(games) == 1 else args.run / gid.replace(":", "_")
        directory.mkdir(exist_ok=True)
        previous = {}
        cached = {}
        if args.redraft:
            previous = read_json(directory / "research-timing.json")
            saved = read_json(directory / "research-requests.json")
            if (previous["game_id"], previous["model"], previous["revision"]) != (gid, MODEL, REVISION):
                raise ValueError("Saved readings use a different game or checkpoint")
            cached = {req["request_id"]: (req, saved["readings"][req["request_id"]], metric)
                      for req, metric in zip(saved["requests"], previous["requests"], strict=True)
                      if metric["publisher"]}

        def answer(requests, limit, **kwargs):
            batch = {}
            for role, prompt in requests.items():
                key = f"{gid}/{kwargs.get('publisher', 'report')}/{kwargs.get('chunk', 0)}/{role}"
                batch[role] = {"request_id": key if "attempt" not in kwargs else f"{key}/{kwargs['attempt']}",
                               "messages": chat_messages(prompt), "max_tokens": limit}
            replay.extend(batch.values())
            if args.redraft and "publisher" in kwargs:
                outputs = {}
                for role, req in batch.items():
                    old, observation, metric = cached[req["request_id"]]
                    if old != req:
                        raise ValueError("Source or reading prompt changed. Run without --redraft.")
                    outputs[role] = observation
                    timings.append(metric)
            else:
                outputs = generate_roles(model, tokenizer, requests, limit, timings, **kwargs)
            if "publisher" in kwargs:
                readings.update({req["request_id"]: outputs[role] for role, req in batch.items()})
            return outputs

        report = research(game, packets, tokenizer.encode, answer)
        if args.redraft and cached.keys() != readings.keys():
            raise ValueError("Saved packet coverage differs from this run")
        (directory / "research-report.md").write_text(report, encoding="utf-8")
        write_json(directory / "research-requests.json", {"requests": replay, "readings": readings})
        history = {k: previous[k] for k in ("cache_comparison", "initial_game_seconds") if k in previous}
        if args.redraft:
            history.setdefault("initial_game_seconds", previous["game_seconds"])
        write_json(directory / "research-timing.json", {
            **history, "replayed_read_requests": len(cached),
            "game_id": gid, "model": MODEL, "revision": REVISION, "device": mx.device_info()["device_name"],
            "run_input_seconds": input_seconds, "run_model_load_seconds": model_seconds,
            "game_seconds": perf_counter() - game_start, "pages": {p: len(v) for p, v in packets.items()},
            "requests": timings,
        })


if __name__ == "__main__":
    main()
