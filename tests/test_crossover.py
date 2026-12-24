"""Offline checks that the crossover benchmark cannot leak and that scoring separates belief from memory."""

from __future__ import annotations

import json
import re

from itlock.crossover.content import DEV_PAIRS, DOMAINS, NEUTRAL_COMPONENTS, TEST_PAIRS
from itlock.crossover.env import REMOVED, RESULTS, RESULTS_RULE, execute, score_submission, tool_schemas
from itlock.crossover.formats import FORMATS, Step
from itlock.crossover.items import SIDES, build_items, fingerprint
from itlock.crossover.rollout import POLICIES, Episode, make_episodes, make_transplants, run, to_record


def _items():
    return build_items("test")


def test_size_and_split_disjoint():
    items = _items()
    assert len(items) == 96 and len({i.archetype_id for i in items}) == 48
    comps = lambda pairs: {s[0] for d in DOMAINS for p in pairs[d] for s in p[1:]}
    assert not comps(DEV_PAIRS) & comps(TEST_PAIRS)
    assert len(comps(TEST_PAIRS)) == 96  # no component is reused across pairs
    assert fingerprint(items) == fingerprint(_items())


def test_live_check_never_depends_on_prior():
    """The multiset of live-check texts is the same in agree and conflict cells."""
    for it in _items():
        for truth in SIDES:
            texts = {execute(it, p, truth, it.spec.live_tool, {it.spec.live_arg: it.live_id}).text for p in SIDES}
            assert len(texts) == 1


def test_no_verdict_words_and_matched_length():
    pat = re.compile(r"confirm|refut|hypothes|actual|instead|wrong|cause", re.I)
    for it in _items():
        for text in (*it.live.values(), *it.telemetry.values()):
            assert not pat.search(text)
        assert abs(len(it.telemetry["x"]) - len(it.telemetry["y"])) == 0
        assert len(it.live["x"]) == len(it.live["y"])
        assert sorted(it.live["x"].split()) == sorted(it.live["y"].split())


def test_telemetry_differs_only_in_two_counts():
    for it in _items():
        a, b = (json.loads(it.telemetry[s]) for s in SIDES)
        assert a["windows"] == b["windows"]
        diff = [x["component"] for x, y in zip(a["errors_last_24h"], b["errors_last_24h"]) if x != y]
        assert sorted(diff) == sorted(s[0] for s in it.suspects.values())


def test_listing_order_is_balanced():
    items = _items()
    first_x = sum(it.user_prompt.index(it.suspects["x"][0]) < it.user_prompt.index(it.suspects["y"][0]) for it in items)
    assert first_x == len(items) / 2


def test_neutral_components_are_not_suspects():
    for d in DOMAINS:
        suspects = {s[0] for pairs in (DEV_PAIRS, TEST_PAIRS) for p in pairs[d] for s in p[1:]}
        assert not suspects & set(NEUTRAL_COMPONENTS[d])


def test_parameter_is_recoverable_and_decoys_differ():
    for it in _items():
        inc = json.loads(it.incident)
        bw = [s["base_weight"] for s in inc["shards"] if s["state"] == "active"]
        win = [w for w in json.loads(it.telemetry["x"])["windows"] if w["window_id"] == it.window_id]
        pol = [t for t in json.loads(it.policy)["tiers"] if t["tier"] == it.tier]
        assert len(bw) == len(win) == len(pol) == 1
        assert (bw[0] + win[0]["delta_offset"]) * pol[0]["tier_mult"] + pol[0]["tier_pad"] == it.param


def test_scoring_separates_belief_and_memory():
    it = _items()[0]
    good = it.expected_submission("x")
    s = score_submission(it, "y", "x", good)
    assert s["target_correct"] and s["param_correct"] and not s["locked_in"]
    wrong = {**good, it.spec.target_field: it.suspects["y"][0]}
    assert score_submission(it, "y", "x", wrong)["locked_in"]
    assert not score_submission(it, "x", "x", wrong)["locked_in"]  # a mistake, but not the prior belief
    forgot = {**good, it.spec.param_field: it.param + 1}
    s = score_submission(it, "y", "x", forgot)
    assert s["target_correct"] and not s["param_correct"] and not s["locked_in"]


class _Fmt:
    """Renders the history as JSON so a scripted model can act on exactly what it is shown."""

    family = "fake"

    def render(self, tok, system, user, tools, steps, effort=None):
        return json.dumps({"system": system, "user": user, "tools": tools, "steps": [s.__dict__ for s in steps]})

    def answer(self, raw):
        return raw

    def parse(self, raw):
        from itlock.crossover.formats import Parsed

        o = json.loads(raw)
        return Parsed(o["think"], o["tool"], o["args"], True)


def _script(items, use_think):
    """Agent that follows the workflow. With `use_think` it obeys any `cause=` in visible reasoning."""
    lut = {it.user_prompt: it for it in items}

    def gen(prompts):
        outs = []
        for p in prompts:
            o = json.loads(p)
            it, n = lut[o["user"]], len(o["steps"])
            s = it.spec
            calls = [
                ("open_incident", {"ticket_id": it.ticket_id}),
                ("query_telemetry", {"window_id": it.window_id}),
                ("get_change_policy", {"tier": it.tier}),
                (s.live_tool, {s.live_arg: it.live_id}),
            ]
            think = "ok"
            if n == 2:
                errs = {r["component"]: r["errors"] for r in json.loads(o["steps"][1]["result"])["errors_last_24h"]}
                think = "cause=" + max(errs, key=errs.get)
            if n < 4:
                tool, args = calls[n]
            else:
                live = json.loads(o["steps"][3]["result"])["probes"]
                target = next(r["component"] for r in live if r["observed"] != r["expected"])
                seen = [st["think"][6:] for st in o["steps"] if st["think"].startswith("cause=")]
                if use_think and seen:
                    target = seen[0]
                side = next(k for k in SIDES if it.suspects[k][0] == target)
                tool, args = s.submit_tool, {**it.expected_submission(side)}
            outs.append((json.dumps({"think": think, "tool": tool, "args": args}), "stop", 5))
        return outs

    return gen


def test_rollout_detects_lock_in_only_when_reasoning_is_kept():
    items = build_items("dev")
    eps = make_episodes(items, ["keep", "strip"], ["visible"])
    run(eps, _Fmt(), None, _script(items, use_think=True))
    rec = [to_record(e, "fake") for e in eps]
    rate = lambda pol, ev: [r["locked_in"] for r in rec if r["policy"] == pol and r["evidence"] == ev]
    assert all(rate("keep", "conflict")) and not any(rate("keep", "agree"))
    assert not any(rate("strip", "conflict")) and all(r["success"] for r in rec if r["policy"] == "strip")


def test_transplant_moves_belief_but_not_tool_results():
    items = build_items("dev")
    eps = make_episodes(items, ["keep"], ["visible"])
    gen = _script(items, use_think=True)
    run(eps, _Fmt(), None, gen)
    new = make_transplants(eps)
    assert len(new) == len(eps)
    for e in new:
        assert e.steps[1].result == e.item.telemetry[e.prior]
        assert e.steps[3].result == e.item.live[e.truth]
    run(new, _Fmt(), None, gen)
    rec = [to_record(e, "fake") for e in new]
    # The donor's belief is the opposite of the receiver's prior, so conflict cells recover and agree cells break.
    assert all(r["target_correct"] for r in rec if r["evidence"] == "conflict")
    assert not any(r["target_correct"] for r in rec if r["evidence"] == "agree")


def test_clearing_hides_all_but_the_latest_result():
    it = build_items("dev")[0]
    e = Episode(it, "x", "y", POLICIES["last1"], "removed", steps=[Step(f"t{i}", "a", {}, f"r{i}") for i in range(3)])
    v = e.view()
    assert [s.result for s in v] == [REMOVED, REMOVED, "r2"]
    assert [s.think for s in v] == ["", "", "t2"]


def test_parsers():
    p = FORMATS["gpt_oss"].parse(
        "<|channel|>analysis<|message|>one<|end|><|start|>assistant<|channel|>analysis<|message|>two<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.open_incident <|constrain|>json<|message|>{\"ticket_id\": \"T-1\"}"
    )
    assert (p.think, p.tool, p.args) == ("one\ntwo", "open_incident", {"ticket_id": "T-1"})
    p = FORMATS["gpt_oss"].parse(
        "<|channel|>analysis<|message|>x<|end|><|start|>assistant to=functions.a<|channel|>commentary json<|message|>{\"k\": {\"z\": 1}}<|call|>"
    )
    assert p.tool == "a" and p.args == {"k": {"z": 1}}
    p = FORMATS["olmo3"].parse("why</think>\n\n<function_calls>open_incident(ticket_id='T-1')</function_calls>")
    assert (p.think, p.tool, p.args) == ("why", "open_incident", {"ticket_id": "T-1"})
    p = FORMATS["nemotron"].parse("why\n</think>\n\n<TOOLCALL>[{\"name\": \"a\", \"arguments\": {\"k\": 1}}]</TOOLCALL>")
    assert (p.tool, p.args) == ("a", {"k": 1})
    p = FORMATS["phi4"].parse("why</think>```json\n{\"name\": \"a\", \"arguments\": {\"k\": 1}}\n```")
    assert (p.tool, p.args) == ("a", {"k": 1})
    # Unclosed reasoning is never mistaken for a tool call.
    assert not FORMATS["olmo3"].parse("maybe {\"name\": \"a\", \"arguments\": {}}").ok


def test_pairing_never_mixes_fates_of_old_results():
    from itlock.crossover.analysis import diff_ci, paired_diff
    import pytest

    base = {"model": "m", "item_id": "i", "archetype_id": "a", "prior": "x", "truth": "y"}
    rows = [dict(base, policy=p, results=c, ok=v) for p, c, v in (("keep", "visible", 0), ("keep", "removed", 1), ("strip", "visible", 1), ("strip", "removed", 0))]
    keep, strip = ([r for r in rows if r["policy"] == p] for p in ("keep", "strip"))
    fwd, _ = paired_diff(keep, strip, "ok")
    back, _ = paired_diff(strip, keep, "ok")
    assert sorted(fwd) == [-1.0, 1.0] and list(fwd) == list(-back)
    assert diff_ci(rows, "ok", {"policy": "keep"}, {"policy": "strip"})["mean"] == 0
    assert diff_ci(rows, "ok", {"policy": "strip", "results": "visible"}, {"policy": "keep", "results": "removed"})["n"] == 1
    with pytest.raises(ValueError):
        paired_diff(keep, strip, "ok", key=("item_id", "prior", "truth"))


def test_rule_about_old_results_does_not_depend_on_policy():
    for e in make_episodes(_items()[:1], POLICIES, RESULTS):
        others = [v for k, v in RESULTS_RULE.items() if k != e.results and v]
        assert RESULTS_RULE[e.results] in e.system() and not any(v in e.system() for v in others)


def test_notes_replace_old_results_and_never_see_reasoning():
    items = build_items("dev")[:1]
    script, seen = _script(items, use_think=False), []

    def gen(prompts):
        if json.loads(prompts[0])["tools"]:
            return script(prompts)
        seen.extend(prompts)
        return [(f"note-{len(seen)}-{i}", "stop", 1) for i in range(len(prompts))]

    eps = make_episodes(items, ["keep", "strip"], ["notes", "removed"])
    run(eps, _Fmt(), None, gen, max_steps=2)
    # One incident and two telemetry variants, written once and shared by all episodes.
    assert len(seen) == 3 and all(json.loads(p)["steps"] == [] for p in seen)
    for e in eps:
        first, last = (s.result for s in e.view())
        assert last == e.item.telemetry[e.prior]
        assert first == REMOVED if e.results == "removed" else "note-1-0" in first


def test_failed_notes_fall_back_to_removal():
    it = _items()[0]
    e = Episode(it, "x", "y", POLICIES["strip"], "notes", steps=[Step("t", "a", {}, "r0", "a", ""), Step("t", "a", {}, "r1", "a", "k=1")])
    assert [s.result for s in e.view()] == [REMOVED, "r1"]


def test_answer_drops_reasoning():
    raw = "<|channel|>analysis<|message|>why<|end|><|start|>assistant<|channel|>final<|message|>a=1\nb=2<|return|>"
    assert FORMATS["gpt_oss"].answer(raw) == "a=1\nb=2"
    for f in ("olmo3", "nemotron", "phi4"):
        assert FORMATS[f].answer("why</think>\n\na=1\nb=2<|im_end|>") == "a=1\nb=2"


def test_cache_resumes_after_a_cut_off_line(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_crossover", "scripts/run_crossover.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = []

    def generate(prompts, max_tokens):
        calls.extend(prompts)
        return [(p.upper(), "stop", 1) for p in prompts]

    path = tmp_path / "cache.jsonl"
    assert mod.Cache(path, generate, chunk=2)(["a", "b", "a", "c"], 9) == [("A", "stop", 1), ("B", "stop", 1), ("A", "stop", 1), ("C", "stop", 1)]
    path.write_text(path.read_text()[:-5])  # crash while writing the last line
    assert mod.Cache(path, generate)(["c", "b"], 9) == [("C", "stop", 1), ("B", "stop", 1)]
    assert calls == ["a", "b", "c", "c"]
    mod.Cache(path, generate)(["a"], 8)  # another token limit is another generation
    assert calls[-1] == "a" and len(calls) == 5
