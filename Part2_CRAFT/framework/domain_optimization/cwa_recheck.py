#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "module3_topology_guided_synthesis"))
from synthesize_trace import generate_reasoning_trace  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as _cfg  # noqa: E402

LABEL_RE = re.compile(r"(__PROVED__|__DISPROVED__)", re.IGNORECASE)
CITE_RE = re.compile(
    r"\b(?:fact|rule|sent|premise|statement)\s*#?\d+"
    r"|\b[FR]#?\d+\b", re.IGNORECASE)
MIN_CITATIONS = 2


def last_label(text: str) -> Optional[str]:
    hits = LABEL_RE.findall(text or "")
    return f"__{hits[-1].upper().strip('_')}__" if hits else None


_BY_ABSENCE = re.compile(
    r"(cannot be derived|can not be derived|cannot be concluded"
    r"|no (?:premise|rule|mechanism|evidence|information|statement"
    r"|logical (?:rule|chain|derivation))"
    r"|do(?:es)? not (?:provide|contain)|not (?:provided|derivable|supported)"
    r"|is consistent with|remains consistent|cannot be contradicted)",
    re.IGNORECASE)

_REACHED_RE = re.compile(r"REACHED:\s*(HYPOTHESIS|NEGATION|NEITHER)", re.IGNORECASE)


def justified_by_absence(text: str) -> bool:
    lines = [l for l in (text or "").splitlines() if l.strip()]
    return bool(_BY_ABSENCE.search(" ".join(lines[-2:])))


def build_audit_prompt(problem: str, claimed: str) -> str:
    return (
        "Check one derivation, step by step. Do not write your own.\n\n"
        f"{problem}\n\n"
        "Claimed derivation:\n"
        f"{claimed}\n\n"
        "Go through it one step at a time. For each step, say which premises it "
        "uses and whether the step follows from exactly those premises. Watch for "
        "the three ways these derivations fail: a step that uses something never "
        "stated, a step that reverses a conditional (concluding A from B and "
        "'if A then B'), and a final step whose conclusion is not the hypothesis "
        "as written.\n\n"
        "Then finish in exactly one of these two ways:\n"
        "  - If every step holds and the chain reaches the hypothesis: __PROVED__\n"
        "  - If some step does not follow: name that step, say which premise it "
        "misuses, then __DISPROVED__\n\n"
        "Do not write __DISPROVED__ unless you can name the step that fails."
    )


def build_prompt(problem: str, depth: Optional[int]) -> str:
    budget = (f"The dataset's hypotheses are derivable in at most {depth} steps "
              f"when they are derivable at all, so a chain longer than that is a "
              f"sign of a wrong turn.\n" if depth else "")
    return (
        "You are checking one specific thing about a closed-world deduction problem.\n\n"
        f"{problem}\n\n"
        "An earlier attempt concluded that the hypothesis cannot be derived. That "
        "conclusion is only correct if the search was exhaustive, and a search that "
        "simply ran out of ideas looks the same from the outside. So search again, "
        "this time for one specific thing: a forward chain from the given facts, "
        "through the given rules, that ends at the hypothesis.\n"
        f"{budget}"
        "Work forward from the facts. At each step name the fact or rule you are "
        "using and what it lets you conclude.\n\n"
        "Then finish in exactly one of these two ways:\n"
        "  - If you reached the hypothesis: write the chain, then __PROVED__\n"
        "  - If every rule that could apply has been applied and the hypothesis is "
        "still not reachable: say which rules you tried, then __DISPROVED__\n\n"
        "Do not write __PROVED__ unless you can show the chain that reaches it."
    )


def build_resolve_prompt(problem: str, depth: Optional[int]) -> str:
    rounds = (f"The slice is generated at depth {depth}, so {depth} rounds "
              f"saturate it.\n" if depth else "")
    return (
        "You are resolving one hypothesis that an earlier attempt left open.\n\n"
        f"{problem}\n\n"
        "That attempt searched backward from the hypothesis and stopped at the "
        "first condition it could not immediately satisfy, then read its own "
        "failure as an answer. Neither move is sound here: a condition unproven "
        "in one round is often derived in the next, and the hypothesis is "
        "either derivable from the facts or its negation is, with exactly one "
        "of the two holding.\n\n"
        "So do not search backward, and do not stop at an unproven condition. "
        "Work forward in rounds instead:\n"
        "  Round 1 -- apply every rule whose conditions are met by the facts as "
        "given. Write each statement you derive and the rule that produced it.\n"
        "  Round 2 -- do it again, using the facts together with everything "
        "round 1 derived.\n"
        "  Keep going until a round derives nothing new.\n"
        f"{rounds}"
        "Then look through everything you derived for the hypothesis as written, "
        "and for its negation -- the same statement with its polarity reversed.\n\n"
        "Finish in exactly one of these three ways:\n"
        "  - the hypothesis is among them: name the rounds that produced it, "
        "then REACHED: HYPOTHESIS and __PROVED__\n"
        "  - its negation is among them: name the rounds that produced it, "
        "then REACHED: NEGATION and __DISPROVED__\n"
        "  - the rounds stopped deriving and neither appeared: REACHED: NEITHER\n\n"
        "Only something a round actually derived counts. Do not write a label "
        "for a statement you assumed, or for one you could not derive."
    )


def build_direct_prompt(problem: str) -> str:
    return (
        "You are checking one thing about a formal-logic problem.\n\n"
        f"{problem}\n\n"
        "An earlier attempt built a long derivation and may have wandered off. "
        "A hypothesis that follows here follows in a few steps, most often from "
        "a single fact read directly against it.\n\n"
        "So go fact by fact, and for each one ask only:\n"
        "  - does this fact on its own entail the hypothesis as written?\n"
        "  - does it entail the negation of the hypothesis?\n"
        "Then try the pairs of facts that share a term. Do not build a "
        "conditional proof, do not argue by cases, and do not assume anything "
        "the facts do not state.\n\n"
        "Watch the polarity. The hypothesis may itself be a negation, a "
        "conjunction or a conditional, and entailing \"not P\" is not the same "
        "as failing to entail \"P\". A conjunction needs every part; a "
        "conditional is about what follows from its antecedent, not about "
        "whether the antecedent holds.\n\n"
        "Finish in exactly one of these three ways:\n"
        "  - a fact or pair entails the hypothesis: name them, then "
        "REACHED: HYPOTHESIS and __PROVED__\n"
        "  - a fact or pair entails its negation: name them, then "
        "REACHED: NEGATION and __DISPROVED__\n"
        "  - neither does: write REACHED: NEITHER and nothing after it\n\n"
        "Name the facts you used. Do not write a label without them."
    )


async def recheck_one(session, sem, rec, problem, depth, model,
                      direction="prove") -> Dict[str, Any]:
    claimed = rec.get("synthesized_trace") or ""
    prompt = {"prove": lambda: build_prompt(problem, depth),
              "audit": lambda: build_audit_prompt(problem, claimed),
              "resolve": lambda: build_resolve_prompt(problem, depth),
              "direct": lambda: build_direct_prompt(problem)}[direction]()
    async with sem:
        try:
            reply = await generate_reasoning_trace(session, prompt, model)
        except Exception as exc:
            out = dict(rec)
            out["cwa_recheck"] = {"direction": direction, "error": str(exc)[:200],
                                  "flipped": False}
            return out
    label = last_label(reply or "")
    cites = len(CITE_RE.findall(reply or ""))
    note = {"label": label, "citations": cites, "direction": direction}

    if direction in ("resolve", "direct"):
        m = _REACHED_RE.search(reply or "")
        reached = m.group(1).upper() if m else None
        want = {"HYPOTHESIS": "__PROVED__", "NEGATION": "__DISPROVED__"}.get(reached)
        floor = 1 if direction == "direct" else MIN_CITATIONS
        accepted = (want is not None and label in (None, want) and cites >= floor)
        before = last_label(claimed)
        flipped = bool(accepted and want != before)
        note.update({"reached": reached, "accepted": accepted,
                     "before": before, "flipped": flipped})
        header = ("[Premise-by-premise check]" if direction == "direct"
                  else "[Two-sided proof search]")
    else:
        want = "__PROVED__" if direction == "prove" else "__DISPROVED__"
        flipped = label == want and cites >= MIN_CITATIONS
        note["flipped"] = flipped
        header = ("[Directed proof search]" if direction == "prove"
                  else "[Derivation audit]")

    out = dict(rec)
    out["cwa_recheck"] = note
    if flipped:
        body = (reply or "").strip()
        if label != want:
            body += f"\n\n{want}"
        out["synthesized_trace"] = claimed.rstrip() + f"\n\n{header}\n" + body
    return out


async def main_async(args) -> None:
    synth_path = Path(_cfg.resolve_input(args.synth))
    raw = json.loads(synth_path.read_text(encoding="utf-8"))
    rows = raw.get("results", raw) if isinstance(raw, dict) else raw

    kraw = json.loads(Path(_cfg.resolve_input(args.k_traces)).read_text(encoding="utf-8"))
    krows = kraw.get("results", kraw) if isinstance(kraw, dict) else kraw
    problems = {r["sample_id"]: r.get("problem_text") or "" for r in krows}

    if args.direction == "direct":
        targets = list(rows)
        side = "every sample"
    elif args.direction == "resolve":
        targets = [r for r in rows
                   if justified_by_absence(r.get("synthesized_trace") or "")]
        side = "by absence"
    else:
        side = "__DISPROVED__" if args.direction == "prove" else "__PROVED__"
        targets = [r for r in rows
                   if last_label(r.get("synthesized_trace") or "") == side]
    print(f"  {len(rows)} samples, {len(targets)} answered {side} — "
          f"rechecking those ({args.direction})")

    sem = asyncio.Semaphore(args.concurrency)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        done = await asyncio.gather(*[
            recheck_one(session, sem, r, problems.get(r["sample_id"], ""),
                        args.expected_depth, args.model, args.direction)
            for r in targets])

    by_id = {r["sample_id"]: r for r in done}
    merged = [by_id.get(r["sample_id"], r) for r in rows]
    n_flip = sum(1 for r in done if r["cwa_recheck"]["flipped"])
    if args.direction in ("resolve", "direct"):
        acc = sum(1 for r in done if r["cwa_recheck"].get("accepted"))
        nei = sum(1 for r in done if r["cwa_recheck"].get("reached") == "NEITHER")
        print(f"  closed a chain: {acc}   left open: {nei}   "
              f"answers changed: {n_flip}")
    else:
        want = "__PROVED__" if args.direction == "prove" else "__DISPROVED__"
        said = sum(1 for r in done if r["cwa_recheck"]["label"] == want)
        print(f"  said {want}: {said}   of those naming what they used: {n_flip}")

    out = Path(_cfg.resolve_output(args.output))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"  Saved: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth", required=True)
    ap.add_argument("--k_traces", required=True)
    ap.add_argument("--expected_depth", type=int, default=None)
    ap.add_argument("--direction", choices=["prove", "audit", "resolve", "direct"], default="prove",
                    help="Which side the errors sit on. 'prove' searches again "
                         "for a derivation on the samples answered __DISPROVED__; "
                         "'audit' checks the claimed derivation on the samples "
                         "answered __PROVED__; 'resolve' takes the samples whose "
                         "final step reasons from the absence of a derivation, "
                         "whichever label that produced, and searches both "
                         "directions. Chosen per configuration from where that "
                         "configuration's errors actually are")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api_key", default=None)
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--concurrency", type=int, default=50)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    import synthesize_trace as _st
    if args.api_key:
        _st.OPENAI_API_KEY = args.api_key
        _st.HEADERS = {**_st.HEADERS,
                       "Authorization": _st._build_auth_header(
                           args.api_key, args.base_url or _st.OPENAI_BASE_URL)}
    if args.base_url:
        _st.OPENAI_BASE_URL = args.base_url
        _st.CHAT_COMPLETIONS_URL = args.base_url.rstrip("/") + "/chat/completions"
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
