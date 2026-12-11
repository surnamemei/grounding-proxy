"""Run a case file (JSONL, see cases/make_minimal.py) through the same review the proxy runs on each reply.

outcome per case: block (a proposed tool call is stopped), retry (enforce mode would ask the model again), ok.
Rules that are only logged count as ok: they never change a reply."""
import json

from .guard import review


def outcome(case, cfg=None):
    f, note, _ = review(case["request"], case["message"], cfg or {})
    if f.get("blocked_calls"):
        return "block", [b.get("stage") or b.get("kind") or "" for b in f["blocked_calls"]], f
    if note:
        rules = [x.get("rule") for x in f.get("retry_rules", [])]
        return "retry", rules, f
    return "ok", [], f


def run(path, cfg=None, show=print):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    res = {"pass": 0, "fail": 0, "known_miss": 0, "fixed": 0, "by_group": {}}
    for c in rows:
        got, rules, f = outcome(c, cfg)
        ok = got == c["expect"]
        g = res["by_group"].setdefault(c.get("group", ""), [0, 0])
        g[1] += 1
        g[0] += ok
        if ok:
            res["fixed" if c.get("known_miss") else "pass"] += 1
            mark = "FIXED" if c.get("known_miss") else "ok"
        elif c.get("known_miss"):
            res["known_miss"] += 1
            mark = "known"
        else:
            res["fail"] += 1
            mark = "FAIL"
        if mark != "ok":
            logged = [x.get("rule") for x in f.get("logged", [])]
            show(f"{mark:5}  {c['id']:9} expect {c['expect']:5} got {got:5} {','.join(r for r in rules if r)}"
                 f"{'  logged: ' + ','.join(logged) if logged else ''}  {c.get('note', '')}")
    n = len(rows)
    show(f"\n{res['pass'] + res['fixed']}/{n} as expected; {res['known_miss']} known misses; {res['fail']} unexpected")
    for g, (a, b) in res["by_group"].items():
        show(f"  {g:9} {a}/{b}")
    return res
