"""grounding-proxy command line.

  grounding-proxy --upstream http://127.0.0.1:11434/v1                 # serve (log mode)
  grounding-proxy --upstream https://api.openai.com/v1 --mode enforce  # serve and fix replies
  grounding-proxy check conversation.json                              # check one saved conversation
"""
import argparse
import json
import sys

from . import __version__
from .checker import check
from .proxy import Settings, serve


def _load_cfg(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        if path.lower().endswith((".yaml", ".yml")):
            try:
                import yaml
            except ImportError:
                sys.exit("a YAML config needs PyYAML (pip install pyyaml), or write the same keys as JSON")
            cfg = yaml.safe_load(f) or {}
        else:
            cfg = json.load(f)
    bad = [k for k, v in (cfg.get("tools") or {}).items() if (v or {}).get("effect") not in (None, "read", "write", "destructive", "external", "time")]
    if bad:
        sys.exit(f"config tools: unknown effect for {', '.join(bad)} (read | write | destructive | external | time)")
    for k in ("read_tools", "write_tools", "time_tools"):
        if k in cfg:
            cfg[k] = {str(x).lower() for x in cfg[k]}
    return cfg


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "check":
        ap = argparse.ArgumentParser(prog="grounding-proxy check", description="Check a saved conversation: JSON with 'messages' and 'reply' (and optional 'tools').")
        ap.add_argument("file")
        ap.add_argument("--config")
        a = ap.parse_args(argv[1:])
        with open(a.file, encoding="utf-8") as f:
            d = json.load(f)
        rep = check(d.get("messages") or [], d.get("reply") or "", _load_cfg(a.config), d.get("tools"))
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        return 1 if rep.violations else 0

    if argv and argv[0] == "cases":
        ap = argparse.ArgumentParser(prog="grounding-proxy cases", description="Run a JSONL case file (see cases/minimal.jsonl) and compare each outcome with the expected one.")
        ap.add_argument("file")
        ap.add_argument("--config")
        a = ap.parse_args(argv[1:])
        from .cases import run
        res = run(a.file, _load_cfg(a.config))
        return 1 if res["fail"] else 0

    ap = argparse.ArgumentParser(prog="grounding-proxy", description="Quote or Quiet: an OpenAI-compatible proxy that checks the assistant's claims against tool receipts.")
    ap.add_argument("--upstream", required=True, help="upstream base URL, e.g. http://127.0.0.1:11434/v1 (Ollama), http://127.0.0.1:8080/v1 (llama.cpp)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--mode", choices=["log", "gate", "enforce"], default="log", help="log: never change anything (default); gate: add evidence notes and gate tool calls, stream text unchanged; enforce: also retry contradicted replies (text is held until checked)")
    ap.add_argument("--config", help="JSON file: read_tools / write_tools / time_tools lists, lang, strict_noted")
    ap.add_argument("--log", default="grounding-proxy.jsonl", help="JSONL log of findings ('' to disable)")
    ap.add_argument("--log-all", action="store_true", help="log mode: write a row for every checked reply, not only those with findings")
    ap.add_argument("--no-log-text", action="store_true", help="log rule names only, not reply text")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--envelope", choices=["auto", "on", "off"], default="auto", help="add the evidence notes to requests (auto: on in gate and enforce modes)")
    ap.add_argument("--envelope-at", choices=["user", "system"], default="user", help="where to add them (user keeps prompt caches warm)")
    ap.add_argument("--no-retry", action="store_true", help="enforce mode: never ask the model to retry")
    ap.add_argument("--declare", action="store_true", help="enforce mode: ask for a hidden [[did/checked]] line and check it (experimental)")
    ap.add_argument("--ledger-file", help="keep the receipt ledger in this SQLite file so it survives restarts (holds tool results: keep it private)")
    ap.add_argument("--ledger-ttl-days", type=float, default=30, help="with --ledger-file: delete entries older than this (default 30)")
    ap.add_argument("--version", action="version", version=f"grounding-proxy {__version__}")
    a = ap.parse_args(argv)
    env = None if a.envelope == "auto" else a.envelope == "on"
    st = Settings(a.upstream, a.mode, _load_cfg(a.config), a.log or None, not a.no_log_text, a.timeout, a.quiet,
                  envelope=env, envelope_at=a.envelope_at, retry=not a.no_retry, declare=a.declare,
                  ledger_file=a.ledger_file, ledger_ttl_days=a.ledger_ttl_days, log_all=a.log_all)
    serve(st, a.host, a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
