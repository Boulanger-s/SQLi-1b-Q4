#!/usr/bin/env python3
"""Tracking léger local SQLi-1B — remplace MLflow/DVC serveur (économe).

Un fichier append-only `runs.jsonl` (1 ligne JSON par run) + sha256 des
datasets/artefacts. Aucun serveur, aucun signup, aucune dépendance.
MLflow/DVC ne valent le coût que si plusieurs machines/personnes partagent
les runs ; ici Kaggle/Colab/local écrivent chacun leur runs.jsonl, qu'on
concatène (les run_id sont uniques) puis on résume avec `summary`.

Usage:
  python3 tracking.py log --tool train_unsloth --variant v07u \
      --base Qwen/Qwen2.5-1.5B-Instruct --dataset ../dataset-v2/train_sft.jsonl \
      --config '{"epochs":2,"lr":7e-5,"lora_r":16}' \
      --metrics '{"label_acc":0.91,"fp":3}' --artifact adapter/ --notes "..."
  python3 tracking.py list [--runs runs.jsonl]
  python3 tracking.py summary [--runs runs.jsonl] [--out summary.csv]

Importable: from tracking import log_run; log_run(tool=..., metrics=...)
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, uuid
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RUNS = os.environ.get("RUNS_JSONL", "runs.jsonl")


def sha256_file(path: str | Path, _cache={}) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    key = (str(p.resolve()), p.stat().st_size, int(p.stat().st_mtime))
    if key not in _cache:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _cache[key] = h.hexdigest()
    return _cache[key]


def describe(path: str | Path) -> dict:
    p = Path(path)
    d = {"path": str(p), "exists": p.exists()}
    if p.is_file():
        d.update(size=p.stat().st_size, sha256=sha256_file(p))
    elif p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file())
        d.update(n_files=len(files), size=sum(f.stat().st_size for f in files),
                 files=[{"path": str(f.relative_to(p)), "size": f.stat().st_size,
                         "sha256": sha256_file(f)} for f in files[:200]])
    return d


def log_run(tool: str, variant: str = "", base: str = "", config: dict | None = None,
            metrics: dict | None = None, datasets: list | None = None,
            artifacts: list | None = None, notes: str = "",
            runs_path: str | Path | None = None, status: str = "done") -> dict:
    """Append une ligne à runs.jsonl et la retourne. Ne lève jamais sur
    un dataset/artefact absent (exists=false) : le log ne doit pas tuer un run."""
    entry = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": tool, "variant": variant, "base": base, "status": status,
        "config": config or {}, "metrics": metrics or {},
        "datasets": [describe(d) for d in (datasets or [])],
        "artifacts": [describe(a) for a in (artifacts or [])],
        "notes": notes,
    }
    path = Path(runs_path or DEFAULT_RUNS)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:  # ex. dossier read-only sur Kaggle input
        print(f"[tracking] WARN runs.jsonl non écrit ({e}): {json.dumps(entry)[:200]}", file=sys.stderr)
    return entry


def load_runs(runs_path: str | Path) -> list[dict]:
    p = Path(runs_path)
    if not p.exists():
        return []
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[tracking] ligne {i} illisible ignorée", file=sys.stderr)
    return out


def _json_arg(s: str | None) -> dict:
    return json.loads(s) if s else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=DEFAULT_RUNS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("log"); lg.add_argument("--tool", required=True)
    lg.add_argument("--variant", default=""); lg.add_argument("--base", default="")
    lg.add_argument("--config"); lg.add_argument("--metrics"); lg.add_argument("--notes", default="")
    lg.add_argument("--status", default="done")
    lg.add_argument("--dataset", action="append", default=[])
    lg.add_argument("--artifact", action="append", default=[])
    sub.add_parser("list")
    sm = sub.add_parser("summary"); sm.add_argument("--out", help="CSV de sortie (sinon stdout)")
    a = ap.parse_args()

    if a.cmd == "log":
        e = log_run(a.tool, a.variant, a.base, _json_arg(a.config), _json_arg(a.metrics),
                    a.dataset, a.artifact, a.notes, a.runs, a.status)
        print(json.dumps({"run_id": e["run_id"], "runs": a.runs}, ensure_ascii=False))
        return 0
    runs = load_runs(a.runs)
    if a.cmd == "list":
        for r in runs:
            print(f"{r.get('ts_utc','?')} {r.get('run_id','?')} {r.get('tool','?')}"
                  f" {r.get('variant','')} {r.get('status','')} metrics={r.get('metrics',{})}")
        print(f"# {len(runs)} run(s) dans {a.runs}")
        return 0
    # summary: CSV plat, colonnes métriques = union des clés
    metric_keys = sorted({k for r in runs for k in r.get("metrics", {})})
    cols = ["run_id", "ts_utc", "tool", "variant", "base", "status"] + metric_keys + ["notes"]
    rows = [{**{c: r.get(c, "") for c in cols[:6]}, **r.get("metrics", {}),
             "notes": r.get("notes", "")} for r in runs]
    out = open(a.out, "w", newline="", encoding="utf-8") if a.out else sys.stdout
    w = csv.DictWriter(out, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    if a.out:
        out.close(); print(f"# {len(rows)} run(s) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
