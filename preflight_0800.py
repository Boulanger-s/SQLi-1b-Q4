#!/usr/bin/env python3
"""Préflight 08:00 SQLi-1B — GO/NO-GO avant tout lancement GPU.

Ne lance rien, ne pousse rien, aucun réseau. Vérifie : manifests
sha256 dataset-v16 (celui que le pilote consomme réellement) +
dataset-v18 + benchmark-v18, effectifs exacts, compilation des
kernels v30/v28-opt2 + decision_pilote, diff pilote/full limité à
l'en-tête, corps généré pilote/full identique au kernel source
(sinon les deux peuvent être périmés ensemble), sémantique des
en-têtes (pilote PILOT=1/500, full sans PILOT), absence de
référence benchmark-v18 dans les kernels (anti-leak : benchmark
jamais pour entraîner/régler), base 1,5B.
Sortie : une ligne par check, verdict final, code retour 0 si GO.
"""
import hashlib
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
fails = []


def check(name, ok, detail=""):
    print(f"{'OK  ' if ok else 'FAIL'} {name} {detail}".rstrip())
    if not ok:
        fails.append(name)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(rel):
    d = ROOT / rel
    manifest = d / "MANIFEST.sha256"
    if not manifest.exists():
        check(f"manifest {rel}", False, "MANIFEST.sha256 absent")
        return
    lines = [l.split() for l in manifest.read_text().splitlines() if l.strip()]
    bad = [name for digest, name in lines if not (d / name).exists() or sha256(d / name) != digest]
    check(f"manifest {rel}", not bad, f"{len(lines) - len(bad)}/{len(lines)} fichiers" + (f" KO:{bad}" if bad else ""))


def count_lines(rel):
    path = ROOT / rel
    if not path.exists():
        return
    with path.open("rb") as f:
        return sum(1 for _ in f)


verify_manifest("dataset-v16")
verify_manifest("dataset-v18")
verify_manifest("benchmark-v18")
for rel, expected in [("dataset-v16/train_sft_frtext.jsonl", 48000),
                      ("dataset-v16/eval_sft_frtext.jsonl", 600),
                      ("dataset-v18/train.jsonl", 10200), ("dataset-v18/eval.jsonl", 600),
                      ("benchmark-v18/inputs_1800.jsonl", 1800), ("benchmark-v18/gold_1800.jsonl", 1800)]:
    n = count_lines(rel)
    check(f"effectif {rel}", expected is None or n == expected, f"{n} lignes")

for rel in ["kernel-v30/kernel_v30.py", "kernel-v30/kernel_v30_pilot.py", "kernel-v30/kernel_v30_full.py",
            "kernel-v28-opt2/kernel_v28_opt2.py", "kernel-v28-opt2/kernel_v28_opt2_pilot.py",
            "kernel-v28-opt2/kernel_v28_opt2_full.py", "decision_pilote.py"]:
    try:
        py_compile.compile(str(ROOT / rel), doraise=True)
        check(f"py_compile {rel}", True)
    except py_compile.PyCompileError as e:
        check(f"py_compile {rel}", False, str(e)[:120])

for pair in [("kernel-v30/kernel_v30_pilot.py", "kernel-v30/kernel_v30_full.py"),
             ("kernel-v28-opt2/kernel_v28_opt2_pilot.py", "kernel-v28-opt2/kernel_v28_opt2_full.py")]:
    a = (ROOT / pair[0]).read_text().splitlines()
    b = (ROOT / pair[1]).read_text().splitlines()
    diff = [i for i in range(max(len(a), len(b))) if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None)]
    check(f"diff pilote/full {pair[0].split('/')[0]}", len(a) == len(b) and all(i < 5 for i in diff),
          f"{len(diff)} lignes différentes, toutes en en-tête" if all(i < 5 for i in diff) else f"lignes {diff}")

# Corps généré == source : sinon pilote et full peuvent être tous deux
# périmés après une édition du kernel source, et le diff ci-dessus passe.
for src, gens in [("kernel-v30/kernel_v30.py",
                   ["kernel-v30/kernel_v30_pilot.py", "kernel-v30/kernel_v30_full.py"]),
                  ("kernel-v28-opt2/kernel_v28_opt2.py",
                   ["kernel-v28-opt2/kernel_v28_opt2_pilot.py",
                    "kernel-v28-opt2/kernel_v28_opt2_full.py"])]:
    body = (ROOT / src).read_text().splitlines()
    for gen in gens:
        lines = (ROOT / gen).read_text().splitlines()
        check(f"corps généré {gen}", lines[5:] == body,
              "identique au source" if lines[5:] == body else "PÉRIMÉ : régénérer via make_pilot_kernel.py")

# Sémantique d'en-tête : un pilote sans PILOT=1 = run complet accidentel.
for gen in ["kernel-v30/kernel_v30_pilot.py", "kernel-v28-opt2/kernel_v28_opt2_pilot.py"]:
    head = "\n".join((ROOT / gen).read_text().splitlines()[:5])
    ok = 'os.environ["PILOT"] = "1"' in head and '"MAX_STEPS", "500"' in head
    check(f"en-tête pilote {gen}", ok, "PILOT=1, MAX_STEPS=500" if ok else head.replace("\n", " | ")[:120])
for gen in ["kernel-v30/kernel_v30_full.py", "kernel-v28-opt2/kernel_v28_opt2_full.py"]:
    head = "\n".join((ROOT / gen).read_text().splitlines()[:5])
    ok = 'os.environ.pop("PILOT", None)' in head and 'os.environ["PILOT"]' not in head
    check(f"en-tête full {gen}", ok, "PILOT retiré" if ok else head.replace("\n", " | ")[:120])

for rel in ["kernel-v30/kernel_v30.py", "kernel-v28-opt2/kernel_v28_opt2.py", "decision_pilote.py"]:
    txt = (ROOT / rel).read_text()
    leak = [s for s in ("benchmark-v18", "inputs_1800", "gold_1800") if s in txt]
    check(f"anti-leak {rel}", not leak, f"références: {leak}" if leak else "aucune réf benchmark-v18")

for rel in ["kernel-v30/kernel_v30.py", "kernel-v28-opt2/kernel_v28_opt2.py"]:
    base_lines = [l for l in (ROOT / rel).read_text().splitlines() if 'environ.get("BASE"' in l]
    ok = len(base_lines) == 1 and "1.5B" in base_lines[0] and "3B" not in base_lines[0] and "7B" not in base_lines[0]
    check(f"base 1,5B {rel}", ok, base_lines[0].strip()[:90] if base_lines else "ligne BASE absente")

print("VERDICT:", "GO — prêt pour le pilote 08:00 (lancement manuel/autorisé uniquement)" if not fails
      else f"NO-GO — {len(fails)} check(s) en échec: {fails}")
sys.exit(1 if fails else 0)
