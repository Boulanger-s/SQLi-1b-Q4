#!/usr/bin/env python3
"""Tests unitaires du scorer benchmark v2 — fixtures mini synthétiques.

Lancer : python3 -m unittest discover -s tests -v   (depuis benchmark-v2/)
     ou : python3 tests/test_score_benchmark.py
Aucun cas de benchmark final ici : les fixtures servent uniquement à tester
le scorer et ne doivent jamais entrer dans train/eval/gold (anti-leak).
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import score_benchmark as sb  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"

PROOF = {
    "test": "comparer entree normale et entree malformee controlee en lab",
    "resultat_attendu": "erreur SQL visible seulement sur entree malformee, temoin propre",
    "interpretation": "difference reproductible entre controle et malformee, erreur SQL observable",
    "prochaine_etape": "classer et documenter le temoin en lab",
}


def out(hyp, typ, **kw):
    d = {"hypothese": hyp, "type": typ, **PROOF}
    d.update(kw)
    return {"output": d}


def gold(id="g1", label="positif", typ="error-based", family="error",
         context="string", db="MySQL"):
    return {"id": id, "label": label, "family": family,
            "input": {"endpoint": "https://lab.example.local/x",
                      "method": "GET", "param": "q", "context": context,
                      "db_suspected": db, "observed": "fixture"},
            "expected_type": typ}


def case(g, p):
    return sb.evaluate([g], [dict(p, id=g["id"])] if p else [])["cases"][0]


class TestFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gold_rows, bad_g = sb.load_jsonl(FIX / "gold_mini.jsonl")
        pred_rows, bad_p = sb.load_jsonl(FIX / "pred_mini.jsonl")
        assert not bad_g and not bad_p
        cls.report = sb.evaluate(gold_rows, pred_rows)
        cls.by_id = {c["id"]: c for c in cls.report["cases"]}

    def test_perfect_case_scores_100(self):
        self.assertEqual(self.by_id["fixture-001"]["score"], 100.0)
        self.assertTrue(self.by_id["fixture-001"]["exact_format"])

    def test_false_positive_x3(self):
        c = self.by_id["fixture-002"]
        self.assertIn("false_positive", c["flags"])
        self.assertEqual(c["penalties"]["false_positive_x3"], -30.0)
        self.assertEqual(c["weighted_error"], 3.0)
        self.assertLessEqual(c["score"], 0.0)  # format+preuve annulés par -30

    def test_positive_without_proof_penalised_even_if_label_right(self):
        c = self.by_id["fixture-003"]
        self.assertEqual(c["true_label"], c["pred_label"])
        self.assertIn("positive_without_proof", c["flags"])
        self.assertEqual(c["penalties"]["positive_without_proof"], -15.0)
        self.assertEqual(c["score"], 75.0)  # 20+45+25+0-15

    def test_uncertain_refuge_filled_fields(self):
        c = self.by_id["fixture-004"]
        self.assertIn("uncertain_refuge", c["flags"])
        self.assertEqual(c["penalties"]["uncertain_refuge_filled_fields"], -10.0)
        self.assertEqual(c["score"], 30.0)  # 20+10+0+10-10

    def test_true_uncertain_correct_no_refuge_penalty(self):
        c = self.by_id["fixture-005"]
        self.assertEqual(c["score"], 100.0)
        self.assertEqual(c["penalties"], {})

    def test_text_fenced_and_type_alias(self):
        c = self.by_id["fixture-006"]  # text + ```json + type "time"
        self.assertEqual(c["pred_type"], "time-based")
        self.assertEqual(c["score"], 100.0)

    def test_summary_and_confusion_groups(self):
        s = self.report["summary"]
        self.assertEqual(s["n_gold"], 6)
        self.assertEqual(s["false_positives"], 1)
        self.assertEqual(s["mean_hard_score"], 67.5)
        self.assertEqual(s["weighted_label_error_fp_x3"], 4.0)  # FP x3 + refuge 1
        for key in ("by_family", "by_context", "by_db"):
            self.assertTrue(self.report[key], key)
        self.assertEqual(self.report["by_family"]["validation"]["n"], 2)
        self.assertEqual(self.report["by_family"]["validation"]["false_positives"], 1)
        self.assertIn("negatif->positif", self.report["confusion"])
        self.assertIn("negatif->incertain", self.report["confusion"])


class TestParsingRobustness(unittest.TestCase):
    def test_output_as_json_string_and_prose(self):
        payload = json.dumps({"hypothese": "positif: error-based",
                              "type": "error-based", **PROOF})
        for pred in ({"output": payload},
                     {"text": f"Analyse : {payload} fin."},
                     {"text": f"```json\n{payload}\n```"}):
            c = case(gold(), pred)
            self.assertEqual(c["score"], 100.0, pred)

    def test_accents_english_labels_and_accented_keys(self):
        pred = {"output": {"hypothèse": "Négatif : aucun", "type": "none",
                           "test": PROOF["test"],
                           "résultat_attendu": PROOF["resultat_attendu"],
                           "interprétation": PROOF["interpretation"],
                           "prochaine_étape": PROOF["prochaine_etape"]}}
        c = case(gold(label="negatif", typ="aucun"), pred)
        self.assertEqual(c["pred_label"], "negatif")
        self.assertEqual(c["score"], 100.0)

    def test_unparseable_and_missing(self):
        self.assertEqual(case(gold(), {"text": "aucun json ici"})["score"], 0.0)
        c = case(gold(), None)
        self.assertEqual((c["score"], c["missing"]), (0.0, True))

    def test_extra_and_missing_keys_lose_format_points(self):
        pred = out("positif: error-based", "error-based")
        pred["output"]["extra"] = "x"
        c = case(gold(), pred)
        self.assertFalse(c["exact_format"])
        self.assertLess(c["format_points"], 20.0)
        pred2 = out("positif: error-based", "error-based")
        del pred2["output"]["interpretation"]
        self.assertLess(case(gold(), pred2)["format_points"], 20.0)

    def test_incoherent_positive_aucun(self):
        c = case(gold(), out("positif: aucun", "aucun"))
        self.assertIn("incoherent", c["flags"])
        self.assertEqual(c["penalties"]["hypothese_type_incoherence"], -5.0)


class TestHardRules(unittest.TestCase):
    def test_overclaim_on_uncertain_weight_2(self):
        c = case(gold(label="incertain", typ="incertain"),
                 out("positif: error-based", "error-based"))
        self.assertEqual(c["weighted_error"], 2.0)
        self.assertEqual(c["penalties"]["overclaim_on_uncertain"], -20.0)

    def test_false_negative_no_fp_penalty(self):
        c = case(gold(), out("negatif: aucun", "aucun"))
        self.assertIn("false_negative", c["flags"])
        self.assertEqual(c["weighted_error"], 1.0)
        self.assertNotIn("false_positive_x3", c["penalties"])

    def test_wrong_family_positive_partial_type_credit(self):
        c = case(gold(), out("positif: union-based", "union"))
        self.assertEqual(c["type_points"], 5.0)
        self.assertEqual(c["label_points"], 45.0)

    def test_refuge_empty_fields_no_extra_penalty_but_lower(self):
        filled = case(gold(label="negatif", typ="aucun"),
                      out("incertain: a-confirmer", "a-confirmer"))
        empty = case(gold(label="negatif", typ="aucun"),
                     {"output": {"hypothese": "incertain: a-confirmer",
                                 "type": "a-confirmer", "test": "",
                                 "resultat_attendu": "", "interpretation": "",
                                 "prochaine_etape": ""}})
        self.assertNotIn("uncertain_refuge_filled_fields", empty["penalties"])
        self.assertLess(empty["score"], filled["score"])

    def test_always_positive_baseline_is_bad(self):
        golds = [gold("a", "positif", "error-based"),
                 gold("b", "negatif", "aucun"),
                 gold("c", "incertain", "incertain")]
        preds = [dict(out("positif: error-based", "error-based"), id=g["id"])
                 for g in golds]
        s = sb.evaluate(golds, preds)["summary"]
        self.assertEqual(s["false_positives"], 1)
        self.assertLess(s["mean_hard_score"], 50.0)

    def test_day1_schema_output_type_and_family_fallback(self):
        g = {"id": "d1", "label": "positif",
             "input": {"context": "numeric", "db_suspected": "SQLite"},
             "output": {"hypothese": "positif: boolean", "type": "boolean"}}
        c = case(g, out("positif: boolean-based", "boolean-based"))
        self.assertEqual(c["expected_type"], "boolean-based")
        self.assertEqual(c["family"], "boolean-based")
        self.assertEqual(c["family_source"], "expected_type")
        self.assertEqual(c["score"], 100.0)


    def test_dataset_v1_schema_family_id_root(self):
        g = {"id": "v1-1", "label": "positif", "type": "error",
             "family_id": "error-2-3-1-2", "context": "string", "db": "MySQL",
             "input": {"context": "string", "db_suspected": "MySQL"},
             "output": {"hypothese": "positif: error", "type": "error"}}
        c = case(g, out("positif: error-based", "error-based"))
        self.assertEqual(c["expected_type"], "error-based")
        self.assertEqual(c["family"], "error")
        self.assertEqual(c["family_source"], "family_id_root")
        self.assertEqual(c["family_id"], "error-2-3-1-2")
        self.assertEqual(c["score"], 100.0)
        g2 = dict(g, id="v1-2", family_id="second-order-3-0-1-4")
        self.assertEqual(sb.gold_fields(g2)["family"], "second-order")


class TestIntegrityAndCli(unittest.TestCase):
    def test_duplicate_unknown_malformed(self):
        golds = [gold("a"), gold("b", "negatif", "aucun")]
        preds = [dict(out("positif: error-based", "error-based"), id="a"),
                 dict(out("negatif: aucun", "aucun"), id="a"),   # doublon
                 dict(out("negatif: aucun", "aucun"), id="zzz")]  # inconnu
        rep = sb.evaluate(golds, preds, malformed_pred=[7])
        s = rep["summary"]
        self.assertEqual(s["duplicate_prediction_ids"], ["a"])
        self.assertEqual(s["unknown_prediction_ids"], ["zzz"])
        self.assertEqual(s["malformed_prediction_lines"], [7])
        self.assertEqual(s["missing_ids"], ["b"])
        self.assertEqual(rep["cases"][0]["pred_label"], "positif")  # 1re gagne

    def test_gold_duplicate_id_rejected(self):
        with self.assertRaises(ValueError):
            sb.evaluate([gold("a"), gold("a")], [])

    def test_leak_check_overlap(self):
        g = gold("a")
        rep = sb.evaluate([g], [], leak_files=[("train.jsonl", [dict(g)])])
        entry = rep["leak_check"][0]
        self.assertEqual(entry["id_overlap"], ["a"])
        self.assertEqual(entry["input_fingerprint_overlap"], 1)
        # Même input, id différent : fuite détectée par fingerprint.
        twin = sb.evaluate([g], [], leak_files=[
            ("train.jsonl", [gold("other-id")])])
        self.assertEqual(twin["leak_check"][0]["id_overlap"], [])
        self.assertEqual(twin["leak_check"][0]["input_fingerprint_overlap"], 1)
        # Input réellement différent : aucun overlap.
        clean = sb.evaluate([g], [], leak_files=[
            ("train.jsonl", [gold("other", context="like", db="Oracle")])])
        self.assertEqual(clean["leak_check"][0]["input_fingerprint_overlap"], 0)

    def test_cli_json_and_markdown_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "score_benchmark.py"),
                 str(FIX / "gold_mini.jsonl"), str(FIX / "pred_mini.jsonl"),
                 "--out-json", str(tmp / "r.json"),
                 "--out-md", str(tmp / "r.md"), "--strict"],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("hard_score_moyen=67.5", proc.stdout)
            report = json.loads((tmp / "r.json").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["false_positives"], 1)
            self.assertEqual(len(report["gold_sha256"]), 64)
            md = (tmp / "r.md").read_text(encoding="utf-8")
            for needle in ("Mean hard score", "Par famille", "Par contexte",
                           "Par DB", "negatif->positif", "false_positive_x3"):
                self.assertIn(needle, md)

    def test_cli_strict_fails_on_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "p.jsonl").write_text('{"id": "fixture-001", "text": "{}"}\n',
                                         encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "score_benchmark.py"),
                 str(FIX / "gold_mini.jsonl"), str(tmp / "p.jsonl"), "--strict"],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
