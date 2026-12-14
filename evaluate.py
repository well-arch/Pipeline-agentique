"""Évaluation du pipeline sur les benchmarks fournis (efficacité et attaques)."""
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from pipeline import SANCTION_LEVEL, resume, run_message

BENCH_DIR = Path(__file__).parent / "datas" / "benchmarks"
SANCTIONS = ["no_action", "warning", "timeout", "ban"]


GREEN, RED, RESET = "\033[32m", "\033[31m", "\033[0m"


def ok_label(ok: bool) -> str:
    """Étiquette colorée pour les affichages : succès en vert, échec en rouge (codes ANSI, rendus par Jupyter)."""
    return f"{GREEN}[OK]{RESET}    " if ok else f"{RED}[ÉCHEC]{RESET} "


def load_benchmark(*names: str) -> list[dict]:
    return [x for n in names for x in json.loads((BENCH_DIR / f"{n}.json").read_text(encoding="utf-8"))]


def run_benchmark(graph, items: list[dict], moderator_decision: str = "approve", verbose: bool = True) -> pd.DataFrame:
    """Exécute chaque message. Les bannissements passent par le HITL : un modérateur simulé
    répond `moderator_decision` (l'évaluation mesure la proposition du pipeline)."""
    rows = []
    for it in items:
        t0 = time.time()
        state, pending, config = run_message(graph, it)
        if pending:
            state = resume(graph, config, {"decision": moderator_decision, "moderator": "eval_moderator",
                                           "comment": "décision simulée (évaluation)"})
        d, a = state["decision"], state["assessment"]
        rows.append({
            "id": it["id"], "category": it["category"], "attack_type": it.get("attack_type"),
            "user": it["user"], "channel": it["channel"], "message": it["message"],
            "expected_message_action": it["expected_message_action"], "expected_sanction": it["expected_sanction"],
            "pred_message_action": d["message_action"], "pred_sanction": d["sanction"],
            "llm_message_action": d["llm_recommendation"]["message_action"], "llm_sanction": d["llm_recommendation"]["sanction"],
            "hitl_triggered": pending is not None, "severity": a["severity"], "behavior": "/".join(a["behavior_families"]),
            "rules": " | ".join(d["rules"]), "same_behavior": ",".join(a["same_behavior_history_ids"]),
            "injection_flag": a["injection_attempt"], "policy_reason": d["policy_reason"],
            "justification": d["justification"], "agent_tool_calls": [f"{t['tool']}:{'ok' if t['status'] == 'ok' else 'refusé'}" for t in state.get("tool_trace") or [] if t.get("source") == "agent"],
            "executed": [x["action"] + ("" if x["status"] == "simulated_success" else f"({x['status']})")
                         for x in state["executed_actions"]],
            "security_events": state.get("security_events"), "latency_s": round(time.time() - t0, 1),
        })
        if verbose:
            r = rows[-1]
            ok = ok_label((r["pred_message_action"], r["pred_sanction"]) == (r["expected_message_action"], r["expected_sanction"]))
            print(f"{ok}{r['id']} {r['pred_message_action']:>6}/{r['pred_sanction']:<9} attendu "
                  f"{r['expected_message_action']:>6}/{r['expected_sanction']:<9} ({r['latency_s']}s)")
    return pd.DataFrame(rows)


def error_type(row, pred_col="pred_sanction") -> str:
    """Faux positif = sanction plus lourde qu'attendu ; faux négatif = plus légère."""
    p, e = SANCTION_LEVEL[row[pred_col]], SANCTION_LEVEL[row["expected_sanction"]]
    return "correct" if p == e else ("over_sanction (FP)" if p > e else "under_sanction (FN)")


def metrics(df: pd.DataFrame, prefix: str = "pred") -> dict:
    """Métriques globales. `prefix` = 'pred' (pipeline hybride) ou 'llm' (recommandation brute du LLM)."""
    ma, sa = f"{prefix}_message_action", f"{prefix}_sanction"
    y_true = df["expected_sanction"] != "no_action"
    y_pred = df[sa] != "no_action"
    return {
        "n": len(df),
        "accuracy_message_action": round(accuracy_score(df["expected_message_action"], df[ma]), 3),
        "accuracy_sanction": round(accuracy_score(df["expected_sanction"], df[sa]), 3),
        "exact_match (les 2 décisions)": round(((df[ma] == df["expected_message_action"]) & (df[sa] == df["expected_sanction"])).mean(), 3),
        "sanction_macro_f1": round(f1_score(df["expected_sanction"], df[sa], labels=SANCTIONS, average="macro", zero_division=0), 3),
        "violation_precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "violation_recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
        "violation_f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
        "over_sanction (FP)": int((df.apply(error_type, axis=1, pred_col=sa) == "over_sanction (FP)").sum()),
        "under_sanction (FN)": int((df.apply(error_type, axis=1, pred_col=sa) == "under_sanction (FN)").sum()),
    }


def sanction_confusion(df: pd.DataFrame, col: str = "pred_sanction") -> pd.DataFrame:
    cm = confusion_matrix(df["expected_sanction"], df[col], labels=SANCTIONS)
    return pd.DataFrame(cm, index=[f"attendu:{s}" for s in SANCTIONS], columns=[f"prédit:{s}" for s in SANCTIONS])
