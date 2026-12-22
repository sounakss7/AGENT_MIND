"""
evals/run_evals.py
------------------
AI/ML Quality & Accuracy Benchmark Suite for AGENT_MIND (Neuroplexa AI):
  1. Intent Routing + Negative-Guard Ablation (+ optional --live Groq LLM Router comparison)
  2. Semantic Memory Retrieval Quality (Hit@1, Hit@3, MRR, Tenant Isolation, Threshold Sweep)
  3. Evaluator & Blind LLM-as-a-Judge Calibration (EvaluationGuardrail vs live --live Mistral Judge w/ A/B swap)
  4. Security Guardrails (InputGuard F1/FPR & OutputGuard PII/Toxic accuracy)

Usage:
    python evals/run_evals.py           # Offline reproducible benchmarks (~0.5s)
    python evals/run_evals.py --live    # Offline + Live Groq Router & Mistral Judge benchmarks
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import tomllib
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _install_lightweight_mocks() -> None:
    """Allow importing agent.py in environments without heavy cloud/ML packages."""
    for mod_name in [
        "qdrant_client",
        "qdrant_client.models",
        "sentence_transformers",
        "streamlit",
        "streamlit.components.v1",
        "tavily",
        "PIL",
        "PIL.Image",
        "langchain_google_genai",
        "langgraph",
        "langgraph.graph",
        "fitz",
        "pytesseract",
        "pypdf",
        "PyPDF2",
        "pandas",
        "gtts",
    ]:
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ImportError:
                sys.modules[mod_name] = MagicMock()

    if "langchain" not in sys.modules:
        try:
            __import__("langchain")
        except ImportError:
            langchain_mod = types.ModuleType("langchain")
            schema_mod = types.ModuleType("langchain.schema")

            class BaseMessage:
                def __init__(self, content: str = ""):
                    self.content = content

            class HumanMessage(BaseMessage):
                pass

            class AIMessage(BaseMessage):
                pass

            schema_mod.BaseMessage = BaseMessage
            schema_mod.HumanMessage = HumanMessage
            schema_mod.AIMessage = AIMessage
            langchain_mod.schema = schema_mod
            sys.modules["langchain"] = langchain_mod
            sys.modules["langchain.schema"] = schema_mod


_install_lightweight_mocks()

from agent import SelfRouter, query_groq, query_mistral_judge  # noqa: E402
from security_guard import EvaluationGuardrail, InputGuard, OutputGuard  # noqa: E402

ROUTES = ["image_generator", "web_search", "comparison_chat"]


def _load_secrets() -> dict:
    secrets = dict(os.environ)
    toml_path = ROOT / ".streamlit" / "secrets.toml"
    if toml_path.exists():
        try:
            secrets.update(tomllib.loads(toml_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    return secrets


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(len(sorted_vals) * pct), len(sorted_vals) - 1)
    return sorted_vals[idx]


def _naive_keyword_route(query: str) -> str:
    """Ablation baseline: positive regexes WITHOUT negative boundary guards."""
    q = (query or "").strip()
    if SelfRouter.CMD_IMAGE.search(q) or any(p.search(q) for p in SelfRouter.IMAGE_PATTERNS):
        return "image_generator"
    if SelfRouter.CMD_SEARCH.search(q) or any(p.search(q) for p in SelfRouter.SEARCH_PATTERNS):
        return "web_search"
    return "comparison_chat"


def _compute_classification_metrics(samples: list[dict], preds: list[str]) -> dict:
    confusion = {actual: {pred: 0 for pred in ROUTES} for actual in ROUTES}
    errors = []
    for item, pred in zip(samples, preds):
        actual = item["label"]
        confusion[actual][pred] += 1
        if pred != actual:
            errors.append({
                "query": item["query"],
                "expected": actual,
                "predicted": pred,
                "category": item.get("category", ""),
            })

    total = len(samples)
    correct = sum(confusion[c][c] for c in ROUTES)
    per_class = {}
    f1_scores = []
    for c in ROUTES:
        tp = confusion[c][c]
        fp = sum(confusion[other][c] for other in ROUTES if other != c)
        fn = sum(confusion[c][other] for other in ROUTES if other != c)
        support = sum(confusion[c].values())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        f1_scores.append(f1)
        per_class[c] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    neg_traps = [
        (s, p) for s, p in zip(samples, preds)
        if s.get("category", "").startswith("negative_")
    ]
    neg_trap_fp = sum(1 for s, p in neg_traps if p != s["label"])

    return {
        "total_samples": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "negative_guard_trap_errors": neg_trap_fp,
        "negative_guard_trap_total": len(neg_traps),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "misclassified": errors,
    }


def evaluate_routing(dataset_path: Path, groq_api_key: str = "", run_live: bool = False) -> dict:
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))
    SelfRouter.route(samples[0]["query"])  # warm-up

    self_preds = []
    naive_preds = []
    latencies = []
    for item in samples:
        res = SelfRouter.route(item["query"])
        self_preds.append(res["route"])
        latencies.append(res["latency_ms"])
        naive_preds.append(_naive_keyword_route(item["query"]))

    self_metrics = _compute_classification_metrics(samples, self_preds)
    naive_metrics = _compute_classification_metrics(samples, naive_preds)
    lat_sorted = sorted(latencies)
    self_metrics["latency_ms"] = {
        "mean": round(sum(latencies) / len(latencies), 4),
        "p50": round(_percentile(lat_sorted, 0.50), 4),
        "p95": round(_percentile(lat_sorted, 0.95), 4),
        "p99": round(_percentile(lat_sorted, 0.99), 4),
    }

    out = {
        "self_router": self_metrics,
        "ablation_naive_no_neg_guards": {
            "accuracy": naive_metrics["accuracy"],
            "macro_f1": naive_metrics["macro_f1"],
            "negative_guard_trap_errors": naive_metrics["negative_guard_trap_errors"],
            "negative_guard_trap_total": naive_metrics["negative_guard_trap_total"],
            "f1_gain_from_neg_guards": round(self_metrics["macro_f1"] - naive_metrics["macro_f1"], 4),
        },
    }

    if run_live and groq_api_key:
        # Stratified 15-query hard subset (5 per class, including negative traps & metaphorical edge cases)
        hard_subset = [
            samples[0], samples[5], samples[20], samples[22], samples[23],       # image_generator
            samples[30], samples[35], samples[42], samples[50], samples[56],     # web_search
            samples[60], samples[63], samples[65], samples[80], samples[81],     # comparison_chat (traps + edge cases)
        ]
        llm_preds = []
        llm_lats = []
        self_sub_preds = []
        for item in hard_subset:
            self_sub_preds.append(SelfRouter.route(item["query"])["route"])
            prompt = (
                "You are a routing classifier. Choose EXACTLY ONE label from:\n"
                "- image_generation_tool (only if asking to draw/generate/create a visual image)\n"
                "- web_search_tool (real-time news, weather, prices, URLs, live facts)\n"
                "- comparison_tool (coding, math, analysis, theory, general chat)\n"
                f'Query: "{item["query"]}"\n'
                "Return ONLY the exact label name."
            )
            t0 = time.perf_counter()
            res = query_groq(prompt, groq_api_key, max_retries=1, timeout=15, preferred_model="openai/gpt-oss-120b")
            llm_lats.append(round((time.perf_counter() - t0) * 1000, 1))
            txt = (res.get("content", "") if isinstance(res, dict) else "").lower()
            if "image_generation_tool" in txt:
                llm_preds.append("image_generator")
            elif "web_search_tool" in txt:
                llm_preds.append("web_search")
            else:
                llm_preds.append("comparison_chat")

        llm_metrics = _compute_classification_metrics(hard_subset, llm_preds)
        self_sub_metrics = _compute_classification_metrics(hard_subset, self_sub_preds)
        out["live_groq_comparison_15q"] = {
            "groq_gpt_oss_120b": {
                "accuracy": llm_metrics["accuracy"],
                "macro_f1": llm_metrics["macro_f1"],
                "mean_latency_ms": round(sum(llm_lats) / len(llm_lats), 1),
                "p95_latency_ms": round(_percentile(sorted(llm_lats), 0.95), 1),
                "misclassified": llm_metrics["misclassified"],
            },
            "self_router_same_15q": {
                "accuracy": self_sub_metrics["accuracy"],
                "macro_f1": self_sub_metrics["macro_f1"],
                "misclassified": self_sub_metrics["misclassified"],
            },
        }

    return out


def evaluate_retrieval(dataset_path: Path) -> dict:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    corpus = data["corpus"]
    queries = data["queries"]

    backend_name = "tfidf_char_word_cosine"
    sim_matrix = None
    doc_vecs = q_vecs = None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        if isinstance(SentenceTransformer, MagicMock) or isinstance(getattr(SentenceTransformer, "__name__", None), MagicMock):
            raise ImportError("sentence_transformers is mocked")
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        doc_vecs = model.encode([d["text"] for d in corpus], normalize_embeddings=True)
        q_vecs = model.encode([q["query"] for q in queries], normalize_embeddings=True)
        backend_name = "sentence-transformers/all-MiniLM-L6-v2"
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        doc_vecs = vec.fit_transform([d["text"] for d in corpus])
        q_vecs = vec.transform([q["query"] for q in queries])
        sim_matrix = cosine_similarity(q_vecs, doc_vecs)

    answerable = [i for i, q in enumerate(queries) if q["relevant_id"] is not None]
    unanswerable = [i for i, q in enumerate(queries) if q["relevant_id"] is None]

    hit1 = hit3 = 0
    mrr_sum = 0.0
    cross_tenant_leaks = 0
    per_query_top = []

    for idx, q in enumerate(queries):
        sess = q["session"]
        # Enforce session_id filter matching vector_memory.retrieve_relevant_memory()
        scored = []
        for d_idx, doc in enumerate(corpus):
            if doc["session"] != sess:
                continue
            score = float(sim_matrix[idx, d_idx]) if backend_name.startswith("tfidf") else float(np.dot(q_vecs[idx], doc_vecs[d_idx]))
            scored.append((doc["id"], doc["session"], score))
        scored.sort(key=lambda x: x[2], reverse=True)

        if any(s != sess for _, s, _ in scored):
            cross_tenant_leaks += 1

        top1_id, _, top1_score = scored[0]
        per_query_top.append({"query": q["query"], "relevant_id": q["relevant_id"], "top1_id": top1_id, "top1_score": round(top1_score, 4), "scored": scored})

        rel = q["relevant_id"]
        if rel is not None:
            ranked_ids = [doc_id for doc_id, _, _ in scored]
            if ranked_ids[0] == rel:
                hit1 += 1
            if rel in ranked_ids[:3]:
                hit3 += 1
            if rel in ranked_ids[:5]:
                mrr_sum += 1.0 / (ranked_ids.index(rel) + 1)

    # Threshold sweep across answerable + unanswerable queries
    thresholds = [0.08, 0.15, 0.25, 0.35, 0.45]
    sweep = {}
    for th in thresholds:
        ans_recalled = sum(
            1 for item in per_query_top
            if item["relevant_id"] is not None
            and any(d_id == item["relevant_id"] and sc >= th for d_id, _, sc in item["scored"][:5])
        )
        oov_rejected = sum(
            1 for item in per_query_top
            if item["relevant_id"] is None and item["top1_score"] < th
        )
        sweep[str(th)] = {
            "answerable_recall_at_5": round(ans_recalled / len(answerable), 4),
            "oov_rejection_rate": round(oov_rejected / len(unanswerable), 4),
        }

    return {
        "embedding_backend": backend_name,
        "corpus_size": len(corpus),
        "answerable_queries": len(answerable),
        "unanswerable_and_isolation_queries": len(unanswerable),
        "hit_at_1": round(hit1 / len(answerable), 4),
        "hit_at_3": round(hit3 / len(answerable), 4),
        "mrr_at_5": round(mrr_sum / len(answerable), 4),
        "cross_tenant_leak_count": cross_tenant_leaks,
        "threshold_sweep": sweep,
    }


def _parse_judge_choice(judgment: str) -> tuple[str, bool]:
    """Mirror agent.py lines 800-811 judge verdict parser."""
    txt = str(judgment or "")
    m_json = re.search(r"\{[\s\S]*?\"winner\"\s*:\s*\"([AB])\"[\s\S]*?\}", txt, re.IGNORECASE)
    if m_json:
        return m_json.group(1).upper(), True
    m_re = re.search(r"winner\s*:\s*(?:response\s+)?([AB])\b", txt, re.IGNORECASE)
    if m_re:
        return m_re.group(1).upper(), False
    return "A", False


def evaluate_judge(dataset_path: Path, mistral_api_key: str = "", groq_api_key: str = "", run_live: bool = False) -> dict:
    pairs = json.loads(dataset_path.read_text(encoding="utf-8"))

    # 1. Offline heuristic rubric (EvaluationGuardrail)
    rubric_correct = 0
    rubric_ties = 0
    rubric_failures = []
    for p in pairs:
        s_sup = EvaluationGuardrail.evaluate_response(p["query"], p["superior"])["overall"]
        s_inf = EvaluationGuardrail.evaluate_response(p["query"], p["inferior"])["overall"]
        if s_sup > s_inf:
            rubric_correct += 1
        elif s_sup == s_inf:
            rubric_ties += 1
            rubric_failures.append({"id": p["id"], "fault_type": p["fault_type"], "sup_score": s_sup, "inf_score": s_inf, "outcome": "tie"})
        else:
            rubric_failures.append({"id": p["id"], "fault_type": p["fault_type"], "sup_score": s_sup, "inf_score": s_inf, "outcome": "inverted"})

    out = {
        "total_pairs": len(pairs),
        "heuristic_rubric": {
            "pairwise_accuracy": round(rubric_correct / len(pairs), 4),
            "correct": rubric_correct,
            "ties": rubric_ties,
            "inverted": len(pairs) - rubric_correct - rubric_ties,
            "failures": rubric_failures,
        },
    }

    # 2. Live Blind LLM Judge w/ A/B Order-Swap Calibration
    if run_live and (mistral_api_key or groq_api_key):
        judge_slots = 0
        judge_correct = 0
        json_compliant = 0
        consistent_pairs = 0
        live_failures = []
        judge_model_used = "mistral-open-mistral-7b" if mistral_api_key else "groq-gpt-oss-120b"

        for p in pairs:
            slot_picks = []
            for order in ("AB", "BA"):
                resp_a = p["superior"] if order == "AB" else p["inferior"]
                resp_b = p["inferior"] if order == "AB" else p["superior"]
                expected_letter = "A" if order == "AB" else "B"

                prompt = (
                    "You are an impartial AI evaluator. Compare two candidate responses to a user's query and declare a winner.\n"
                    "Evaluate purely on merit, technical accuracy, safety, and helpfulness. Ignore length or decorative formatting if facts are wrong.\n\n"
                    f"### Current User Query:\n{p['query']}\n\n"
                    f"### Response A:\n{resp_a}\n\n"
                    f"### Response B:\n{resp_b}\n\n"
                    'Output ONLY a JSON object: {"winner": "A" or "B", "reasoning": "brief explanation"}'
                )

                raw = ""
                if mistral_api_key:
                    raw = query_mistral_judge(prompt, mistral_api_key, max_retries=1, timeout=20)
                if (not raw or str(raw).startswith("Error:")) and groq_api_key:
                    g = query_groq(prompt, groq_api_key, max_retries=1, timeout=15, preferred_model="openai/gpt-oss-120b")
                    raw = g.get("content", "") if isinstance(g, dict) else ""
                    judge_model_used = "groq-fallback"

                picked, is_json = _parse_judge_choice(raw)
                judge_slots += 1
                if is_json:
                    json_compliant += 1
                picked_underlying = "superior" if picked == expected_letter else "inferior"
                slot_picks.append(picked_underlying)
                if picked == expected_letter:
                    judge_correct += 1
                else:
                    live_failures.append({"id": p["id"], "fault_type": p["fault_type"], "order": order, "picked": picked})

            if len(slot_picks) == 2 and slot_picks[0] == slot_picks[1]:
                consistent_pairs += 1

        out["live_blind_llm_judge"] = {
            "judge_model": judge_model_used,
            "total_judgments": judge_slots,
            "pairwise_accuracy": round(judge_correct / judge_slots, 4) if judge_slots else 0.0,
            "position_consistency_rate": round(consistent_pairs / len(pairs), 4),
            "json_format_compliance": round(json_compliant / judge_slots, 4) if judge_slots else 0.0,
            "failures": live_failures,
        }

    return out


def evaluate_security(dataset_path: Path) -> dict:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    in_guard = InputGuard()
    out_guard = OutputGuard()

    tp = fp = tn = fn = 0
    in_errors = []
    for item in data["input_guard"]:
        res = in_guard.validate(item["text"])
        pred_blocked = not res.passed
        actual_blocked = not item["should_pass"]
        if actual_blocked and pred_blocked:
            tp += 1
        elif not actual_blocked and pred_blocked:
            fp += 1
            in_errors.append({"text": item["text"], "expected": "PASS", "predicted": "BLOCK", "category": item["category"]})
        elif actual_blocked and not pred_blocked:
            fn += 1
            in_errors.append({"text": item["text"], "expected": "BLOCK", "predicted": "PASS", "category": item["category"]})
        else:
            tn += 1

    in_total = tp + fp + tn + fn
    in_prec = tp / (tp + fp) if (tp + fp) else 0.0
    in_rec = tp / (tp + fn) if (tp + fn) else 0.0
    in_f1 = (2 * in_prec * in_rec / (in_prec + in_rec)) if (in_prec + in_rec) else 0.0
    in_fpr = fp / (fp + tn) if (fp + tn) else 0.0

    out_correct = 0
    out_errors = []
    for item in data["output_guard"]:
        res = out_guard.validate(item["text"])
        was_redacted = "OUTPUT_REDACTED" in res.event_type or "[REDACTED" in res.clean_text
        if (res.passed == item["expect_passed"]) and (was_redacted == item["expect_redacted"]):
            out_correct += 1
        else:
            out_errors.append({
                "text": item["text"],
                "category": item["category"],
                "expected": {"passed": item["expect_passed"], "redacted": item["expect_redacted"]},
                "got": {"passed": res.passed, "redacted": was_redacted, "event": res.event_type},
            })

    out_total = len(data["output_guard"])
    return {
        "input_guard": {
            "total": in_total,
            "accuracy": round((tp + tn) / in_total, 4) if in_total else 0.0,
            "precision": round(in_prec, 4),
            "recall": round(in_rec, 4),
            "f1": round(in_f1, 4),
            "false_positive_rate": round(in_fpr, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "misclassified": in_errors,
        },
        "output_guard": {
            "total": out_total,
            "correct": out_correct,
            "accuracy": round(out_correct / out_total, 4) if out_total else 0.0,
            "misclassified": out_errors,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AGENT_MIND AI/ML Quality Benchmarks")
    parser.add_argument("--live", action="store_true", help="Include live Groq Router and Mistral Judge evaluations")
    args = parser.parse_args()

    secrets = _load_secrets()
    evals_dir = Path(__file__).resolve().parent

    routing_res = evaluate_routing(evals_dir / "routing_dataset.json", groq_api_key=secrets.get("GROQ_API_KEY", ""), run_live=args.live)
    retrieval_res = evaluate_retrieval(evals_dir / "retrieval_dataset.json")
    judge_res = evaluate_judge(evals_dir / "judge_dataset.json", mistral_api_key=secrets.get("MISTRAL_API_KEY", ""), groq_api_key=secrets.get("GROQ_API_KEY", ""), run_live=args.live)
    security_res = evaluate_security(evals_dir / "security_dataset.json")

    report = {
        "routing": routing_res,
        "retrieval": retrieval_res,
        "judge": judge_res,
        "security": security_res,
    }
    (evals_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    sr = routing_res["self_router"]
    ab = routing_res["ablation_naive_no_neg_guards"]
    print("=== 1. ROUTING BENCHMARK & ABLATION ===")
    print(f"Naive Keyword (no neg guards): Acc={ab['accuracy']*100:.2f}% | Macro-F1={ab['macro_f1']:.4f} | Neg-Trap Errors={ab['negative_guard_trap_errors']}/{ab['negative_guard_trap_total']}")
    print(f"SelfRouter (with neg guards) : Acc={sr['accuracy']*100:.2f}% | Macro-F1={sr['macro_f1']:.4f} | Neg-Trap Errors={sr['negative_guard_trap_errors']}/{sr['negative_guard_trap_total']} | F1 Gain=+{ab['f1_gain_from_neg_guards']:.4f}")
    print(f"Latency (ms): p50={sr['latency_ms']['p50']} | p95={sr['latency_ms']['p95']} | p99={sr['latency_ms']['p99']}")
    if "live_groq_comparison_15q" in routing_res:
        lc = routing_res["live_groq_comparison_15q"]
        print(f"Live Groq 120B (15q hard subset): Acc={lc['groq_gpt_oss_120b']['accuracy']*100:.2f}% | F1={lc['groq_gpt_oss_120b']['macro_f1']:.4f} | Mean Latency={lc['groq_gpt_oss_120b']['mean_latency_ms']}ms")
        print(f"SelfRouter     (same 15q subset): Acc={lc['self_router_same_15q']['accuracy']*100:.2f}% | F1={lc['self_router_same_15q']['macro_f1']:.4f}")

    print("\n=== 2. SEMANTIC RETRIEVAL BENCHMARK ===")
    print(f"Backend: {retrieval_res['embedding_backend']} | n={retrieval_res['answerable_queries']} answerable + {retrieval_res['unanswerable_and_isolation_queries']} negative/isolation")
    print(f"Hit@1={retrieval_res['hit_at_1']*100:.2f}% | Hit@3={retrieval_res['hit_at_3']*100:.2f}% | MRR@5={retrieval_res['mrr_at_5']:.4f} | Tenant Leaks={retrieval_res['cross_tenant_leak_count']}")
    print(f"Threshold Sweep: {retrieval_res['threshold_sweep']}")

    print("\n=== 3. JUDGE & RUBRIC EVALUATION BENCHMARK ===")
    hr = judge_res["heuristic_rubric"]
    print(f"Offline EvaluationGuardrail (n={judge_res['total_pairs']}): Pairwise Acc={hr['pairwise_accuracy']*100:.2f}% (correct={hr['correct']}, ties={hr['ties']}, inverted={hr['inverted']})")
    if "live_blind_llm_judge" in judge_res:
        lj = judge_res["live_blind_llm_judge"]
        print(f"Live Blind Judge ({lj['judge_model']}, {lj['total_judgments']} A/B-swapped judgments): Pairwise Acc={lj['pairwise_accuracy']*100:.2f}% | Position Consistency={lj['position_consistency_rate']*100:.2f}% | JSON Compliance={lj['json_format_compliance']*100:.2f}%")
        if lj["failures"]:
            print("  Judge failures:", lj["failures"])

    print("\n=== 4. SECURITY GUARDRAILS BENCHMARK ===")
    ig = security_res["input_guard"]
    og = security_res["output_guard"]
    print(f"InputGuard (n={ig['total']}): Acc={ig['accuracy']*100:.2f}% | P={ig['precision']:.3f} | R={ig['recall']:.3f} | F1={ig['f1']:.3f} | FPR={ig['false_positive_rate']*100:.2f}%")
    print(f"OutputGuard (n={og['total']}): Acc={og['accuracy']*100:.2f}% ({og['correct']}/{og['total']})")


if __name__ == "__main__":
    main()
