"""Score thinking_precision_v1 outputs with the answer rules and LLM judge of
ekilic/turkish-llm-reasoning (evaluation-judge-open-models branch).

Scoring follows scripts/evaluate_open2026_provisional.py:
    1. turkish_reasoning.evaluation.load_generation_results
    2. conservative deterministic answer rules (_deterministic_answer_check)
    3. Qwen3-32B judge for answered records the rules cannot decide
       (correct if judge_p_equivalent >= 0.5)
    4. unanswered records (JSON error, incomplete thinking) are incorrect

Usage:
    # Full run (all models and conditions with this run label)
    python scripts/evaluate_benchmark.py --run-label thinking_precision_v1

    # Pilot of one model (results/pilot/<model>/)
    python scripts/evaluate_benchmark.py --pilot qwen3-4b

    # Rules only, no GPU: writes the rule summary and the judge queue
    python scripts/evaluate_benchmark.py --pilot qwen3-4b --no-judge

Outputs (full: results/evaluated/<run-label>/, pilot: results/evaluated/pilot/<model>/):
    records_scored.csv       one row per record with rule/judge decision and correctness
    summary.csv              accuracy, answer rate, confidence, calibration per model x condition x set
    paired_thinking.csv      same question, thinking off vs on (McNemar)
    paired_precision.csv     same question, bf16 vs nf4 (McNemar)
    paired_robustness.csv    variant vs its base question (McNemar)
    by_category.csv, by_difficulty.csv, by_variant_type.csv
    judge_qwen3_32b.csv      judge decisions, reused on later runs
    evaluation_manifest.json versions, hashes and counts
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

JUDGE_KEY = "qwen3_32b"
JUDGE_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
JUDGE_THRESHOLD = 0.5
JUDGE_MIN_GPU_GB = 24
BOOTSTRAP_SAMPLES = 2000
DATASETS = {
    "base": ("data/base/base_questions.csv", "question_id"),
    "variants": ("data/variants/variants.csv", "variant_id"),
}


# ---------------------------------------------------------------------
# Evaluation package (ekilic fork)
# ---------------------------------------------------------------------

def import_evaluation(evaluation_src: Path):
    """Import turkish_reasoning from the given src folder and check its location."""
    evaluation_src = evaluation_src.resolve()
    if not (evaluation_src / "turkish_reasoning" / "evaluation.py").is_file():
        raise SystemExit(f"turkish_reasoning not found under {evaluation_src}")
    sys.path.insert(0, str(evaluation_src))
    from turkish_reasoning import evaluation

    if not Path(evaluation.__file__).resolve().is_relative_to(evaluation_src):
        raise SystemExit(f"Another turkish_reasoning package was imported: {evaluation.__file__}")
    return evaluation


def git_commit(folder: Path) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------

def stage_pilot(stage: Path, model: str, pilot_dir: Path, run_label: str) -> None:
    """Copy one model's pilot outputs and the matching CSV rows into the layout
    load_generation_results reads (results/raw/<split>/, data/...)."""
    from hashlib import sha256

    def file_hash(path: Path) -> str:
        return sha256(path.read_bytes()).hexdigest()

    for split, (relative_csv, id_column) in DATASETS.items():
        source_csv = ROOT / relative_csv
        source_hash = file_hash(source_csv)
        data = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
        staged_csv = stage / relative_csv
        staged_csv.parent.mkdir(parents=True, exist_ok=True)
        raw_dir = stage / "results" / "raw" / split
        raw_dir.mkdir(parents=True, exist_ok=True)

        sources = sorted(pilot_dir.glob(f"*/{split}/pilot__{model}__*.json"))
        sources = [p for p in sources if not p.name.endswith(".metadata.json")]
        if not sources:
            raise SystemExit(f"No pilot outputs for {model} under {pilot_dir}")

        expected_ids, staged_hash = None, None
        for source in sources:
            payload = json.loads(source.read_text(encoding="utf-8"))
            metadata, rows = payload["metadata"], payload["records"]
            condition = metadata["condition"]
            ids = {str(row[id_column]) for row in rows}
            if metadata.get("status") != "completed":
                raise SystemExit(f"Pilot run not completed: {source}")
            if metadata["input_datasets"][split]["dataset_sha256"] != source_hash:
                raise SystemExit(f"{relative_csv} changed after the pilot; run the pilot again.")
            if expected_ids is None:
                expected_ids = ids
                subset = data[data[id_column].isin(ids)]
                if len(subset) != len(ids):
                    raise SystemExit(f"Pilot IDs not found in {relative_csv}")
                subset.to_csv(staged_csv, index=False)
                staged_hash = file_hash(staged_csv)
            elif ids != expected_ids:
                raise SystemExit(f"Pilot sample differs between conditions: {source}")

            label = f"{model}__{condition}"
            run_name = f"{label}__{run_label}"
            metadata.update(model_label=label, run_name=run_name, run_label=run_label,
                            dataset_profile="original", dataset_sha256=staged_hash)
            for row in rows:
                row["model_label"] = label
            (raw_dir / f"{run_name}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def add_condition_columns(records: pd.DataFrame) -> pd.DataFrame:
    """model_label is '<model>__<precision>_thinking_<on|off>'."""
    parts = records["model_label"].str.split("__", n=1, expand=True)
    if parts.shape[1] != 2 or parts[1].isna().any():
        raise SystemExit("model_label must look like '<model>__<condition>'")
    records["model"] = parts[0]
    records["condition"] = parts[1]
    records["precision"] = records["condition"].str.extract(r"^(bf16|nf4)_")[0]
    records["thinking"] = records["condition"].str.extract(r"_thinking_(on|off)$")[0]
    if records[["precision", "thinking"]].isna().any().any():
        bad = sorted(records.loc[records["precision"].isna() | records["thinking"].isna(),
                                 "condition"].unique())
        raise SystemExit(f"Unknown condition names: {bad}")
    return records


# ---------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------

def apply_rules(records: pd.DataFrame, evaluation) -> pd.DataFrame:
    records["answered"] = ~records["model_answer"].apply(evaluation.is_blank)
    checks = [evaluation._deterministic_answer_check(answer, gold)
              for answer, gold in zip(records["model_answer"], records["gold_answer"])]
    records["rule_method"] = [c["rule_based_method"] for c in checks]
    records["rule_positive"] = [c["rule_based_positive"] for c in checks]
    records["needs_judge"] = records["answered"] & records["rule_method"].isna()
    return records


def check_judge_gpu() -> str:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("The judge needs a CUDA GPU. Use --no-judge for rules only.")
    name = torch.cuda.get_device_name(0)
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if memory_gb < JUDGE_MIN_GPU_GB:
        raise SystemExit(f"{name} has {memory_gb:.0f} GB; the Qwen3-32B judge (4 bit) "
                         f"needs at least {JUDGE_MIN_GPU_GB} GB (e.g. A100).")
    return name


def run_judge(records: pd.DataFrame, judge_file: Path, chunk_size: int,
              batch_size: int) -> pd.DataFrame:
    """Judge records with needs_judge; decisions are saved after every chunk and
    reused, so an interrupted run continues where it stopped."""
    from turkish_reasoning import llm_judge

    columns = ["record_uid", "judge_label", "judge_p_equivalent", "judge_p_unclear",
               "judge_verdict_mass", "judge_revision", "judge_prompt_version"]
    judged = (pd.read_csv(judge_file, dtype={"record_uid": str}) if judge_file.exists()
              else pd.DataFrame(columns=columns))
    if len(judged):
        stale = judged["judge_prompt_version"] != llm_judge.JUDGE_PROMPT_VERSION
        if stale.any():
            raise SystemExit(f"{judge_file} was made with another judge prompt version; "
                             "move it away to judge again.")

    pending = records[records["needs_judge"] & ~records["record_uid"].isin(judged["record_uid"])]
    print(f"Judge: {records['needs_judge'].sum()} records, "
          f"{len(judged)} already judged, {len(pending)} to judge", flush=True)
    if len(pending):
        gpu = check_judge_gpu()
        print(f"Judge GPU: {gpu}", flush=True)
    for start in range(0, len(pending), chunk_size):
        chunk = pending.iloc[start:start + chunk_size]
        scores, revision = llm_judge.judge_answers(
            JUDGE_KEY, chunk, revision=JUDGE_REVISION, batch_size=batch_size)
        new = chunk[["record_uid"]].join(scores)
        new["judge_revision"] = revision
        new["judge_prompt_version"] = llm_judge.JUDGE_PROMPT_VERSION
        judged = pd.concat([judged, new[columns]], ignore_index=True)
        tmp = judge_file.with_suffix(".csv.tmp")
        judged.to_csv(tmp, index=False)
        tmp.replace(judge_file)
        print(f"Judge: {min(start + chunk_size, len(pending))}/{len(pending)}", flush=True)

    judged = judged.drop_duplicates("record_uid", keep="last").set_index("record_uid")
    return judged


def decide(records: pd.DataFrame, judged: pd.DataFrame | None) -> pd.DataFrame:
    if judged is not None:
        for column in ("judge_label", "judge_p_equivalent", "judge_revision"):
            records[column] = records["record_uid"].map(judged[column])
        missing = records["needs_judge"] & records["judge_p_equivalent"].isna()
        if missing.any():
            raise SystemExit(f"{missing.sum()} records have no judge decision.")
        judge_correct = records["judge_p_equivalent"] >= JUDGE_THRESHOLD
    else:
        records["judge_label"] = None
        records["judge_p_equivalent"] = np.nan
        records["judge_revision"] = None
        judge_correct = pd.Series(False, index=records.index)

    records["decided_by"] = np.select(
        [~records["answered"], records["needs_judge"]], ["unanswered", "judge"], "rules")
    records["correct"] = np.where(records["needs_judge"], judge_correct,
                                  records["rule_positive"].fillna(False).astype(bool))
    records.loc[~records["answered"], "correct"] = False
    records["correct"] = records["correct"].astype(bool)

    # Same normalisation as evaluate_open2026_provisional.py: 0-100 scale,
    # values <= 1 read as fractions.
    confidence = pd.to_numeric(records["model_confidence"], errors="coerce")
    records["confidence"] = (confidence.where(confidence > 1, confidence * 100) / 100).clip(0, 1)
    return records


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def bootstrap_ci(values, rng) -> tuple[float, float]:
    values = np.asarray(values, float)
    if len(values) == 0:
        return (np.nan, np.nan)
    means = rng.choice(values, (BOOTSTRAP_SAMPLES, len(values))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def expected_calibration_error(confidence, correct, bins: int = 10) -> float:
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    if len(confidence) == 0:
        return np.nan
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(abs(confidence[index == b].mean() - correct[index == b].mean())
                     * (index == b).mean() for b in range(bins) if (index == b).any()))


def auroc(scores, labels) -> float:
    """Probability that a correct answer has higher confidence than a wrong one."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    positive, negative = scores[labels], scores[~labels]
    if len(positive) == 0 or len(negative) == 0 or np.std(scores) == 0:
        return np.nan
    ranks = pd.Series(scores).rank().to_numpy()
    return float((ranks[labels].sum() - len(positive) * (len(positive) + 1) / 2)
                 / (len(positive) * len(negative)))


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar test (binomial test on discordant pairs)."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm(p_values: pd.Series) -> pd.Series:
    order = p_values.sort_values().index
    m = len(order)
    adjusted, running = {}, 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return pd.Series(adjusted).reindex(p_values.index)


# ---------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------

GROUP = ["model", "condition", "precision", "thinking", "input_type"]


def summary_table(records: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for keys, group in records.groupby(GROUP, sort=True):
        with_confidence = group.dropna(subset=["confidence"])
        low, high = bootstrap_ci(group["correct"], rng)
        errors = group["error"].fillna("")
        rows.append({
            **dict(zip(GROUP, keys)),
            "records": len(group),
            "answer_rate": group["answered"].mean(),
            "accuracy": group["correct"].mean(),
            "accuracy_ci95_low": low,
            "accuracy_ci95_high": high,
            "decided_by_rules": (group["decided_by"] == "rules").mean(),
            "decided_by_judge": (group["decided_by"] == "judge").mean(),
            "json_parse_error": (errors == "JSON_PARSE_ERROR").mean(),
            "incomplete_thinking": (errors == "INCOMPLETE_THINKING").mean(),
            "confidence_mean": with_confidence["confidence"].mean(),
            "confidence_100_share": (with_confidence["confidence"] >= 0.995).mean(),
            "overconfidence_gap": with_confidence["confidence"].mean()
                                  - with_confidence["correct"].mean(),
            "ece": expected_calibration_error(with_confidence["confidence"],
                                              with_confidence["correct"]),
            "auroc_confidence": auroc(with_confidence["confidence"], with_confidence["correct"]),
        })
    return pd.DataFrame(rows)


def paired_table(records: pd.DataFrame, factor: str, first: str, second: str) -> pd.DataFrame:
    """Same model, same question, same other setting; factor changes first -> second."""
    keep = [c for c in GROUP if c not in ("condition", factor)]
    wide = records.pivot_table(index=keep + ["record_id"], columns=factor,
                               values="correct", aggfunc="first")
    if first not in wide.columns or second not in wide.columns:
        return pd.DataFrame()
    wide = wide.dropna(subset=[first, second]).astype(bool)
    rows = []
    for keys, group in wide.groupby(level=keep, sort=True):
        only_first = int((group[first] & ~group[second]).sum())
        only_second = int((~group[first] & group[second]).sum())
        rows.append({
            **dict(zip(keep, keys if isinstance(keys, tuple) else (keys,))),
            "pairs": len(group),
            f"accuracy_{first}": group[first].mean(),
            f"accuracy_{second}": group[second].mean(),
            "difference": group[second].mean() - group[first].mean(),
            f"correct_only_{first}": only_first,
            f"correct_only_{second}": only_second,
            "mcnemar_p": mcnemar_exact(only_first, only_second),
        })
    table = pd.DataFrame(rows)
    if len(table):
        table["mcnemar_p_holm"] = table.groupby("input_type")["mcnemar_p"].transform(holm)
    return table


def robustness_table(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each variant against its base question, same model and condition
    (as in evaluate_open2026_provisional.py)."""
    keys = ["model", "condition", "precision", "thinking"]
    base = records[records["input_type"] == "base"][keys + ["record_id", "correct"]].rename(
        columns={"record_id": "base_question_id", "correct": "base_correct"})
    variants = records[records["input_type"] == "variants"][
        keys + ["record_id", "base_question_id", "variant_type", "morphological_feature", "correct"]]
    pairs = variants.merge(base, on=keys + ["base_question_id"], how="inner")
    rows = []
    for group_keys, group in pairs.groupby(keys, sort=True):
        lost = int((group["base_correct"] & ~group["correct"]).sum())
        gained = int((~group["base_correct"] & group["correct"]).sum())
        rows.append({**dict(zip(keys, group_keys)), "pairs": len(group),
                     "accuracy_base": group["base_correct"].mean(),
                     "accuracy_variant": group["correct"].mean(),
                     "difference": group["correct"].mean() - group["base_correct"].mean(),
                     "correct_only_base": lost, "correct_only_variant": gained,
                     "mcnemar_p": mcnemar_exact(lost, gained)})
    table = pd.DataFrame(rows)
    if len(table):
        table["mcnemar_p_holm"] = holm(table["mcnemar_p"])
    by_type = (pairs.assign(change=pairs["correct"].astype(int) - pairs["base_correct"].astype(int))
               .groupby(keys + ["variant_type"], sort=True)
               .agg(pairs=("change", "size"), accuracy_base=("base_correct", "mean"),
                    accuracy_variant=("correct", "mean"), difference=("change", "mean"))
               .reset_index())
    return table, by_type


def breakdown(records: pd.DataFrame, column: str) -> pd.DataFrame:
    return (records.groupby(GROUP + [column], sort=True)
            .agg(records=("correct", "size"), accuracy=("correct", "mean"),
                 confidence_mean=("confidence", "mean"))
            .reset_index())


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Score thinking_precision_v1 outputs.")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--run-label", help="Full-run label, e.g. thinking_precision_v1")
    scope.add_argument("--pilot", metavar="MODEL", help="Score the pilot of one model")
    parser.add_argument("--evaluation-src", type=Path, default=ROOT / "src",
                        help="Folder containing turkish_reasoning (default: <repo>/src)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-judge", action="store_true",
                        help="Rules only: write the rule summary and the judge queue")
    parser.add_argument("--judge-batch-size", type=int, default=8)
    parser.add_argument("--judge-chunk-size", type=int, default=500,
                        help="Judge decisions are saved after every chunk (default: 500)")
    args = parser.parse_args()

    evaluation = import_evaluation(args.evaluation_src)
    evaluation_commit = git_commit(args.evaluation_src)

    if args.pilot:
        run_label = f"{args.pilot}_pilot_eval"
        out_dir = args.output_dir or ROOT / "results" / "evaluated" / "pilot" / args.pilot
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            stage_pilot(stage, args.pilot, ROOT / "results" / "pilot" / args.pilot, run_label)
            records, manifest = evaluation.load_generation_results(stage, run_label)
    else:
        run_label = args.run_label
        out_dir = args.output_dir or ROOT / "results" / "evaluated" / run_label
        records, manifest = evaluation.load_generation_results(ROOT, run_label)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = add_condition_columns(records.reset_index(drop=True))
    records = apply_rules(records, evaluation)
    print(f"Records {len(records)}, answered {records['answered'].sum()}, "
          f"decided by rules {(records['answered'] & ~records['needs_judge']).sum()}, "
          f"for the judge {records['needs_judge'].sum()}", flush=True)

    rule_summary = (records.assign(records=1, unanswered=~records["answered"],
                                   rules_correct=records["answered"] & records["rule_positive"].eq(True),
                                   rules_incorrect=records["answered"] & ~records["needs_judge"]
                                   & ~records["rule_positive"].eq(True),
                                   for_judge=records["needs_judge"])
                    .groupby(GROUP, sort=True)[["records", "unanswered", "rules_correct",
                                                "rules_incorrect", "for_judge"]].sum()
                    .reset_index())
    rule_summary.to_csv(out_dir / "rule_summary.csv", index=False)
    queue_columns = ["record_uid", "model_label", "input_type", "record_id",
                     "context", "question", "gold_answer", "model_answer"]
    records.loc[records["needs_judge"], queue_columns].to_csv(out_dir / "judge_queue.csv", index=False)

    manifest_info = {
        "run_label": run_label,
        "pilot_model": args.pilot,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_src": str(args.evaluation_src.resolve()),
        "evaluation_commit": evaluation_commit,
        "answer_rule_version": evaluation.ANSWER_RULE_VERSION,
        "judge": None if args.no_judge else {
            "key": JUDGE_KEY, "revision": JUDGE_REVISION, "threshold": JUDGE_THRESHOLD},
        "confidence_normalisation": "0-100 scale; values <= 1 read as fractions",
        "records": len(records),
        "source_files": manifest,
    }

    if args.no_judge:
        manifest_info["status"] = "rules_only"
        (out_dir / "evaluation_manifest.json").write_text(
            json.dumps(manifest_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(rule_summary.to_string(index=False))
        print(f"Rules only. Written to {out_dir}")
        return

    judged = run_judge(records, out_dir / "judge_qwen3_32b.csv",
                       args.judge_chunk_size, args.judge_batch_size)
    from turkish_reasoning import llm_judge
    manifest_info["judge"]["prompt_version"] = llm_judge.JUDGE_PROMPT_VERSION
    records = decide(records, judged)

    rng = np.random.default_rng(0)
    records.drop(columns=["raw_response"], errors="ignore").to_csv(
        out_dir / "records_scored.csv", index=False)
    summary = summary_table(records, rng)
    summary.to_csv(out_dir / "summary.csv", index=False)
    thinking = paired_table(records, "thinking", "off", "on")
    thinking.to_csv(out_dir / "paired_thinking.csv", index=False)
    precision = paired_table(records, "precision", "bf16", "nf4")
    precision.to_csv(out_dir / "paired_precision.csv", index=False)
    robustness, by_variant_type = robustness_table(records)
    robustness.to_csv(out_dir / "paired_robustness.csv", index=False)
    by_variant_type.to_csv(out_dir / "by_variant_type.csv", index=False)
    breakdown(records, "category").to_csv(out_dir / "by_category.csv", index=False)
    breakdown(records, "difficulty").to_csv(out_dir / "by_difficulty.csv", index=False)

    manifest_info["status"] = "completed"
    manifest_info["judged_records"] = int(records["needs_judge"].sum())
    (out_dir / "evaluation_manifest.json").write_text(
        json.dumps(manifest_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n== Summary ==\n" + summary[GROUP + ["records", "accuracy", "answer_rate",
                                                 "confidence_mean", "ece"]]
          .round(3).to_string(index=False))
    for name, table in (("Thinking off vs on", thinking), ("bf16 vs nf4", precision),
                        ("Base vs variant", robustness)):
        if len(table):
            print(f"\n== {name} ==\n" + table.round(3).to_string(index=False))
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
