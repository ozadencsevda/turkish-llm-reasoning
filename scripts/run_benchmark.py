"""Run the Turkish reasoning benchmark on a sample or the full datasets.

Adapted from ekilic's scripts/run_open_models.py (evaluation-judge-open-models
branch). Same prompt, same output layout, same record fields.

Conditions per model (in this order, when the model supports both modes):
    bf16_thinking_off, bf16_thinking_on, nf4_thinking_off, nf4_thinking_on

The model is loaded once per precision; both thinking modes run on the same
loaded weights.

Pilot outputs:  results/pilot/<model>/<condition>/<base|variants>/pilot__<model>__<condition>.json
                (one family per category by default: base question + its variants)
Full outputs:   results/raw/<base|variants>/full__<model>__<condition>__<run-label>.json
(the layout read by turkish_reasoning.evaluation.load_generation_results).

Usage:
    python scripts/run_benchmark.py --model qwen3-4b --revision <sha> --families-per-category 1
    python scripts/run_benchmark.py --model qwen3-4b --full --revision <sha> --run-label thinking_precision_v1
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------
# loader:          "causal" -> AutoTokenizer + AutoModelForCausalLM; if the
#                      checkpoint has no causal-LM class (e.g. Qwen3.5 based),
#                      AutoModelForImageTextToText (as in ekilic's script).
#                  "multimodal" -> AutoProcessor + AutoModelForMultimodalLM
# thinking_modes:  thinking settings the model supports on the same weights.
#                  (False,) for models whose thinking cannot be switched on/off.
MODELS = {
    # General models
    "qwen3-4b": {
        "model_id": "Qwen/Qwen3-4B",
        "loader": "causal",
        "thinking_modes": (False, True),
    },
    "gemma-4-e2b-it": {
        "model_id": "google/gemma-4-E2B-it",
        "loader": "multimodal",
        "thinking_modes": (False, True),
    },
    "smollm3-3b": {
        "model_id": "HuggingFaceTB/SmolLM3-3B",
        "loader": "causal",
        "thinking_modes": (False, True),
    },
    # Turkish-focused models
    "trendyol-llm-8b-t1": {
        # Qwen3-8B based; chat template supports enable_thinking.
        "model_id": "Trendyol/Trendyol-LLM-8B-T1",
        "loader": "causal",
        "thinking_modes": (False, True),
    },
    "turkish-gemma-9b-v0.1": {
        # Gemma 2 based, no thinking mode; the T1 version always thinks.
        "model_id": "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1",
        "loader": "causal",
        "thinking_modes": (False,),
    },
    "mergen-tr-qwen3.5-9b": {
        # Qwen3.5-9B based; chat template supports enable_thinking.
        "model_id": "dogukanvzr/Mergen-TR-Qwen3.5-9B",
        "loader": "causal",
        "thinking_modes": (False, True),
    },
}

PRECISIONS = ("bf16", "nf4")
DEFAULT_MAX_NEW_TOKENS = 2048
DEFAULT_MAX_NEW_TOKENS_THINKING = 8192
DEFAULT_BATCH_SIZE = 8
# transformers version used by ekilic's open2026_v1 runs; a different version
# is allowed but reported.
EXPECTED_TRANSFORMERS_VERSION = "5.21.1"

# Errors that describe the model's own output. They are final.
# Any other error (OOM, CUDA error, ...) is technical and retried on resume.
MODEL_OUTPUT_ERRORS = {"JSON_PARSE_ERROR", "INCOMPLETE_THINKING"}

# Metadata fields that describe the environment, not the experiment.
# A checkpoint may be resumed when only these differ; the change is logged.
ENVIRONMENT_FIELDS = {"gpu", "transformers_version", "torch_version"}

DATASETS = {
    "base": {
        "path": ROOT / "data" / "base" / "base_questions.csv",
        "id_column": "question_id",
        "required": ["question_id", "category", "difficulty", "context",
                     "question", "gold_evidence", "gold_answer"],
        "experiment_type": "open_models_base",
    },
    "variants": {
        "path": ROOT / "data" / "variants" / "variants.csv",
        "id_column": "variant_id",
        "required": ["variant_id", "base_question_id", "category",
                     "difficulty", "variant_type", "morphological_feature",
                     "context", "question", "gold_evidence", "gold_answer"],
        "experiment_type": "open_models_variants",
    },
}


# ---------------------------------------------------------------------
# Prompt (identical to notebook 04's open-model prompt)
# ---------------------------------------------------------------------

BASE_SYSTEM_PROMPT = """Sen bir problem çözme asistanısın. Sana verilen bağlam (context) ve soruyu (question) analiz edeceksin.

GÖREV:
1. Bağlamdaki bilgileri kullanarak adım adım düşün.
2. Her adımda hangi bilgiyi kullandığını açıkça belirt.
3. Sonuca ulaş ve cevabını ver.

ÇIKTI FORMATI (JSON):
{
    "reasoning": "Adım adım düşünce sürecin. Her adımda bağlamdan hangi bilgiyi kullandığını yaz.",
    "answer": "Nihai cevabın (kısa ve net)",
    "confidence": 0-100 arası bir sayı (cevabından ne kadar eminsin)
}

ÖNEMLİ:
- Sadece bağlamda verilen bilgileri kullan, dışarıdan bilgi ekleme.
- Cevabın SADECE geçerli bir JSON objesi olmalı, başka bir şey yazma.
- Türkçe yanıt ver."""

SYSTEM_PROMPT = BASE_SYSTEM_PROMPT + """

ÇOK ÖNEMLİ FORMAT KURALI:
- Cevabını YALNIZCA tek bir JSON nesnesi olarak ver.
- JSON'u markdown kod bloğu (```json) içinde verme.
- JSON'dan önce veya sonra HİÇBİR açıklama, selamlama, özet ekleme.
- 'reasoning' alanını TEK bir string olarak yaz, ayrı string listesi olarak değil.
- 'reasoning' içinde satır geçişi kullanmak istiyorsan \\n yaz, literal newline değil.
- Cevabını JSON'un kapanış süslü parantezi ile bitir.
"""


def build_user_prompt(context: str, question: str) -> str:
    return f"""BAĞLAM:
{context}

SORU:
{question}

Yukarıdaki kurallara uygun, SADECE geçerli JSON formatında ve markdown sarmadan cevap ver."""


PROMPT_SHA256 = hashlib.sha256(
    (SYSTEM_PROMPT + "\n---USER-PROMPT---\n"
     + build_user_prompt("{context}", "{question}")).encode("utf-8")
).hexdigest()


# ---------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------

_THINK_RE = re.compile(
    r"<think>.*?</think>|<\|channel\>thought.*?<channel\|>", re.DOTALL
)
_THINK_OPEN_MARKERS = ("<think>", "<|channel>thought")


def split_thinking(raw: str) -> tuple[str | None, str]:
    """Remove complete thinking blocks; return (thinking text, rest)."""
    blocks = _THINK_RE.findall(raw)
    inner = [
        re.sub(r"^(<think>|<\|channel\>thought)|(</think>|<channel\|>)$", "", b).strip()
        for b in blocks
    ]
    # Empty blocks are expected with thinking disabled; keep only content.
    thinking = "\n".join(t for t in inner if t) or None
    return thinking, _THINK_RE.sub("", raw).strip()


def _first_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth, in_string, escape = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if escape:
            escape = False
        elif char == "\\":
            escape = True
        elif char == '"':
            in_string = not in_string
        elif not in_string:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index + 1]
    return None


def _escape_controls_in_strings(text: str) -> str:
    out, in_string, escape = [], False, False
    for char in text:
        if escape:
            out.append(char)
            escape = False
        elif char == "\\":
            out.append(char)
            escape = True
        elif char == '"':
            out.append(char)
            in_string = not in_string
        elif in_string and char in "\n\r\t":
            out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[char])
        else:
            out.append(char)
    return "".join(out)


def _regex_fields(text: str) -> dict | None:
    fields = {}
    for name in ("reasoning", "answer"):
        match = re.search(rf'"{name}"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
        if match:
            fields[name] = match.group(1).replace('\\"', '"').replace("\\n", "\n")
    match = re.search(r'"confidence"\s*:\s*"?(\d+(?:\.\d+)?)', text)
    if match:
        fields["confidence"] = float(match.group(1))
    return fields if "answer" in fields else None


def parse_response(raw: str) -> tuple[dict | None, str | None]:
    """Return (parsed object, parse method). Never raises."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates = [("direct", text)]
    if fenced:
        candidates.append(("markdown", fenced.group(1).strip()))
    obj = _first_object(text)
    if obj:
        candidates.append(("first_object", obj))
        candidates.append(("escaped_controls", _escape_controls_in_strings(obj)))
    for method, candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, method
    fields = _regex_fields(text)
    if fields:
        return fields, "regex_fields"
    return None, None


def _as_text(value):
    if isinstance(value, list):
        return "\n".join(str(v) for v in value)
    return value


def postprocess(raw_response: str | None, thinking: bool) -> dict:
    """Turn one raw generation into record fields. Never raises.

    With thinking on, an output whose thinking block never closed is marked
    INCOMPLETE_THINKING and gets no answer: any JSON inside the unfinished
    thinking is a draft, not the model's final answer.
    """
    empty = {"model_reasoning": None, "model_answer": None,
             "model_confidence": None, "thinking_content": None,
             "parse_method": None, "error": None}
    if not raw_response:
        return empty

    thinking_text, body = split_thinking(raw_response)
    # Some templates open the thinking block in the prompt; the output then
    # contains only the closing tag.
    if thinking and "</think>" in body:
        prefix, body = body.split("</think>", 1)
        thinking_text = prefix.strip() or thinking_text
        body = body.strip()

    if thinking and any(marker in body for marker in _THINK_OPEN_MARKERS):
        return {**empty, "thinking_content": body, "error": "INCOMPLETE_THINKING"}

    parsed, method = parse_response(body)
    if parsed is None or parsed.get("answer") in (None, ""):
        return {**empty, "thinking_content": thinking_text,
                "parse_method": method, "error": "JSON_PARSE_ERROR"}
    return {
        "model_reasoning": _as_text(parsed.get("reasoning")),
        "model_answer": _as_text(parsed.get("answer")),
        "model_confidence": parsed.get("confidence"),
        "thinking_content": thinking_text,
        "parse_method": method,
        "error": None,
    }


# ---------------------------------------------------------------------
# Chat template
# ---------------------------------------------------------------------

def _messages(context: str, question: str, system_mode: str) -> list[dict]:
    user = build_user_prompt(context, question)
    if system_mode == "system_role":
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]
    # Templates without a system role (e.g. Gemma 2 based models): same text,
    # system prompt placed before the user prompt (as in ekilic's script).
    return [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user}]


def build_chat(formatter, context: str, question: str, thinking: bool,
               system_mode: str) -> str:
    return formatter.apply_chat_template(
        _messages(context, question, system_mode), tokenize=False,
        add_generation_prompt=True, enable_thinking=thinking,
    )


def detect_system_mode(formatter) -> str:
    """'system_role' if the template accepts a system message, else 'merged_into_user'."""
    try:
        build_chat(formatter, "c", "q", False, "system_role")
        return "system_role"
    except Exception:
        build_chat(formatter, "c", "q", False, "merged_into_user")
        return "merged_into_user"


def check_thinking_switch(formatter, model_label: str, system_mode: str) -> None:
    """Stop if the template ignores enable_thinking (on/off would be identical runs)."""
    if len(MODELS[model_label]["thinking_modes"]) < 2:
        return
    off = build_chat(formatter, "c", "q", False, system_mode)
    on = build_chat(formatter, "c", "q", True, system_mode)
    if off == on:
        raise RuntimeError(
            f"{model_label}: the chat template gives the same prompt with "
            "enable_thinking=True and False. Thinking cannot be switched on this "
            "model; set its thinking_modes to (False,) in MODELS."
        )


def template_sha256(formatter) -> str | None:
    template = getattr(formatter, "chat_template", None)
    if isinstance(template, dict):
        template = json.dumps(template, sort_keys=True)
    return hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

def load_formatter(model_label: str, revision: str):
    """Return (tokenizer, formatter). formatter renders the chat template."""
    from transformers import AutoProcessor, AutoTokenizer

    model_id = MODELS[model_label]["model_id"]
    if MODELS[model_label]["loader"] == "multimodal":
        formatter = AutoProcessor.from_pretrained(model_id, revision=revision)
        tokenizer = formatter.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        formatter = tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, formatter


def load_model(model_label: str, revision: str, precision: str):
    import torch
    import transformers

    kwargs = {"device_map": "cuda:0", "dtype": torch.bfloat16, "revision": revision}
    if precision == "nf4":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model_id = MODELS[model_label]["model_id"]
    if MODELS[model_label]["loader"] == "multimodal":
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs)
    else:
        from transformers import AutoModelForCausalLM
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except ValueError as exc:
            # Only for checkpoints without a causal-LM class; a GPU memory
            # error must not be hidden behind this fallback.
            if "Unrecognized configuration class" not in str(exc):
                raise
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    return model


def context_limit(model) -> int | None:
    """Maximum sequence length the model supports, if the config states it."""
    configs = [model.config, getattr(model.config, "text_config", None)]
    for config in configs:
        value = getattr(config, "max_position_embeddings", None) if config else None
        if value:
            return int(value)
    return None


def generate_batch(tokenizer, model, prompts: list[str],
                   max_new_tokens: int) -> list[tuple[str, int]]:
    """Generate; on CUDA OOM split the batch in halves and retry."""
    import torch

    try:
        return _generate(tokenizer, model, prompts, max_new_tokens)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise
        half = len(prompts) // 2
        return (generate_batch(tokenizer, model, prompts[:half], max_new_tokens)
                + generate_batch(tokenizer, model, prompts[half:], max_new_tokens))


def _generate(tokenizer, model, prompts: list[str],
              max_new_tokens: int) -> list[tuple[str, int]]:
    import torch

    batch = tokenizer(prompts, return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[:, batch["input_ids"].shape[1]:]
    results = []
    for row in new_tokens:
        # Count generated tokens up to the first pad/eos.
        length = int((row != tokenizer.pad_token_id).sum())
        text = tokenizer.decode(row, skip_special_tokens=False)
        for special in (tokenizer.pad_token, tokenizer.eos_token):
            if special:
                text = text.replace(special, "")
        results.append((text, length))
    return results


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json_atomic(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sample(families_per_category: int | None):
    """Full datasets (None) or a pilot sample.

    Pilot: in every category, the first `families_per_category` base questions
    (by question_id) that have variants, with all of their variants.
    """
    frames, provenance = {}, {}
    for name, dataset in DATASETS.items():
        path = dataset["path"]
        id_col = dataset["id_column"]
        # Same reading as evaluation.load_generation_results (blank cells -> NaN).
        df = pd.read_csv(path, dtype=str)
        missing = set(dataset["required"]) - set(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if df[id_col].fillna("").str.strip().eq("").any() or df[id_col].duplicated().any():
            raise ValueError(f"{path}: blank or duplicate {id_col}")
        provenance[name] = {"dataset_sha256": sha256_file(path), "raw_dataset_rows": len(df)}
        frames[name] = df

    # Same evaluable-row rule as evaluation.load_generation_results.
    content_columns = ["context", "question", "gold_evidence", "gold_answer"]
    frames = {name: frame.dropna(subset=content_columns) for name, frame in frames.items()}
    if families_per_category is None:
        return frames, provenance

    base, variants = frames["base"], frames["variants"]
    paired = base[base["question_id"].isin(variants["base_question_id"])]
    available = paired.groupby("category").size()
    short = available[available < families_per_category]
    if len(short):
        raise ValueError(f"Not enough families with variants: {short.to_dict()}")
    base_sample = (paired.sort_values("question_id")
                   .groupby("category", sort=True).head(families_per_category)
                   .sort_values("question_id"))
    variant_sample = variants[variants["base_question_id"].isin(base_sample["question_id"])]
    return {"base": base_sample, "variants": variant_sample}, provenance


# ---------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------

def resume_checkpoint(path: Path, metadata: dict, id_col: str):
    """Return (records, created_at, environments, retried_count).

    Experiment fields must match exactly. Environment fields may differ;
    every environment used is kept in the list. Records with a technical
    error are dropped so they are generated again.
    """
    environment = {field: metadata[field] for field in sorted(ENVIRONMENT_FIELDS)}
    if not path.exists():
        return [], utc_now(), [environment], 0

    saved = json.loads(path.read_text(encoding="utf-8"))
    saved_meta = saved["metadata"]
    for field, value in metadata.items():
        if field in ENVIRONMENT_FIELDS:
            continue
        if saved_meta.get(field) != value:
            raise ValueError(
                f"Checkpoint mismatch for {field}: saved {saved_meta.get(field)!r}, "
                f"now {value!r} ({path}). Use a new --run-label or output directory."
            )
    environments = saved_meta.get("environments") or [
        {field: saved_meta.get(field) for field in sorted(ENVIRONMENT_FIELDS)}
    ]
    if environment not in environments:
        print(f"WARNING: resuming with a different environment: {environment}", flush=True)
        environments.append(environment)

    kept = [r for r in saved["records"]
            if r.get("error") is None or r.get("error") in MODEL_OUTPUT_ERRORS]
    retried = len(saved["records"]) - len(kept)
    if retried:
        print(f"Retrying {retried} records with technical errors", flush=True)
    return kept, saved_meta.get("created_at", utc_now()), environments, retried


# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------

def run(config, set_name, tokenizer, formatter, model, df, provenance, out_dir, profile):
    import torch
    import transformers

    dataset = DATASETS[set_name]
    id_col = dataset["id_column"]
    thinking = config["thinking"]
    condition = config["condition"]
    max_new_tokens = config["max_new_tokens"]

    if profile == "full":
        model_label = f"{config['model_label']}__{condition}"
        run_label = config["run_label"]
        dataset_profile = "original"
        out_dir = out_dir / set_name
    else:
        model_label = config["model_label"]
        run_label = condition
        dataset_profile = "pilot"
        out_dir = out_dir / condition / set_name
    run_name = f"{profile}__{model_label}__{run_label}"
    paths = {
        "output": out_dir / f"{run_name}.json",
        "metadata": out_dir / f"{run_name}.metadata.json",
        "checkpoint": out_dir / "checkpoints" / f"{run_name}.json",
    }
    metadata = {
        "run_name": run_name,
        "run_label": run_label,
        "condition": condition,
        "experiment_type": dataset["experiment_type"],
        "dataset_profile": dataset_profile,
        "dataset_path": str(dataset["path"].relative_to(ROOT)),
        "input_datasets": provenance,
        "sample_ids": df[id_col].tolist(),
        "prompt_sha256": PROMPT_SHA256,
        "prompt_source": "notebooks/04_open_models_variants.ipynb (strict JSON prompt), used for both sets",
        "system_prompt_mode": config["system_mode"],
        "chat_template_sha256": config["template_sha256"],
        "model_label": model_label,
        "model_id": config["model_id"],
        "model_revision": config["revision"],
        "model_class": type(model).__name__,
        "historical_model": False,
        "precision": config["precision"],
        "quantization": "4bit_nf4" if config["precision"] == "nf4" else "none_bf16",
        "compute_dtype": "bfloat16",
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "thinking": thinking,
        "batch_size": config["batch_size"],
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    if profile == "full":
        metadata["dataset_sha256"] = provenance[set_name]["dataset_sha256"]

    records, created_at, environments, retried = resume_checkpoint(
        paths["checkpoint"], metadata, id_col)
    done = {str(r[id_col]) for r in records}
    todo = df[~df[id_col].astype(str).isin(done)].copy()
    print(f"[{model_label}/{set_name}] done {len(done)}, todo {len(todo)}", flush=True)

    prompts = {str(r[id_col]): build_chat(formatter, str(r["context"]), str(r["question"]),
                                          thinking, config["system_mode"])
               for _, r in todo.iterrows()}
    # Similar lengths together: less padding.
    order = sorted(prompts, key=lambda k: len(prompts[k]))
    rows = {str(r[id_col]): r for _, r in todo.iterrows()}

    limit = context_limit(model)
    if limit and order:
        longest = max(len(tokenizer(prompts[k], add_special_tokens=False)["input_ids"])
                      for k in order)
        if longest + max_new_tokens > limit:
            raise ValueError(
                f"{model_label}: longest prompt ({longest} tokens) + max_new_tokens "
                f"({max_new_tokens}) exceeds the model context ({limit} tokens). "
                "Lower the token limit for this model."
            )
    start = time.time()

    def checkpoint_metadata(**extra):
        return {**metadata, "created_at": created_at, "environments": environments, **extra}

    for i in range(0, len(order), config["batch_size"]):
        ids = order[i:i + config["batch_size"]]
        try:
            outputs = generate_batch(tokenizer, model, [prompts[k] for k in ids], max_new_tokens)
            generation_errors = [None] * len(ids)
        except Exception as exc:  # keep going; record the failure, retried on resume
            outputs = [(None, 0)] * len(ids)
            generation_errors = [f"{type(exc).__name__}: {exc}"] * len(ids)
            torch.cuda.empty_cache()

        for key, (raw_response, n_tokens), generation_error in zip(ids, outputs, generation_errors):
            row = rows[key]
            fields = postprocess(raw_response, thinking)
            record = {
                id_col: key,
                "category": row["category"],
                "difficulty": row["difficulty"],
                "model_label": model_label,
                "model_id": config["model_id"],
                "provider": "huggingface_local",
                "model_reasoning": fields["model_reasoning"],
                "model_answer": fields["model_answer"],
                "model_confidence": fields["model_confidence"],
                "raw_response": raw_response,
                "thinking_content": fields["thinking_content"],
                "parse_method": fields["parse_method"],
                "generated_tokens": n_tokens,
                "hit_max_new_tokens": n_tokens >= max_new_tokens,
                "error": generation_error or fields["error"],
            }
            if set_name == "variants":
                record["base_question_id"] = row["base_question_id"]
            records.append(record)

        save_json_atomic({"metadata": checkpoint_metadata(updated_at=utc_now(), status="in_progress"),
                          "records": records}, paths["checkpoint"])
        rate = (i + len(ids)) / (time.time() - start)
        print(f"[{model_label}/{set_name}] {len(records)}/{len(df)} "
              f"({rate:.2f} it/s)", flush=True)

    errors = [r["error"] for r in records]
    technical = sum(e is not None and e not in MODEL_OUTPUT_ERRORS for e in errors)
    final = checkpoint_metadata(
        completed_at=utc_now(),
        status="completed",
        record_count=len(records),
        successful_records=sum(e is None for e in errors),
        error_records=sum(e is not None for e in errors),
        json_parse_error_records=errors.count("JSON_PARSE_ERROR"),
        incomplete_thinking_records=errors.count("INCOMPLETE_THINKING"),
        technical_error_records=technical,
        truncated_records=sum(bool(r.get("hit_max_new_tokens")) for r in records),
        retried_records_last_resume=retried,
    )
    payload = {"metadata": final, "records": records}
    save_json_atomic(payload, paths["output"])
    save_json_atomic(final, paths["metadata"])
    save_json_atomic(payload, paths["checkpoint"])
    print(f"[{model_label}/{set_name}] completed: {final['successful_records']} ok, "
          f"{final['json_parse_error_records']} parse errors, "
          f"{final['incomplete_thinking_records']} incomplete thinking, "
          f"{technical} technical errors, {final['truncated_records']} truncated",
          flush=True)
    if technical:
        print(f"WARNING: {technical} technical errors. Run the same command again "
              "to retry them.", flush=True)


def condition_name(precision: str, thinking: bool) -> str:
    return f"{precision}_thinking_{'on' if thinking else 'off'}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Turkish reasoning benchmark.")
    parser.add_argument("--model", choices=MODELS, default="qwen3-4b",
                        help="Model to benchmark (default: qwen3-4b)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--families-per-category", type=int, default=1,
                       help="Pilot: base questions with variants taken from each "
                            "category (default: 1)")
    scope.add_argument("--full", action="store_true",
                       help="Run all evaluable base questions and variants")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--revision", help="Hugging Face model commit SHA")
    parser.add_argument("--run-label", default="thinking_precision_v1",
                        help="Shared evaluation label for all full conditions")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Prompts generated together (default: {DEFAULT_BATCH_SIZE}); "
                             "keep it the same for all conditions of a model")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help=f"Token limit with thinking off (default: {DEFAULT_MAX_NEW_TOKENS})")
    parser.add_argument("--max-new-tokens-thinking", type=int,
                        default=DEFAULT_MAX_NEW_TOKENS_THINKING,
                        help="Token limit with thinking on, thinking included "
                             f"(default: {DEFAULT_MAX_NEW_TOKENS_THINKING})")
    args = parser.parse_args()
    for name in ("families_per_category", "batch_size", "max_new_tokens", "max_new_tokens_thinking"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_label):
        parser.error("--run-label must contain only letters, numbers, underscores or hyphens")

    from huggingface_hub import model_info
    import torch
    import transformers

    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required to run the benchmark")
    if not torch.cuda.is_bf16_supported():
        parser.error(f"{torch.cuda.get_device_name(0)} does not support bfloat16 "
                     "(e.g. T4). Use an A100, L4 or newer GPU.")
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        print(f"WARNING: transformers {transformers.__version__}; "
              f"expected {EXPECTED_TRANSFORMERS_VERSION}", flush=True)

    profile = "full" if args.full else "pilot"
    default_dir = ROOT / "results" / ("raw" if args.full else f"pilot/{args.model}")
    out_dir = args.output_dir or default_dir
    frames, provenance = load_sample(None if args.full else args.families_per_category)
    for name, frame in frames.items():
        print(f"{profile}/{name}: {len(frame)} records", flush=True)

    model_id = MODELS[args.model]["model_id"]
    revision = model_info(model_id, revision=args.revision).sha
    if not revision:
        raise RuntimeError(f"Could not resolve a commit SHA for {model_id}")
    print(f"Model revision: {revision}", flush=True)

    tokenizer, formatter = load_formatter(args.model, revision)
    system_mode = detect_system_mode(formatter)
    check_thinking_switch(formatter, args.model, system_mode)
    print(f"System prompt mode: {system_mode}", flush=True)

    for precision in PRECISIONS:
        print(f"[{args.model}/{precision}] Loading model", flush=True)
        model = load_model(args.model, revision, precision)
        try:
            for thinking in MODELS[args.model]["thinking_modes"]:
                config = {
                    "model_label": args.model, "model_id": model_id,
                    "revision": revision, "precision": precision,
                    "thinking": thinking, "condition": condition_name(precision, thinking),
                    "max_new_tokens": (args.max_new_tokens_thinking if thinking
                                       else args.max_new_tokens),
                    "batch_size": args.batch_size, "run_label": args.run_label,
                    "system_mode": system_mode, "template_sha256": template_sha256(formatter),
                }
                for name, frame in frames.items():
                    run(config, name, tokenizer, formatter, model, frame, provenance,
                        out_dir, profile)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
