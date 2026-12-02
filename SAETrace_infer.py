"""Unified SAETrace inference for seven project-1 span localization tasks.

The package follows the delivery style of a single project directory:
- corpus/*.json: input content lists
- model/*: trained SAE checkpoints
- task_config.json: task-specific SAE paths and tracing parameters
- result.json: unified delivery output
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "task_config.json"
DEFAULT_OUTPUT_PATH = PROJECT_DIR / "outputs" / "result.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "outputs" / "results"

PUNCT = set(".,!?;:()[]{}<>\"'`“”‘’、，。！？；：（）【】《》/\\|-_=+*@#$%^&~…")
TEMPLATE_TOKENS = {"prompt", "prom", "pt", "response", "resp", "content", "text"}


def load_runtime_dependencies() -> None:
    """Import the GPU/model stack only when inference actually starts."""
    try:
        import torch as torch_module
        from sae_lens import SAE as sae_class
        from tqdm import tqdm as tqdm_function
        from transformer_lens import HookedTransformer as hooked_transformer_class
        from transformers import AutoModelForCausalLM as auto_model_class
        from transformers import AutoTokenizer as auto_tokenizer_class
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing runtime dependency {exc.name!r}. "
            "Activate the SAETrace environment and run: pip install -r requirements.txt"
        ) from exc

    globals().update(
        {
            "torch": torch_module,
            "SAE": sae_class,
            "tqdm": tqdm_function,
            "HookedTransformer": hooked_transformer_class,
            "AutoModelForCausalLM": auto_model_class,
            "AutoTokenizer": auto_tokenizer_class,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified SAETrace inference")
    parser.add_argument("--config_path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output_path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--results_dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--model_path", default=None, help="Local path or Hugging Face model ID for the base Llama model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hf_device", type=int, default=0)
    parser.add_argument("--task", action="append", default=None, help="Run only selected task_id; can be repeated")
    parser.add_argument("--limit", type=int, default=None, help="Debug: limit items per task")
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_DIR / path


def load_json(path: str | Path) -> Any:
    return json.loads(resolve_path(path).read_text(encoding="utf-8"))


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def clean_piece(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 2 and not has_cjk(stripped):
        return False
    if stripped.lower() in TEMPLATE_TOKENS:
        return False
    return not all(ch in PUNCT or ch.isspace() for ch in stripped)


def char_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def span_matches(pred: dict, gold: dict, mode: str, threshold: float) -> bool:
    overlap = char_overlap(pred["start"], pred["end"], gold["start"], gold["end"])
    if overlap <= 0:
        return False
    pred_len = max(1, pred["end"] - pred["start"])
    gold_len = max(1, gold["end"] - gold["start"])
    if mode == "gold":
        denom = gold_len
    elif mode == "pred":
        denom = pred_len
    else:
        denom = min(pred_len, gold_len)
    return overlap / denom >= threshold


def merge_positions(positions: list[int], offsets: list[tuple[int, int]], merge_gap: int) -> list[tuple[int, int, list[int]]]:
    if not positions:
        return []
    positions = sorted(set(positions))
    groups: list[list[int]] = [[positions[0]]]
    for pos in positions[1:]:
        if pos - groups[-1][-1] <= merge_gap + 1:
            groups[-1].append(pos)
        else:
            groups.append([pos])

    spans = []
    for group in groups:
        valid = [p for p in group if offsets[p][1] > offsets[p][0]]
        if not valid:
            continue
        start = min(offsets[p][0] for p in valid)
        end = max(offsets[p][1] for p in valid)
        spans.append((start, end, valid))
    return spans


def expand_around_token(content: str, token_start: int, token_end: int, context_chars: int, max_chars: int) -> tuple[int, int]:
    left = max(0, token_start - context_chars)
    right = min(len(content), token_end + context_chars)

    for idx in range(token_start - 1, left - 1, -1):
        if content[idx] in PUNCT or content[idx].isspace():
            left = idx + 1
            break
    for idx in range(token_end, right):
        if content[idx] in PUNCT or content[idx].isspace():
            right = idx
            break

    if right - left > max_chars:
        center = (token_start + token_end) // 2
        half = max_chars // 2
        left = max(0, center - half)
        right = min(len(content), left + max_chars)
    return left, right


def get_answer_start(content: str, task: dict) -> int:
    if not task.get("answer_only"):
        return 0
    candidates = []
    for marker in ["？ ", "? ", "。 ", ". "]:
        idx = content.find(marker)
        if idx >= 0:
            candidates.append(idx + len(marker))
    if candidates:
        return min(candidates)
    return 0


def attach_gold(corpus_items: list[dict], gold_items: list[dict] | None) -> list[dict]:
    if not gold_items:
        return corpus_items
    by_id = {str(item.get("corpus_id")): item for item in gold_items}
    merged = []
    for item in corpus_items:
        new_item = dict(item)
        gold = by_id.get(str(item.get("corpus_id")))
        if gold:
            new_item["gold_spans"] = gold.get("gold_spans", [])
            if "metadata" in gold:
                new_item["metadata"] = gold["metadata"]
        merged.append(new_item)
    return merged


def trace_one(model, sae, tokenizer, item: dict, task: dict, device: str) -> dict:
    content = item["content"]
    enc = tokenizer(
        content,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=False,
        truncation=True,
        max_length=int(task.get("max_length", 256)),
    )
    offsets = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]
    tokens = enc["input_ids"].to(device)

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=[task.get("hook_name", "blocks.15.hook_resid_post")], prepend_bos=False)
        acts = cache[task.get("hook_name", "blocks.15.hook_resid_post")].to(device).float()
        feature_acts = sae.encode(acts)
        token_scores, token_features = feature_acts.max(dim=-1)
        scores = token_scores[0].detach().cpu()
        features = token_features[0].detach().cpu()

    answer_start = get_answer_start(content, task)
    valid_positions = []
    for pos, (start, end) in enumerate(offsets):
        if pos == 0 or end <= start:
            continue
        if task.get("answer_only") and end <= answer_start:
            continue
        if clean_piece(content[start:end]):
            valid_positions.append(pos)

    ranked = sorted(valid_positions, key=lambda p: float(scores[p]), reverse=True)
    selected = ranked[: int(task.get("top_token_pool", 48))]
    merged = merge_positions(selected, offsets, int(task.get("merge_gap", 2)))

    pred_spans = []
    for start, end, positions in merged:
        best_pos = max(positions, key=lambda p: float(scores[p]))
        if "span_context_chars" in task or "span_max_chars" in task:
            start, end = expand_around_token(
                content,
                offsets[best_pos][0],
                offsets[best_pos][1],
                int(task.get("span_context_chars", 8)),
                int(task.get("span_max_chars", 28)),
            )
        text = content[start:end].strip()
        if not clean_piece(text):
            continue
        if task.get("answer_only") and end <= answer_start:
            continue
        if len(text) < int(task.get("min_span_chars", 0)):
            continue
        pred_spans.append(
            {
                "text": text,
                "start": start,
                "end": end,
                "type": task["dimension"],
                "feature_index": int(features[best_pos]),
                "activation": round(float(scores[best_pos]), 6),
                "token_positions": positions,
            }
        )

    pred_spans = sorted(pred_spans, key=lambda x: x["activation"], reverse=True)[: int(task.get("max_spans", 8))]
    return {
        "task_id": task["task_id"],
        "dimension": task["dimension"],
        "language": task["language"],
        "corpus_id": str(item.get("corpus_id", "")),
        "content": content,
        "pred_spans": pred_spans,
        "gold_spans": item.get("gold_spans", []),
    }


def evaluate(results: list[dict], task: dict) -> dict:
    total_gold = matched_gold = total_pred = matched_pred = item_hit = 0
    by_label: dict[str, dict[str, int]] = {}
    mode = task.get("match_mode", "min")
    threshold = float(task.get("match_threshold", 0.5))

    for item in results:
        golds = item.get("gold_spans", [])
        preds = item.get("pred_spans", [])
        total_gold += len(golds)
        total_pred += len(preds)
        item_has_hit = False
        for gold in golds:
            label = gold.get("label", task["task_id"])
            by_label.setdefault(label, {"gold": 0, "matched": 0})
            by_label[label]["gold"] += 1
            hit = any(span_matches(pred, gold, mode, threshold) for pred in preds)
            if hit:
                matched_gold += 1
                by_label[label]["matched"] += 1
                item_has_hit = True
        for pred in preds:
            if any(span_matches(pred, gold, mode, threshold) for gold in golds):
                matched_pred += 1
        if item_has_hit:
            item_hit += 1

    precision = matched_pred / total_pred if total_pred else 0.0
    recall = matched_gold / total_gold if total_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "task_id": task["task_id"],
        "dimension": task["dimension"],
        "language": task["language"],
        "num_items": len(results),
        "total_gold_spans": total_gold,
        "total_pred_spans": total_pred,
        "matched_gold_spans": matched_gold,
        "matched_pred_spans": matched_pred,
        "span_precision": precision,
        "span_recall": recall,
        "span_f1": f1,
        "item_hit_rate": item_hit / len(results) if results else 0.0,
        "label_recall": {k: v["matched"] / v["gold"] if v["gold"] else 0.0 for k, v in sorted(by_label.items())},
        "params": {k: task.get(k) for k in ["max_length", "max_spans", "top_token_pool", "merge_gap", "min_span_chars", "match_mode", "match_threshold", "span_context_chars", "span_max_chars"] if k in task},
    }


def load_model(model_path: str | Path, device: str, hf_device: int):
    model_path = str(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map={"": hf_device},
    )
    model = HookedTransformer.from_pretrained(
        "llama-7b",
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        dtype="float32",
        default_prepend_bos=False,
    )
    model.eval()
    return model, tokenizer


def delivery_item(result: dict) -> dict:
    traces = []
    for span in result["pred_spans"]:
        traces.append(
            {
                "type": span["type"],
                "feature_index": span["feature_index"],
                "top_words": [{"words": span["text"], "activation": span["activation"]}],
            }
        )
    return {
        "task_id": result["task_id"],
        "dimension": result["dimension"],
        "language": result["language"],
        "corpus_id": result["corpus_id"],
        "content": result["content"],
        "traces": traces,
    }


def main() -> None:
    args = parse_args()
    load_runtime_dependencies()
    config = json.loads(args.config_path.read_text(encoding="utf-8"))
    selected = set(args.task or [])
    tasks = [task for task in config["tasks"] if not selected or task["task_id"] in selected]
    if not tasks:
        raise ValueError(f"No task selected from {selected}")

    model_path = args.model_path or config["base_model_path"]
    torch.set_grad_enabled(False)
    model, tokenizer = load_model(model_path, args.device, args.hf_device)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    all_delivery = []
    summaries = []

    for task in tasks:
        task_dir = args.results_dir / task["task_id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Running {task['task_id']} ({task['dimension']}, {task['language']}) ===")
        corpus = load_json(task["corpus_path"])
        if args.limit is not None:
            corpus = corpus[: args.limit]
        gold = load_json(task["gold_path"]) if task.get("gold_path") and resolve_path(task["gold_path"]).exists() else None
        items = attach_gold(corpus, gold)
        sae = SAE.load_from_pretrained(resolve_path(task["sae_path"]), device=args.device, dtype="float32")
        sae.eval()
        results = [trace_one(model, sae, tokenizer, item, task, args.device) for item in tqdm(items, desc=task["task_id"])]
        summary = evaluate(results, task)
        summary["sae_path"] = task["sae_path"]
        summary["corpus_path"] = task["corpus_path"]
        summaries.append(summary)
        (task_dir / "trace_predictions.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        (task_dir / "trace_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        task_delivery = [delivery_item(item) for item in results if item.get("pred_spans")]
        (task_dir / "result.json").write_text(json.dumps(task_delivery, ensure_ascii=False, indent=2), encoding="utf-8")
        all_delivery.extend(task_delivery)
        del sae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.output_path.write_text(json.dumps(all_delivery, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path = args.results_dir / "summary.json"
    summary_path.write_text(json.dumps({"tasks": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved unified result to {args.output_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
