"""Feasibility of reproducing the Claude Opus V2 task (claude_procedural_alignment_case_a_v2) as ONE Qwen3.5-9B request.

    python -m procedural_alignment.experiments.single_request_feasibility --workspace ../claude_procedural_alignment_case_a_v2 --case case_a
    ... --probe      # also try the complete prompt on the GPU with 1 output token (prefill memory only)

The request is TASK_PROMPT.md verbatim, then README.md and every file of evidence/ verbatim, as Opus read them. The
workspace's predictions/ (Opus's outputs) are never put in the prompt; only their token counts are used, as an estimate
of the output the task requires. Writes outputs/<case>/procedural_alignment/<run>/feasibility.json.
"""
import argparse
import json
import time
from pathlib import Path

from alignment_common.timeline import write_json

from ..staged_reasoning import sha

# Peak GPU memory of the production runner vs input tokens, measured on this GPU (RTX 5060 Ti, INT8, thinking off).
MEASURED = [(533, 11.28), (1583, 11.44), (3167, 11.72), (6377, 12.30), (9499, 12.86), (12606, 13.42), (15825, 14.00)]
CAP_GB, VERIFIED_MAX, WEIGHTS_GB = 14.5, 15825, 11.09
KV_BYTES = 8 * 2 * 4 * 256 * 2      # per token: 8 full-attention layers x (K, V) x 4 KV heads x 256 dims x bf16
OUTPUTS = ("compatibility.json", "alignments.json", "refinements.json", "final_segmentation.json", "manifest.json", "report.md")


def build(ws):
    files = [ws / "README.md", *sorted((ws / "evidence").glob("*"))]
    parts = [(ws / "TASK_PROMPT.md").read_text()]
    parts += [f"\n\n===== {f.relative_to(ws)} =====\n{f.read_text()}" for f in files]
    return "".join(parts), [str(f.relative_to(ws)) for f in [ws / "TASK_PROMPT.md", *files]]


def fit(points):
    """Least-squares line GB = a + b * tokens."""
    n = len(points)
    mx, my = sum(x for x, _ in points) / n, sum(y for _, y in points) / n
    b = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
    return my - b * mx, b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v3_holistic_feasibility")
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    ws = Path(a.workspace)
    prompt, files = build(ws)
    from transformers import AutoTokenizer
    from qwen_descriptions.infer import MODELS, model_path
    tok = AutoTokenizer.from_pretrained(model_path(MODELS["qwen35"])[0])
    n = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)
    per_file = {f: n((ws / f).read_text()) for f in files}
    out_files = {f: n((ws / "predictions" / f).read_text()) for f in OUTPUTS if (ws / "predictions" / f).exists()}
    n_in, n_out = n(chat), sum(out_files.values())
    a0, b = fit(MEASURED)
    need = lambda t: round(a0 + b * t, 2)
    res = {"workspace": str(ws), "files_in_prompt": files, "prompt_chars": len(prompt), "prompt_sha256": sha(prompt.encode()),
           "input_tokens_complete": n_in, "input_tokens_per_file": per_file,
           "required_output_tokens_estimate": n_out, "output_estimate_from": {f"predictions/{k}": v for k, v in out_files.items()},
           "model_max_context": 262144, "fits_model_context": n_in + n_out <= 262144,
           "memory_fit": {"gb_at_0_tokens": round(a0, 2), "gb_per_1k_tokens": round(b * 1000, 3), "points": MEASURED},
           "gpu_cap_gb": CAP_GB, "verified_max_input_tokens": VERIFIED_MAX,
           "max_tokens_under_cap_extrapolated": int((CAP_GB - a0) / b),
           "estimated_prefill_peak_gb": need(n_in),
           "estimated_decode_gb_at_end": round(WEIGHTS_GB + KV_BYTES * (n_in + n_out) / 2**30, 2),
           "kv_cache_gb_input": round(KV_BYTES * n_in / 2**30, 2), "kv_cache_gb_output": round(KV_BYTES * n_out / 2**30, 2),
           "fits_gpu": max(need(n_in), WEIGHTS_GB + KV_BYTES * (n_in + n_out) / 2**30) <= CAP_GB,
           "decode_time_estimate_h_at_3_tok_s": round(n_out / 3 / 3600, 1)}
    if a.probe:                                   # prefill of the complete prompt, 1 output token, nothing kept
        import torch
        from qwen_descriptions.observe import load_model
        model, meta = load_model()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            _, s, k_in, _, _ = model([("text", prompt)], max_new_tokens=1)
            res["probe"] = {"result": "completed", "input_tokens": k_in, "s": round(s, 1)}
        except torch.OutOfMemoryError as e:
            res["probe"] = {"result": "CUDA out of memory", "message": str(e)[:300]}
        res["probe"] |= {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                         "elapsed_s": round(time.time() - t0, 1), "gpu_memory_cap_gb": meta.get("gpu_memory_cap_gb"),
                         "vram_after_load_gb": meta.get("vram_after_load_gb")}
    out = Path(a.outputs) / a.case / "procedural_alignment" / a.run
    write_json(res, out / "feasibility.json")
    print(json.dumps({k: v for k, v in res.items() if k not in ("memory_fit",)}, indent=1))


if __name__ == "__main__":
    main()
