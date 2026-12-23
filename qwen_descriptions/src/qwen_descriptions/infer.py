"""Zero-shot inference for one model (run inside that model's environment; one model per process).

    python -m qwen_descriptions.infer --model qwen35 [--configs E1 E2 E3] [--clips case_b/clip_005 ...]

Responses are cached per (model, configuration, clip) under
outputs/vlm_comparison/v1/responses/<model>/<config>/<case>__<clip>.json and skipped when present
(failed ones are retried only with --retry-failed). Greedy decoding, the same max_new_tokens and the
same 8-bit weight quantization for all models (none fits in BF16 on a 16 GB GPU with visual inputs).
"""
import argparse
import json
import os
import platform
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

from .inputs import CONFIGS, build, load_manifest, load_prompt

MAX_NEW_TOKENS = 1536
GPU_FRACTION = 0.94         # beyond this PyTorch raises OOM instead of spilling into WSL shared memory
MODELS = {
    "qwen35": {"label": "Qwen3.5-9B", "repo": "Qwen/Qwen3.5-9B", "subfolder": None, "env": "vlm_qwen35",
               "skip": ["model.visual", "visual", "lm_head"],
               "video": "transformers Qwen3VLVideoProcessor, fps=2 (Qwen default), default pixel budget, PyAV decoding"},
    "hulumed": {"label": "Hulu-Med-7B", "repo": "ZJU-AI4H/Hulu-Med-7B", "subfolder": None, "env": "vlm_qwen2",
                "skip": ["vision_encoder", "mm_projector", "lm_head"],
                "video": "Hulu-Med processor (decord), fps=1, max_frames=1800 (model card example); "
                         "vision attention run per frame/image (exact replacement for flash-attn varlen)"},
    "surgvidlm": {"label": "SurgVidLM (stage 1)", "repo": "jwang01/surgvidlm", "subfolder": "surgvidlm-stage1",
                  "env": "vlm_qwen2", "skip": ["visual", "lm_head"],
                  "video": "qwen_vl_utils, fps=2, max_pixels=224*224 (SurgVidLM inference script)"},
}


def model_path(spec):
    from huggingface_hub import snapshot_download
    p = snapshot_download(spec["repo"], local_files_only=True,
                          allow_patterns=[f"{spec['subfolder']}/*"] if spec["subfolder"] else None)
    return os.path.join(p, spec["subfolder"]) if spec["subfolder"] else p, os.path.basename(p)


def quantization(spec):
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=spec["skip"])


def use_pyav_video_decoding():
    """transformers 5.26 video processors hard-code torchcodec (not installed; torchvision decoding was
    removed in 0.26). Decode with transformers' own PyAV loader instead, with the processor's unchanged
    frame-sampling function: same sampled frames, different decoding library."""
    from transformers import video_processing_utils as vpu
    from transformers.video_utils import load_video

    def fetch_videos(self, video_url_or_urls, sample_indices_fn=None):
        if isinstance(video_url_or_urls, list):
            return list(zip(*[fetch_videos(self, x, sample_indices_fn) for x in video_url_or_urls]))
        return load_video(video_url_or_urls, backend="pyav", sample_indices_fn=sample_indices_fn)
    vpu.VideoProcessorMixin.fetch_videos = fetch_videos


class Qwen35:
    def __init__(self, path, spec):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        use_pyav_video_decoding()
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda:0", quantization_config=quantization(spec),
            attn_implementation="sdpa").eval()

    def __call__(self, content, max_new_tokens=MAX_NEW_TOKENS):
        parts = [{"type": "text", "text": v} if k == "text" else {"type": k, k: v} for k, v in content]
        kw = {"processor_kwargs": {"fps": 2.0}} if any(k == "video" for k, _ in content) else {}
        inputs = self.proc.apply_chat_template([{"role": "user", "content": parts}], add_generation_prompt=True,
                                               tokenize=True, return_dict=True, return_tensors="pt",
                                               enable_thinking=False, **kw).to("cuda:0")
        info = video_info(inputs, patch=16)
        t0 = time.time()
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.proc.decode(new, skip_special_tokens=True), time.time() - t0, int(inputs["input_ids"].shape[1]), len(new), info


class SurgVidLM:
    def __init__(self, path, spec):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map="cuda:0", quantization_config=quantization(spec),
            attn_implementation="sdpa").eval()

    def __call__(self, content):
        from qwen_vl_utils import process_vision_info
        parts = []
        for k, v in content:
            if k == "text":
                parts.append({"type": "text", "text": v})
            elif k == "image":
                parts.append({"type": "image", "image": v})
            else:
                parts.append({"type": "video", "video": v, "max_pixels": 224 * 224, "fps": 2.0})
        msgs = [{"role": "user", "content": parts}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos, vkw = process_vision_info(msgs, return_video_kwargs=True)
        inputs = self.proc(text=[text], images=images, videos=videos, padding=True, return_tensors="pt",
                           **vkw).to("cuda:0")
        info = video_info(inputs, patch=14)
        if videos:
            info["sampled_fps"] = vkw.get("fps")
        t0 = time.time()
        out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.proc.decode(new, skip_special_tokens=True), time.time() - t0, int(inputs["input_ids"].shape[1]), len(new), info


class HuluMed:
    def __init__(self, path, spec):
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda:0",
            quantization_config=quantization(spec), attn_implementation="sdpa").eval()
        patch_vision_sdpa(self.model)

    def __call__(self, content):
        import tempfile
        parts, modal = [], "text"
        with tempfile.TemporaryDirectory() as tmp:      # the processor accepts image paths, not PIL objects
            for k, v in content:
                if k == "text":
                    parts.append({"type": "text", "text": v})
                elif k == "image":
                    path = os.path.join(tmp, f"{len(parts):03d}.png")
                    v.save(path)
                    parts.append({"type": "image", "image": {"image_path": path}})
                    modal = "image"
                else:
                    parts.append({"type": "video", "video": {"video_path": v, "fps": 1, "max_frames": 1800}})
                    modal = "video"
            inputs = self.proc(conversation=[{"role": "user", "content": parts}], add_system_prompt=True,
                               add_generation_prompt=True, return_tensors="pt")
        inputs = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        info = {"modal": modal}
        if modal == "video" and "grid_sizes" in inputs:
            g = inputs["grid_sizes"]
            info.update(frames_sampled=int(g[:, 0].sum()), frame_resolution_px=[int(g[0, 1]) * 14, int(g[0, 2]) * 14])
        t0 = time.time()
        out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                  pad_token_id=self.proc.tokenizer.eos_token_id)
        text = self.proc.batch_decode(out, skip_special_tokens=True, use_think=False)[0].strip()
        return text, time.time() - t0, int(inputs["input_ids"].shape[1]), int(out.shape[1]), info


def patch_vision_sdpa(model):
    """Two exact memory fixes for Hulu-Med's remote code. (1) Its vision encoder expects flash-attn varlen attention (one attention per frame/image).
    flash-attn is not available for this GPU/torch build, and its SDPA fallback builds one dense
    block-diagonal mask over all patches (110 GiB for a 5 s 1080p clip). This replaces it with SDPA run
    per cu_seqlens segment: the same computation as the block-diagonal mask and as flash varlen."""
    import sys
    import torch.nn.functional as F
    cls = next(type(m) for m in model.modules() if type(m).__name__ == "VisionSdpaAttention")
    rope = sys.modules[cls.__module__].apply_rotary_pos_emb_vision

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
        n = hidden_states.shape[0]
        q, k, v = (proj(hidden_states).view(n, self.num_heads, self.head_dim)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        q = rope(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
        k = rope(k.unsqueeze(0), rotary_pos_emb).squeeze(0)
        out = torch.empty_like(q)
        for a, b in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            seg = (x[a:b].transpose(0, 1).unsqueeze(0) for x in (q, k, v))    # 4-D: fused (flash) kernel
            out[a:b] = F.scaled_dot_product_attention(*seg)[0].transpose(0, 1)
        return self.out_proj(out.reshape(n, -1))
    cls._original_forward, cls.forward = cls.forward, forward

    # The remote-code forward does not expose logits_to_keep, so generate() computes logits for the
    # whole prompt (3+ GB for a video). Greedy decoding reads only the last position: same output.
    lm = type(model)
    if not hasattr(lm, "_original_forward"):
        import functools
        orig = lm.forward

        @functools.wraps(orig)                          # keep the signature generate() validates against
        def lm_forward(self, *args, **kwargs):
            if kwargs.get("labels") is None:
                kwargs.setdefault("logits_to_keep", 1)
            return orig(self, *args, **kwargs)
        lm._original_forward, lm.forward = orig, lm_forward
    return cls


def video_info(inputs, patch):
    """Frames and resolution the Qwen-style processor actually produced (temporal patch 2)."""
    info = {}
    if "video_grid_thw" in inputs:
        t, h, w = (int(x) for x in inputs["video_grid_thw"][0])
        info.update(frames_sampled=2 * t, frame_resolution_px=[h * patch, w * patch])
    if "image_grid_thw" in inputs:
        g = inputs["image_grid_thw"]
        info.update(image_resolution_px=[int(g[0, 1]) * patch, int(g[0, 2]) * patch])
    return info


ADAPTERS = {"qwen35": Qwen35, "hulumed": HuluMed, "surgvidlm": SurgVidLM}


def run(model, configs, clips, outputs="outputs", out_root="outputs/vlm_comparison/v1", retry_failed=False):
    spec = MODELS[model]
    manifest, prompt = load_manifest(), load_prompt()
    items = [c for c in manifest["clips"] if not clips or f"{c['case']}/{c['clip']}" in clips]
    root = Path(out_root) / "responses" / model
    todo = []
    for cfg in configs:
        for it in items:
            p = root / cfg / f"{it['case']}__{it['clip']}.json"
            if p.exists() and (not retry_failed or json.load(open(p))["status"] == "ok"):
                continue
            todo.append((cfg, it, p))
    print(f"{model}: {len(todo)} to run", flush=True)
    if not todo:
        return
    path, revision = model_path(spec)
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    adapter = ADAPTERS[model](path, spec)
    import transformers, bitsandbytes
    meta = {"model": model, "label": spec["label"], "repo": spec["repo"], "subfolder": spec["subfolder"],
            "revision": revision, "env": spec["env"], "weights": "INT8 (bitsandbytes LLM.int8) language model; "
            f"BF16 compute; not quantized: {spec['skip']}", "attention": "sdpa",
            "generation": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
            "gpu_memory_cap_gb": round(GPU_FRACTION * torch.cuda.get_device_properties(0).total_memory / 2**30, 2), "video_sampling": spec["video"],
            "load_s": round(time.time() - t0, 1), "vram_after_load_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
            "torch": torch.__version__, "transformers": transformers.__version__, "bitsandbytes": bitsandbytes.__version__,
            "gpu": torch.cuda.get_device_name(0), "python": platform.python_version()}
    root.mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(root / "model_info.json", "w"), indent=1)
    for cfg, it, p in todo:
        rec = {"model": model, "config": cfg, "case": it["case"], "clip": it["clip"]}
        try:
            t1 = time.time()
            content, rec["input"] = build(it, cfg, prompt, outputs)
            torch.cuda.reset_peak_memory_stats()
            text, gen_s, n_in, n_out, info = adapter(content)
            rec["input"].update(info)
            rec.update(status="ok", response=text, generate_s=round(gen_s, 2), total_s=round(time.time() - t1, 2),
                       input_tokens=n_in, output_tokens=n_out, hit_max_tokens=n_out >= MAX_NEW_TOKENS,
                       peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        except Exception as e:                  # recorded and reported, never hidden
            rec.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:],
                       peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            torch.cuda.empty_cache()
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(rec, open(p, "w"), indent=1)
        print(f"{model} {cfg} {it['case']}/{it['clip']}: {rec['status']} "
              f"{rec.get('generate_s', '')}s out={rec.get('output_tokens', '')} vram={rec['peak_vram_gb']}GB "
              f"{rec.get('error', '')[:200]}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    p.add_argument("--clips", nargs="*", default=[], help="case/clip ids; default all in the manifest")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--out-root", default="outputs/vlm_comparison/v1")
    p.add_argument("--retry-failed", action="store_true")
    a = p.parse_args()
    run(a.model, a.configs, a.clips, a.outputs, a.out_root, a.retry_failed)


if __name__ == "__main__":
    main()
