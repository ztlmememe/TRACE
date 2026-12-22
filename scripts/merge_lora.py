import argparse
import json
import os
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--adapter_dir",
        required=True,
        help="dir with adapter_config.json + adapter weights",
    )
    ap.add_argument(
        "--out_dir", required=True, help="ABSOLUTE output dir for the merged full model"
    )
    ap.add_argument(
        "--base_model",
        default=None,
        help="override base; default read from adapter_config.json",
    )
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    adapter_dir = os.path.abspath(args.adapter_dir)
    out_dir = os.path.abspath(args.out_dir)
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    if not os.path.isfile(cfg_path):
        print(
            f"[merge_lora][FATAL] no adapter_config.json in {adapter_dir}", flush=True
        )
        return 1
    with open(cfg_path, "r", encoding="utf-8") as f:
        acfg = json.load(f)
    base = args.base_model or acfg.get("base_model_name_or_path")
    if not base:
        print(
            "[merge_lora][FATAL] adapter_config.json has no base_model_name_or_path",
            flush=True,
        )
        return 1
    print(f"[merge_lora] adapter={adapter_dir}", flush=True)
    print(f"[merge_lora] base={base}", flush=True)
    print(f"[merge_lora] out={out_dir}", flush=True)

    dtype = getattr(torch, args.dtype)
    base_model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(base_model, adapter_dir).merge_and_unload()
    os.makedirs(out_dir, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)

    try:
        tok = AutoTokenizer.from_pretrained(adapter_dir)
    except Exception:
        tok = AutoTokenizer.from_pretrained(base)
    tok.save_pretrained(out_dir)
    try:
        from transformers import AutoProcessor

        AutoProcessor.from_pretrained(base).save_pretrained(out_dir)
        print(
            "[merge_lora] saved processor (preprocessor_config.json/processor_config.json)",
            flush=True,
        )
    except Exception as e:
        print(
            f"[merge_lora] no processor saved ({e!r}) — ok for text-only models",
            flush=True,
        )
    print(f"[merge_lora] saved merged model + tokenizer to {out_dir}", flush=True)

    files = os.listdir(out_dir)
    has_config = "config.json" in files
    has_weights = any(fn.endswith((".safetensors", ".bin")) for fn in files)
    has_tok = any(fn.startswith("tokenizer") for fn in files)
    if not (has_config and has_weights and has_tok):
        print(
            f"[merge_lora][FATAL] incomplete merged dir: config={has_config} "
            f"weights={has_weights} tokenizer={has_tok}",
            flush=True,
        )
        return 1
    AutoConfig.from_pretrained(out_dir)
    AutoTokenizer.from_pretrained(out_dir)
    print(
        f"[merge_lora][OK] merged base verified at {out_dir} "
        f"(config+tokenizer reload smoke passed; the full-model load test is the GRPO train start)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
