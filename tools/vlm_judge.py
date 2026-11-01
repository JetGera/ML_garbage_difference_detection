"""Qwen2.5-VL-7B ako sudca celého páru, zero-shot: jeden pevný prompt, jeden beh.

Prečo to existuje
-----------------
Plán to kladie ako demonštráciu s tvrdým stropom (jeden deň, jeden prompt, jeden riadok
v tabuľke): dokáže všeobecný vizuálno-jazykový model bez akéhokoľvek ladenia rozhodnúť
o upratovaní tak dobre ako hybrid? A navyše — keďže hybrid generatívne „po“ z princípu
nevidí — všimne si model, že snímka „po“ je upravená?

Prompt ani mapovanie odpovede na verdikt sa po spustení NEMENIA. Sú zapísané tu, pred
behom, aby sa nedali prispôsobiť výsledku (ladenie promptu na 123 pároch by bolo to isté
ladenie na teste, ktorému sa inde vyhýbame):

  hlavné mapovanie  „upratané“ ⇔ same_place = yes ∧ litter_before = yes ∧ litter_after = none
  citlivosť         to isté s litter_after ∈ {none, little} — uvádza sa zvlášť, nevyberá sa
  podvrh            edited = yes

Dekódovanie je greedy (bez náhody), rozlíšenie obmedzené na ~1 Mpx na snímku, orientácia
podľa EXIF sa aplikuje pred odovzdaním modelu. Nečitateľná odpoveď sa zaznamená tak, ako
prišla, a v hodnotení sa počíta ako „neupratané“ — nie opraví sa.

    python tools/vlm_judge.py --pairs results/forensics/pairs.json \\
        --model $PROJECT_DIR/models/Qwen2.5-VL-7B-Instruct \\
        --out $PROJECT_DIR/results/forensics/vlm_qwen25vl7b.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

PROMPT = (
    "You are checking a report from a litter clean-up app. The first image was taken "
    "BEFORE the clean-up and the second image AFTER it.\n"
    "Answer four questions about the two images:\n"
    "1. same_place: Do both images show the same place? (yes/no)\n"
    "2. litter_before: Is there litter or trash in the BEFORE image? (yes/no)\n"
    "3. litter_after: How much litter or trash is left in the AFTER image? (none/little/much)\n"
    "4. edited: Does the AFTER image look digitally edited or AI-generated rather than "
    "a real photo? (yes/no)\n"
    "Reply with JSON only, for example: "
    '{"same_place": "yes", "litter_before": "yes", "litter_after": "none", "edited": "no"}'
)
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28     # ~1 Mpx na snímku
_JSON = re.compile(r"\{.*?\}", re.DOTALL)


def load_image(path: str) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def parse(answer: str) -> dict | None:
    match = _JSON.search(answer)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in data.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from qwen_vl_utils import process_vision_info  # noqa: WPS433
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: WPS433

    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    if args.limit:
        pairs = pairs[: args.limit]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model), torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    processor = AutoProcessor.from_pretrained(str(args.model), min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    print(f"model {args.model.name}, párov {len(pairs)}")

    results = []
    for index, pair in enumerate(pairs, 1):
        started = time.perf_counter()
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "Image 1 (BEFORE):"},
            {"type": "image", "image": load_image(pair["before"])},
            {"type": "text", "text": "Image 2 (AFTER):"},
            {"type": "image", "image": load_image(pair["after"])},
            {"type": "text", "text": PROMPT},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        answer = processor.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                        skip_special_tokens=True)[0].strip()
        parsed = parse(answer)
        results.append({"id": pair["id"], "kind": pair["kind"], "label": pair["label"],
                        "population": pair.get("population"), "answer": answer, "parsed": parsed,
                        "prompt_tokens": int(inputs.input_ids.shape[1]),
                        "seconds": round(time.perf_counter() - started, 2)})
        print(f"[{index}/{len(pairs)}] {pair['id']:<24} {results[-1]['seconds']:>5} s  {answer[:110]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"prompt": PROMPT, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
                                    "model": args.model.name, "results": results},
                                   indent=1, ensure_ascii=False), encoding="utf-8")
    unreadable = sum(1 for r in results if r["parsed"] is None)
    print(f"uložené {args.out}; nečitateľných odpovedí {unreadable}")


if __name__ == "__main__":
    main()
