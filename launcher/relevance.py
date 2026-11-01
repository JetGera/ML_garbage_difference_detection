"""Zero-shot CLIP relevance gate.

First line of defence against spam / off-topic uploads: before running the
(expensive) analysis pipeline, verify that a photo actually depicts an outdoor
scene that could contain litter, rather than a screenshot, selfie, interior,
document, etc.

Uses open_clip zero-shot classification: the image is compared against a set of
English text prompts split into "relevant" (outdoor / litter / cleanup) and
"irrelevant" (indoor / selfie / screenshot / …) categories. No training needed.

Design goals:
  - Fully local, no API keys, CPU-friendly (tens of ms per image).
  - Graceful degradation: if open_clip or its weights are unavailable (e.g.
    offline first run), the gate disables itself and treats everything as
    relevant instead of breaking the API. The escalation to a multimodal LLM
    (second line of defence) is handled elsewhere and is out of scope here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Prompt:
    text: str
    relevant: bool
    # Short Slovak label used to explain a rejection to the user.
    sk_label: str


# Prompts describe the SCENE TYPE, not the presence of litter, so that both the
# "before" (dirty) and "after" (cleaned) outdoor photos count as relevant.
RELEVANCE_PROMPTS: tuple[_Prompt, ...] = (
    # --- relevant: outdoor public / natural environment ---
    _Prompt("a photo of an outdoor natural environment", True, "vonkajšia scéna"),
    _Prompt("a photo of a public outdoor space such as a street, park, forest or roadside", True, "vonkajšia scéna"),
    _Prompt("an outdoor area with scattered litter, garbage and waste", True, "vonkajšia scéna s odpadom"),
    _Prompt("an outdoor area that has been cleaned up after litter removal", True, "vyčistená vonkajšia scéna"),
    _Prompt("an illegal dump or pile of waste in nature", True, "nelegálna skládka"),
    # --- irrelevant: everything that is clearly not a cleanup scene ---
    _Prompt("an indoor room interior", False, "interiér"),
    _Prompt("a selfie or close-up portrait of a person's face", False, "portrét / selfie"),
    _Prompt("a screenshot of a phone screen or a computer application", False, "snímka obrazovky"),
    _Prompt("a scanned document, book page or page of text", False, "dokument / text"),
    _Prompt("a close-up photo of food on a plate", False, "jedlo"),
    _Prompt("a product photo on a plain background", False, "produktová fotografia"),
    _Prompt("a meme, cartoon or computer graphic image", False, "grafika / mém"),
    _Prompt("a blurry, black or meaningless image", False, "nečitateľná fotografia"),
)


@dataclass
class RelevanceResult:
    relevant: bool
    available: bool  # whether the CLIP model actually ran
    confidence: float = 0.0  # probability mass of relevant prompts (0..1)
    margin: float = 0.0  # relevant_prob - irrelevant_prob (-1..1)
    top_label: str = ""  # sk_label of the single best-matching prompt
    top_relevant: bool = True  # whether the best-matching prompt was relevant
    uncertain: bool = False
    scores: dict[str, float] = field(default_factory=dict)  # sk_label -> summed prob
    reason: str | None = None  # Slovak explanation when not relevant


class RelevanceGate:
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "auto",
        min_relevant_prob: float = 0.5,
        uncertain_margin: float = 0.15,
        on_uncertain: str = "relevant",
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.requested_device = device
        self.min_relevant_prob = float(min_relevant_prob)
        self.uncertain_margin = float(uncertain_margin)
        self.on_uncertain = on_uncertain.strip().lower()

        self._loaded = False
        self._available = False
        self._load_error: str | None = None
        self._model = None
        self._preprocess = None
        self._text_features = None
        self._logit_scale = 1.0
        self._device = "cpu"
        self._torch = None

    # ------------------------------------------------------------------
    # Lazy load
    # ------------------------------------------------------------------

    def _resolve_device(self, torch) -> str:
        requested = (self.requested_device or "auto").strip().lower()
        cuda = bool(torch.cuda.is_available())
        if requested in {"cpu", "cpu:0"}:
            return "cpu"
        if requested.startswith("cuda"):
            return requested if cuda else "cpu"
        return "cuda" if cuda else "cpu"

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._available
        self._loaded = True
        try:
            import torch
            import open_clip
        except Exception as exc:  # open_clip not installed
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "RelevanceGate disabled (open_clip unavailable): %s. "
                "Install open_clip_torch to enable the relevance filter.",
                self._load_error,
            )
            return False

        try:
            self._torch = torch
            self._device = self._resolve_device(torch)
            # The 'openai' checkpoints were trained with QuickGELU; use the
            # matching model variant to avoid an activation mismatch.
            model_name = self.model_name
            if self.pretrained == "openai" and "quickgelu" not in model_name.lower():
                model_name = f"{model_name}-quickgelu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=self.pretrained, device=self._device
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(model_name)
            tokens = tokenizer([p.text for p in RELEVANCE_PROMPTS]).to(self._device)
            with torch.no_grad():
                text_features = model.encode_text(tokens)
                text_features /= text_features.norm(dim=-1, keepdim=True)
            self._model = model
            self._preprocess = preprocess
            self._text_features = text_features
            self._logit_scale = float(model.logit_scale.exp().item())
            self._available = True
            logger.info(
                "RelevanceGate ready: %s/%s on %s (%d prompts)",
                self.model_name, self.pretrained, self._device, len(RELEVANCE_PROMPTS),
            )
        except Exception as exc:  # weights download failed (offline), etc.
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "RelevanceGate disabled (model load failed): %s. "
                "Treating all images as relevant.",
                self._load_error,
            )
            self._available = False

        return self._available

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @property
    def status(self) -> dict[str, object]:
        return {
            "available": self._ensure_loaded(),
            "model": f"{self.model_name}/{self.pretrained}",
            "device": self._device,
            "error": self._load_error,
        }

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def check(self, image_path: str | Path, side: str = "") -> RelevanceResult:
        if not self._ensure_loaded():
            return RelevanceResult(relevant=True, available=False)

        torch = self._torch
        try:
            from PIL import Image

            with Image.open(image_path) as raw:
                image = raw.convert("RGB")
            tensor = self._preprocess(image).unsqueeze(0).to(self._device)
            with torch.no_grad():
                image_features = self._model.encode_image(tensor)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                logits = self._logit_scale * image_features @ self._text_features.T
                probs = logits.softmax(dim=-1).squeeze(0).tolist()
        except Exception as exc:
            logger.warning("RelevanceGate inference failed on %s: %s", image_path, exc)
            return RelevanceResult(relevant=True, available=False)

        scores: dict[str, float] = {}
        relevant_prob = 0.0
        for prompt, prob in zip(RELEVANCE_PROMPTS, probs):
            scores[prompt.sk_label] = round(scores.get(prompt.sk_label, 0.0) + prob, 4)
            if prompt.relevant:
                relevant_prob += prob

        best_index = max(range(len(probs)), key=lambda i: probs[i])
        best_prompt = RELEVANCE_PROMPTS[best_index]
        margin = relevant_prob - (1.0 - relevant_prob)
        uncertain = abs(margin) < self.uncertain_margin

        relevant = relevant_prob >= self.min_relevant_prob
        if uncertain and self.on_uncertain == "relevant":
            relevant = True

        reason = None
        if not relevant:
            label = best_prompt.sk_label if not best_prompt.relevant else "nesúvisiaci obsah"
            side_prefix = f"Fotografia ({side}) " if side else "Fotografia "
            reason = f"{side_prefix}nevyzerá ako scéna s odpadom vo vonkajšom prostredí – rozpoznané ako: {label}."

        return RelevanceResult(
            relevant=relevant,
            available=True,
            confidence=round(relevant_prob, 4),
            margin=round(margin, 4),
            top_label=best_prompt.sk_label,
            top_relevant=best_prompt.relevant,
            uncertain=uncertain,
            scores=scores,
            reason=reason,
        )

    # Prompts for the auxiliary litter-score signal used by the hybrid method.
    _LITTER_PROMPTS = (
        "a photo of an outdoor area with a lot of litter, garbage and trash",
        "a photo of a clean outdoor area without any litter",
    )

    def litter_score(self, image_path: str | Path) -> float | None:
        """P(area is littered) in [0,1] via zero-shot CLIP; None if unavailable.

        Reuses the already-loaded model. Used by the hybrid as a cheap global
        "dirtiness" signal (compare before vs after → cleanup delta).
        """
        if not self._ensure_loaded():
            return None
        torch = self._torch
        try:
            import open_clip
            from PIL import Image

            if getattr(self, "_litter_text_features", None) is None:
                tokenizer = open_clip.get_tokenizer(
                    f"{self.model_name}-quickgelu" if self.pretrained == "openai" and "quickgelu" not in self.model_name.lower() else self.model_name
                )
                tokens = tokenizer(list(self._LITTER_PROMPTS)).to(self._device)
                with torch.no_grad():
                    tf = self._model.encode_text(tokens)
                    tf /= tf.norm(dim=-1, keepdim=True)
                self._litter_text_features = tf

            with Image.open(image_path) as raw:
                image = raw.convert("RGB")
            tensor = self._preprocess(image).unsqueeze(0).to(self._device)
            with torch.no_grad():
                feat = self._model.encode_image(tensor)
                feat /= feat.norm(dim=-1, keepdim=True)
                probs = (self._logit_scale * feat @ self._litter_text_features.T).softmax(dim=-1).squeeze(0).tolist()
            return float(probs[0])  # P(littered)
        except Exception as exc:
            logger.warning("RelevanceGate.litter_score failed on %s: %s", image_path, exc)
            return None

    def check_pair(self, before_path: str | Path, after_path: str | Path) -> RelevanceResult:
        """Both photos must be plausible outdoor scenes. Reject if either fails."""
        before = self.check(before_path, side="pred")
        after = self.check(after_path, side="po")
        if not before.available:
            return before  # gate disabled -> relevant, available False
        if not before.relevant:
            return before
        if not after.relevant:
            return after
        # Both relevant: return the less confident of the two for reporting.
        return before if before.confidence <= after.confidence else after
