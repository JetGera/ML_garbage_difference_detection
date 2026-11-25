from __future__ import annotations

import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from launcher.runners import create_runner

from launcher.scene_match import SceneMatcher
from launcher.shared_models import register as register_shared_models

from .config import ApiConfig, load_config
from .relevance import RelevanceGate
from .schemas import BeforeCheckResponse, HealthResponse, PairAnalysisResponse, PrecheckResponse
from .verdict import build_irrelevant_verdict, build_pair_verdict

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@lru_cache(maxsize=1)
def get_config() -> ApiConfig:
    return load_config()


@lru_cache(maxsize=1)
def get_runner():
    config = get_config()
    return create_runner(config.method_id, device=config.device, force_cpu=config.force_cpu)


@lru_cache(maxsize=1)
def get_relevance_gate() -> RelevanceGate | None:
    config = get_config()
    if not config.relevance_enabled:
        return None
    gate = RelevanceGate(
        model_name=config.relevance_model,
        pretrained=config.relevance_pretrained,
        device="cpu" if config.force_cpu else config.device,
        min_relevant_prob=config.relevance_min_prob,
        uncertain_margin=config.relevance_uncertain_margin,
        on_uncertain=config.relevance_on_uncertain,
    )
    # Publish this configured instance process-wide so the method runners
    # (hybrid, precheck) reuse it instead of loading a second CLIP.
    register_shared_models(gate=gate)
    return gate


@lru_cache(maxsize=1)
def get_scene_matcher() -> SceneMatcher | None:
    config = get_config()
    if not config.scene_match_enabled:
        return None
    matcher = SceneMatcher(
        backend=config.scene_match_backend,
        device="cpu" if config.force_cpu else config.device,
        min_inliers=config.scene_match_min_inliers,
        min_inlier_ratio=config.scene_match_min_inlier_ratio,
        min_overlap=config.scene_match_min_overlap,
        on_uncertain=config.scene_match_on_uncertain,
    )
    register_shared_models(matcher=matcher)
    return matcher


def _suffix_for_upload(upload: UploadFile) -> str:
    filename = upload.filename or "image.jpg"
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return suffix
    content_type = (upload.content_type or "").lower()
    if "png" in content_type:
        return ".png"
    if "webp" in content_type:
        return ".webp"
    return ".jpg"


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)


app = FastAPI(title="AI Photo Pair Analyzer API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    config = get_config()
    gate = get_relevance_gate()
    matcher = get_scene_matcher()
    return HealthResponse(
        ok=True,
        methodId=config.method_id,
        device=config.device,
        relevanceEnabled=config.relevance_enabled,
        relevanceAvailable=bool(gate is not None and gate.available),
        sceneMatchEnabled=config.scene_match_enabled,
        sceneMatchAvailable=bool(matcher is not None and matcher.available),
    )


@app.post("/api/v1/precheck-pair", response_model=PrecheckResponse)
async def precheck_pair(
    before: UploadFile = File(...),
    after: UploadFile = File(...),
) -> PrecheckResponse:
    """Fast validation of the just-taken "after" photo (~0.5 s, no segmentation).

    Called by the capture screen right after the shot so the user can be asked
    for a retake while still on site, instead of waiting ~15 s for the full
    analysis to return a verdict they cannot act on.
    """
    from launcher.precheck import run_precheck

    temp_dir = Path(tempfile.mkdtemp(prefix="ai-precheck-"))
    before_path = temp_dir / f"before{_suffix_for_upload(before)}"
    after_path = temp_dir / f"after{_suffix_for_upload(after)}"
    try:
        await _save_upload(before, before_path)
        await _save_upload(after, after_path)
        result = run_precheck(
            before_path, after_path, matcher=get_scene_matcher(), gate=get_relevance_gate()
        )
        return PrecheckResponse(
            ok=result.ok,
            retakeRecommended=result.retake_recommended,
            message=result.primary_message,
            issues=[{"code": i.code, "severity": i.severity, "message": i.message} for i in result.issues],
            metrics=result.metrics,
            elapsedMs=result.elapsed_ms,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/v1/check-before", response_model=BeforeCheckResponse)
async def check_before(before: UploadFile = File(...)) -> BeforeCheckResponse:
    """Run the detector on a single "before" frame, before any cleaning happens.

    Measured on this dataset, 57% of the hybrid's misses are scenes where the
    detector finds nothing in `before`; the evidence gate then answers
    `not_cleaned`. Without this endpoint the user learns that only after the work
    is done. Here the same three quantities are checked against the *same*
    thresholds the gate uses, so a frame accepted now cannot be rejected later
    for lack of evidence.

    Costs one detector pass (~3.4 s warm) — paid while the user is still standing
    on the spot and can act on the answer.
    """
    from launcher.hybrid_fusion import before_evidence_credible

    temp_dir = Path(tempfile.mkdtemp(prefix="ai-before-"))
    before_path = temp_dir / f"before{_suffix_for_upload(before)}"
    try:
        await _save_upload(before, before_path)
        runner = get_runner()
        yolo = getattr(runner, "inspect_image", None)
        if yolo is None:
            # Non-detector methods cannot answer this question; say so rather than
            # guessing, and let the caller treat it as "not checked".
            raise HTTPException(status_code=501, detail="Active method has no single-image detector")

        metrics = yolo(before_path)
        # Rovnaká brána ako pri analýze dvojice: nahlásenie skládky ju inak nemá
        # a prešla by aj fotka izby.
        gate = get_relevance_gate()
        relevance = gate.check(before_path) if gate is not None else None
        usable = before_evidence_credible(
            int(metrics["instance_count"]),
            float(metrics["mean_confidence"]),
            float(metrics["mask_area_ratio"]),
        )
        message = (
            "Odpad je na fotke rozpoznaný."
            if usable
            else "Na fotke sa nepodarilo rozpoznať odpad. Skúste sa priblížiť alebo zmeniť uhol."
        )
        return BeforeCheckResponse(
            usable=usable,
            message=message,
            instance_count=int(metrics["instance_count"]),
            confidence=float(metrics["mean_confidence"]),
            area_ratio=float(metrics["mask_area_ratio"]),
            elapsed_ms=float(metrics["inference_ms"]),
            relevant=relevance.relevant if relevance is not None and relevance.available else None,
            relevance_reason=relevance.reason if relevance is not None and relevance.available else None,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/v1/contours")
async def contours(before: UploadFile = File(...)) -> dict:
    """Obrys fotografie „pred“ ako priehľadný PNG pre režim obrysov v kamere."""
    import base64

    from launcher.live_guide import contour_png, litter_mask

    temp_dir = Path(tempfile.mkdtemp(prefix="ai-contours-"))
    before_path = temp_dir / f"before{_suffix_for_upload(before)}"
    try:
        await _save_upload(before, before_path)
        # Odpad z detektora sa v obryse zvýrazní zelenou (jeden priechod detektora,
        # rovnaký ako pri kontrole fotky „pred“). Hybrid má detektor v `_yolo`.
        runner = get_runner()
        if hasattr(runner, "_ensure"):
            runner._ensure()
        detector = getattr(runner, "_yolo", None) or (runner if hasattr(runner, "_run_predict") else None)
        mask = litter_mask(detector, before_path) if detector is not None else None
        result = contour_png(before_path, litter_mask=mask)
        if result is None:
            raise HTTPException(status_code=422, detail="Obrázok sa nepodarilo načítať.")
        png, width, height = result
        return {
            "contourBase64": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
            "width": width,
            "height": height,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/v1/align-hint")
async def align_hint(before: UploadFile = File(...), frame: UploadFile = File(...)) -> dict:
    """Priebežná rada pri mierení: sedí záber s fotografiou „pred“? (~0,3 s, iba LoFTR)."""
    from launcher.live_guide import alignment_hint

    temp_dir = Path(tempfile.mkdtemp(prefix="ai-align-"))
    before_path = temp_dir / f"before{_suffix_for_upload(before)}"
    frame_path = temp_dir / f"frame{_suffix_for_upload(frame)}"
    try:
        await _save_upload(before, before_path)
        await _save_upload(frame, frame_path)
        return alignment_hint(before_path, frame_path, get_scene_matcher())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/v1/analyze-pair", response_model=PairAnalysisResponse)
async def analyze_pair(
    before: UploadFile = File(...),
    after: UploadFile = File(...),
    pair_index: int = Form(0),
) -> PairAnalysisResponse:
    config = get_config()
    temp_dir = Path(tempfile.mkdtemp(prefix="ai-analyze-"))
    before_path = temp_dir / f"before{_suffix_for_upload(before)}"
    after_path = temp_dir / f"after{_suffix_for_upload(after)}"

    try:
        await _save_upload(before, before_path)
        await _save_upload(after, after_path)

        # First line of defence: skip analysis for off-topic / spam uploads.
        gate = get_relevance_gate()
        if gate is not None:
            relevance = gate.check_pair(before_path, after_path)
            if relevance.available and not relevance.relevant:
                return build_irrelevant_verdict(
                    reason=relevance.reason,
                    confidence=relevance.confidence,
                    method_id=config.method_id,
                    pair_index=pair_index,
                    reason_code="off_topic",
                )

        # Pair-consistency: before/after must show the same location.
        matcher = get_scene_matcher()
        if matcher is not None:
            scene = matcher.match(before_path, after_path)
            if scene.failed:
                # Nie je to chyba používateľa, preto nie „iné miesto“; bez overenia
                # sa však analýza nesmie vydať za úspešnú. Aplikácia ponúkne opakovanie.
                raise HTTPException(
                    status_code=503,
                    detail="Zhodu miesta sa nepodarilo overiť. Skúste analýzu zopakovať.",
                )
            if scene.available and not scene.same_scene:
                return build_irrelevant_verdict(
                    reason=scene.reason,
                    confidence=None,
                    method_id=config.method_id,
                    pair_index=pair_index,
                    reason_code="scene_mismatch",
                )

        runner = get_runner()
        result = runner.analyze(before_path, after_path)
        verdict = build_pair_verdict(result, config, pair_index=pair_index)
        masks = (result.artifacts or {}).get("before_masks")
        if masks is not None and verdict.removed_trash_objects is not None:
            from .litter_types import removed_weight

            weighted = removed_weight(
                before_path, masks, int(verdict.removed_trash_objects),
                int(result.metrics.get("before_instance_count", 0)),
            )
            if weighted is not None:
                verdict.removed_trash_weight = weighted["weight"]
        return verdict
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@lru_cache(maxsize=1)
def get_anonymizer():
    from launcher.anonymize import Anonymizer

    config = get_config()
    return Anonymizer(device="cpu" if config.force_cpu else config.device)


@app.post("/api/v1/anonymize")
async def anonymize(image: UploadFile = File(...), plates: str | None = Form(None)) -> dict:
    """Kópia fotografie na zverejnenie: rozmazané postavy ľudí a evidenčné čísla (launcher/anonymize.py).

    Výstup je JPEG bez metadát EXIF, takže zverejnená kópia nenesie ani polohu z fotoaparátu.
    """
    import base64
    import time

    import cv2

    temp_dir = Path(tempfile.mkdtemp(prefix="ai-anonymize-"))
    image_path = temp_dir / f"image{_suffix_for_upload(image)}"
    try:
        await _save_upload(image, image_path)
        started = time.perf_counter()
        try:
            result = get_anonymizer().anonymize_file(image_path, plates=plates)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        ok, encoded = cv2.imencode(".jpg", result.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(status_code=500, detail="Obrázok sa nepodarilo zakódovať.")
        return {
            "imageBase64": "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii"),
            "width": int(result.image.shape[1]),
            "height": int(result.image.shape[0]),
            "elapsedMs": round((time.perf_counter() - started) * 1000),
            **result.info(),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@lru_cache(maxsize=1)
def get_copy_descriptor():
    from launcher.copy_descriptor import CopyDescriptor

    config = get_config()
    return CopyDescriptor(device="cpu" if config.force_cpu else config.device)


@app.post("/api/v1/copy-descriptor")
async def copy_descriptor(images: list[UploadFile] = File(...)) -> dict:
    """Deskriptory SSCD na hľadanie upravených kópií (launcher/copy_descriptor.py).

    Poradie výstupu zodpovedá poradiu súborov `images`. Server ich porovnáva s fotografiami
    uložených upratovaní; bez váh odpovie 503 a server sa spolieha iba na dHash.
    """
    import time

    from launcher.copy_descriptor import DIM, MODEL_NAME

    if not images or len(images) > 16:
        raise HTTPException(status_code=422, detail="Očakáva sa 1 až 16 fotografií.")
    try:
        describer = get_copy_descriptor()
    except FileNotFoundError as exc:
        get_copy_descriptor.cache_clear()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    temp_dir = Path(tempfile.mkdtemp(prefix="ai-copydesc-"))
    try:
        started = time.perf_counter()
        descriptors = []
        for index, upload in enumerate(images):
            path = temp_dir / f"image{index}{_suffix_for_upload(upload)}"
            await _save_upload(upload, path)
            try:
                descriptors.append(describer.describe_file(path))
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Fotografia {index}: {exc}") from exc
        return {
            "model": MODEL_NAME,
            "dim": DIM,
            "descriptors": descriptors,
            "elapsedMs": round((time.perf_counter() - started) * 1000),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> None:
    import uvicorn

    config = get_config()
    uvicorn.run(
        "api.server:app",
        host=config.api_host,
        port=config.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
