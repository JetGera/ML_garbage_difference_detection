from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


VerdictKind = Literal["cleaned", "partially_cleaned", "not_cleaned"]


class PairAnalysisResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True, ser_json_by_alias=True)

    verdict: VerdictKind
    verdict_label: str = Field(alias="verdictLabel")
    score: int
    summary: str
    remaining_trash_objects: int | None = Field(default=None, alias="remainingTrashObjects")
    removed_trash_objects: int | None = Field(default=None, alias="removedTrashObjects")
    #: Podiel záberu „pred“, ktorý pokrýval odstránený odpad (0–1). Spolu s počtom
    #: odstránených objektov z neho backend počíta body podľa množstva (cleanupPoints.js).
    removed_area_ratio: float | None = Field(default=None, alias="removedAreaRatio")
    #: Odstránené kusy vážené typom (drobný 0,25, ostatné 1; api/litter_types.py). None, keď
    #: klasifikátor typu nie je k dispozícii — backend potom ráta s removedTrashObjects.
    removed_trash_weight: float | None = Field(default=None, alias="removedTrashWeight")
    reasons: list[str]
    preview_base64: str | None = Field(default=None, alias="previewBase64")
    method_id: str = Field(alias="methodId")
    pair_index: int = Field(alias="pairIndex")
    # Relevance gate output (first-line spam filter). relevant defaults to True
    # so existing consumers keep working when the gate is disabled.
    relevant: bool = Field(default=True)
    relevance_reason: str | None = Field(default=None, alias="relevanceReason")
    relevance_confidence: float | None = Field(default=None, alias="relevanceConfidence")
    # "off_topic" (CLIP) or "scene_mismatch" (SIFT) when relevant is False.
    rejection_code: str | None = Field(default=None, alias="rejectionCode")


class PrecheckIssueModel(BaseModel):
    code: str
    severity: str
    message: str


class PrecheckResponse(BaseModel):
    """Fast pre-flight verdict for a freshly taken "after" photo."""
    model_config = ConfigDict(populate_by_name=True, ser_json_by_alias=True)

    ok: bool
    retake_recommended: bool = Field(alias="retakeRecommended")
    message: str
    issues: list[PrecheckIssueModel] = Field(default_factory=list)
    metrics: dict = Field(default_factory=dict)
    elapsed_ms: float = Field(default=0.0, alias="elapsedMs")


class BeforeCheckResponse(BaseModel):
    """Verdict on a single "before" frame, produced while the user is still on site."""
    model_config = ConfigDict(populate_by_name=True, ser_json_by_alias=True)

    #: False means the evidence gate would later answer "not cleaned" for this frame.
    usable: bool
    message: str
    instance_count: int = Field(default=0, alias="instanceCount")
    confidence: float = 0.0
    area_ratio: float = Field(default=0.0, alias="areaRatio")
    elapsed_ms: float = Field(default=0.0, alias="elapsedMs")
    #: Scéna vo vonkajšom prostredí podľa CLIP (RelevanceGate); None = brána nie je dostupná.
    relevant: bool | None = None
    relevance_reason: str | None = Field(default=None, alias="relevanceReason")


class HealthResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True, ser_json_by_alias=True)

    ok: bool
    method_id: str = Field(alias="methodId")
    device: str
    relevance_enabled: bool = Field(default=False, alias="relevanceEnabled")
    relevance_available: bool = Field(default=False, alias="relevanceAvailable")
    scene_match_enabled: bool = Field(default=False, alias="sceneMatchEnabled")
    scene_match_available: bool = Field(default=False, alias="sceneMatchAvailable")
