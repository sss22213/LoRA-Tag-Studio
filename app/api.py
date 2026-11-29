"""REST API（/api）。所有端點都有 operation_id 與說明，可直接當作 LLM 的 OpenAPI 工具。"""
from __future__ import annotations

import base64
import binascii
import io
import mimetypes
import os
import zipfile
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from . import a1111, aitoolkit, civitai, exporter, finder, i18n, jobs, services, smb, storage
from .config import settings
from .i18n import t, tr
from .pipeline import quick_tag
from .profiles import (
    BASE_SETTINGS,
    PROFILES,
    caption_modes_view,
    guide_markdown,
    list_profiles,
    lora_types_view,
    profile_view,
)
from .tagging import cli, vlm
from .tagging.postprocess import PRUNE_GROUPS
from .tagging.wd14 import loaded_models, wd14_models_view

router = APIRouter(prefix="/api")

ProfileKey = Literal[tuple(PROFILES)]  # type: ignore[valid-type]
LoraType = Literal["character", "style", "concept"]
CaptionMode = Literal["tags", "natural", "hybrid", "trigger_only"]
VlmTagMode = Literal["off", "extra", "merge", "only"]


# ------------------------------------------------------------------ models
class ProjectCreate(BaseModel):
    name: str = Field(..., description="Project / dataset name")
    profile: ProfileKey = Field("illustrious", description="Target base model profile (see GET /api/profiles)")
    lora_type: LoraType = Field("character", description="What the LoRA should learn")
    trigger: str = Field("", description="Trigger word placed at the start of every caption")
    class_word: str = Field("", description="Optional class word, e.g. 1girl / woman / style")
    settings: dict[str, Any] | None = Field(None, description="Optional overrides of project settings")


class ProjectUpdate(BaseModel):
    name: str | None = None
    settings: dict[str, Any] | None = Field(None, description="Partial settings to merge (see GET /api/system → settings_schema)")
    reset_to_profile: bool = Field(False, description="If settings.profile changes, reset other settings to that profile's defaults")


class ImageUpdate(BaseModel):
    tags: list[str] | str | None = Field(None, description="Full ordered tag list (or comma separated string)")
    nl_caption: str | None = Field(None, description="Natural-language caption")
    has_blocks: bool | None = Field(None, description="Manually mark whether the image has white blocks (overrides "
                                                      "detection)")
    clear_blocks_override: bool = Field(False, description="Go back to the detection result")
    has_frame: bool | None = Field(None, description="Manually mark whether the image has a frame (borders / "
                                                     "letterbox bars around the picture; overrides detection)")
    clear_frame_override: bool = Field(False, description="Go back to the frame detection result")


class BlockScanRequest(BaseModel):
    force: bool = Field(False, description="Re-detect all images (default: only images not scanned yet)")


class IdList(BaseModel):
    ids: list[str]


class UpscaleRequest(BaseModel):
    ids: list[str] | None = Field(None, description="Images to upscale (default: every image whose short side is "
                                                     "below min_side and that was not upscaled yet)")
    min_side: int = Field(1024, ge=64, le=8192, description="Target short side in px: picks images when ids is "
                                                            "omitted (except scale=1), and scale=auto uses 4x only if "
                                                            "2x stays below it")
    style: Literal["art", "art_scan", "photo"] = Field("art", description="art = illustrations / anime, art_scan = "
                                                                          "scans (halftone, paper), photo = photos")
    noise: str | int = Field("auto", description="JPEG noise reduction: auto (level 1 for JPEG / lossy WebP, none "
                                                 "otherwise) | none | 0 | 1 | 2 | 3")
    scale: str | int = Field("auto", description="auto (2x, 4x when 2x stays below min_side) | 2 | 4 | 1 = noise "
                                                 "reduction only, size unchanged (without ids: JPEG / lossy WebP "
                                                 "images of any size that were not processed yet)")


FinderModel = Literal["default", "large"]
FinderRole = Literal["ref", "neg", "pool"]


class FinderCreate(BaseModel):
    name: str = Field("", description="Name of the search, e.g. the character")
    model: FinderModel = Field("default", description="CCIP model: default (150 MB) | large (384 MB, slightly more "
                                                      "accurate, about 1 GB more VRAM)")


class FinderTagFilter(BaseModel):
    include: list[str] = Field([], description="A CCIP match must have all of these WD14 tags (spaces or underscores)")
    exclude: list[str] = Field([], description="A CCIP match must have none of these tags, e.g. multiple_girls")


class FinderUpdate(BaseModel):
    name: str | None = None
    model: FinderModel | None = Field(None, description="Changing the model resets the threshold to its default")
    threshold: float | None = Field(None, ge=0, le=2, description="Max difference to count as the same character")
    reset_threshold: bool = Field(False, description="Go back to the model's default threshold")
    tag_filter: FinderTagFilter | None = Field(None, description="Filter the CCIP matches by WD14 tags (needs tags "
                                                                 "from POST /run with tags=true). While a filter is "
                                                                 "set, images without tags do not match. It also applies "
                                                                 "to manual = 1 (include); only manual = 2 (keep) and "
                                                                 "-1 (exclude) ignore it")
    people_mode: Literal["off", "crop", "mask"] | None = Field(
        None, description="Images with several people: crop = cut out the target character, mask = cover the others "
                          "with white blocks, off = leave them as they are. Processed images use the tags of the "
                          "processed image for tag_filter, and downloads / project imports get the processed image "
                          "(PNG). Run POST /finder/{sid}/people (or /run) to process the targets.")
    people_min_side: int | None = Field(None, ge=0, le=2048, description="Crops whose short side is below this (px) "
                                                                          "are skipped (status small); default 384")
    people_recover: float | None = Field(
        None, ge=0, le=1, description="Also compare each person in images whose difference is within threshold + "
                                      "this (needs people_mode); a person within the threshold makes the image a "
                                      "target (recovered). 0 = off")


class FinderServerImport(BaseModel):
    role: FinderRole = Field(..., description="ref = target character, neg = similar characters to exclude, "
                                              "pool = images to search")
    path: str = Field("", description="Sub folder inside the server import directory (see GET /api/import-dirs)")
    recursive: bool = True


class FinderProjectImport(BaseModel):
    role: FinderRole
    project_id: str
    ids: list[str] | None = Field(None, description="Project image ids (default: all images of the project)")


class FinderSelection(BaseModel):
    ids: list[str] | None = Field(None, description="Images to use (default: the images that currently match)")


class FinderManual(BaseModel):
    ids: list[str]
    action: Literal["include", "exclude", "keep", "clear"] = Field(
        ..., description="include = it is the target (the model missed it; the tag filter still applies), exclude = "
                         "it is not (the model picked it by mistake), keep = keep it even though the tag filter drops "
                         "it (wrong WD14 tags), clear = back to the score")


class FinderRun(BaseModel):
    free_vram: bool = Field(False, description="Before running, unload WD14 / waifu2x and put the VLM (vLLM) to "
                                               "sleep so CCIP has room")
    tags: bool = Field(False, description="Also tag the pool with WD14 (for the tag filter); only missing tags are "
                                          "computed")


class FinderHash(BaseModel):
    role: FinderRole = "pool"


class FinderToProject(FinderSelection):
    project_id: str | None = Field(None, description="Existing project to import into")
    new_project: ProjectCreate | None = Field(None, description="Or create a new project with these settings")
    allow_duplicates: bool = Field(False, description="Also import images that are byte-identical to one already in "
                                                      "the project, as an extra copy. Default false: skip them. To "
                                                      "choose per image, run /to-project/check first and leave the "
                                                      "unwanted ids out")


class FinderImportCheck(FinderSelection):
    project_id: str | None = Field(None, description="Target project; omit for a new project (then only similar "
                                                     "images within the selection are checked)")
    threshold: float = Field(finder.DUP_DEFAULT, gt=0, le=finder.DUP_MAX,
                             description="Similarity threshold for the similar groups, as in GET /duplicates")


class SmbConnectionIn(BaseModel):
    name: str = Field("", description="Display name (default: host/share)")
    host: str = Field(..., description="Server name or IP, e.g. 192.168.1.20 or nas.local (\\\\nas\\share is "
                                       "split automatically)")
    share: str = Field("", description="Share name")
    username: str = ""
    password: str = Field("", description="Stored on the server; never returned by the API")
    domain: str = ""
    port: int = Field(445, ge=1, le=65535)


class SmbConnectionPatch(BaseModel):
    name: str | None = None
    host: str | None = None
    share: str | None = None
    username: str | None = None
    password: str | None = Field(None, description="Empty or omitted = keep the stored password")
    domain: str | None = None
    port: int | None = Field(None, ge=1, le=65535)


class SmbTest(SmbConnectionIn):
    id: str | None = Field(None, description="Existing connection: an empty password uses the stored one")


class SmbItem(BaseModel):
    conn_id: str = Field(..., description="SMB connection id")
    path: str = Field("", description="Path inside the share ('' = the share's root)")
    dir: bool = Field(True, description="true = a folder (its images are imported), false = one image")


class SmbImport(BaseModel):
    items: list[SmbItem] = Field(..., min_length=1, description="Folders and images to import; they may come from "
                                                                "different connections")
    recursive: bool = Field(True, description="Include the sub folders of the selected folders")
    target: Literal["project", "finder"] = Field(..., description="project = download the images into a project; "
                                                                   "finder = reference them in a character search")
    project_id: str | None = None
    session_id: str | None = Field(None, description="Character search id (target=finder)")
    role: FinderRole = "pool"


class UpscaleRestoreRequest(BaseModel):
    ids: list[str] | None = Field(None, description="Images to restore (default: all upscaled images)")


class UrlImport(BaseModel):
    urls: list[str] = Field(..., description="http(s) image URLs to download into the project")


class ServerImport(BaseModel):
    path: str = Field("", description="Sub folder inside the server import directory (see GET /api/import-dirs)")
    recursive: bool = True


class TagRequest(BaseModel):
    ids: list[str] | None = Field(None, description="Image ids to tag; omit for all images")
    only_untagged: bool = Field(False, description="Only tag images that are pending or failed")


class AiTagRequest(BaseModel):
    engine: Literal["claude", "codex"] = Field(..., description="Logged-in CLI to use (the user's subscription): "
                                                                 "claude = Claude Code, codex = OpenAI Codex")
    model: str = Field("", description="Model of that CLI (GET /api/system → cli.<engine>.models); empty = default")
    content: Literal["both", "tags", "caption"] = Field("both", description="What to generate; with tags or caption "
                                                                            "the other one is left as it is")
    tag_mode: Literal["only", "merge"] = Field("only", description="only = all tags come from the model (WD14 only "
                                                                   "gives the rating); merge = together with WD14's")
    ids: list[str] | None = Field(None, description="Image ids; omit for all images")
    only_untagged: bool = Field(False, description="Only images that are pending or failed")


class RefineRequest(BaseModel):
    engine: Literal["claude", "codex"] = Field(..., description="Logged-in CLI to use (the user's subscription): "
                                                                 "claude = Claude Code, codex = OpenAI Codex")
    model: str = Field("", description="Model of that CLI (GET /api/system → cli.<engine>.models); empty = default")
    ids: list[str] | None = Field(None, description="Image ids; omit for every tagged image in the project")
    target: Literal["both", "tags", "caption"] = Field("both", description="What to correct: tags, the natural "
                                                                         "language caption, or both")
    instructions: str = Field("", max_length=2000, description="Extra instructions, e.g. 'the character is not sinon'")


class BulkRequest(BaseModel):
    action: Literal["add", "remove", "replace", "reapply", "filter", "clear_nl", "undo_refine"]
    ids: list[str] | None = Field(None, description="Image ids; omit for all images in the project")
    tags: list[str] | str | None = Field(None, description="Tags for add/remove (remove supports * wildcards)")
    find: str = Field("", description="Tag to find (replace action)")
    replace: str = Field("", description="Replacement tag(s), comma separated (replace action)")
    position: Literal["front", "back"] = "back"


class CivitaiTrainRequest(BaseModel):
    """Fields differ per training type: GET /api/civitai lists each type's `fields` and `defaults`.
    Omitted (null) numbers use Civitai's defaults; type-specific fields sent to a type without them are rejected."""
    training_type: str | None = Field(None, description="Civitai training type id from GET /api/civitai (e.g. sdxl, anima, "
                                                        "flux1-dev, flux2klein-4b, qwen, wan-2.2). Empty = default for "
                                                        "the project's base model")
    base_model: str = Field("", description="sd1 / sdxl / anima only. Base checkpoint to train on: an AIR, a Civitai model "
                                            "version ID or a civitai.com URL with modelVersionId. Empty = default for "
                                            "the project's base model")
    steps: int | None = Field(None, ge=1, le=10000, description="Total training steps (main driver of the Buzz price)")
    epochs: int | None = Field(None, ge=1, le=20, description="Saved checkpoints (each adds a per-epoch fee)")
    batch_size: int | None = Field(None, ge=1, le=4, description="Clamped to the type's max_batch (1, 2 or 4)")
    lr: float | None = Field(None, gt=0, le=1)
    lr_scheduler: Literal[civitai.LR_SCHEDULERS] | None = None  # type: ignore[valid-type]
    optimizer: Literal[civitai.OPTIMIZERS] | None = None  # type: ignore[valid-type]
    network_dim: int | None = Field(None, ge=1, le=256)
    network_alpha: int | None = Field(None, ge=1, le=256)
    noise_offset: float | None = Field(None, ge=0, le=1)
    flip_augmentation: bool | None = Field(None, description="Random horizontal flips")
    shuffle_tokens: bool | None = Field(None, description="Shuffle caption tags (default: from the caption structure)")
    keep_tokens: int | None = Field(None, ge=0, le=10, description="Tags kept at the front when shuffling")
    trigger_word: str | None = Field(None, description="Types with trigger_word only (sd1, sdxl, flux1, flux2klein, "
                                                       "chroma, zimage*). Default: the project's trigger")
    min_snr_gamma: int | None = Field(None, ge=0, le=20, description="sd1 / sdxl only")
    train_text_encoder: bool | None = Field(None, description="sd1 / sdxl only")
    text_encoder_lr: float | None = Field(None, gt=0, le=1, description="sd1 / sdxl only; used when train_text_encoder")
    continue_from: str = Field("", description="Continue training a LoRA of the same type: AIR, model version ID or "
                                               "civitai.com URL. Empty = start from the base model")
    priority: Literal[civitai.PRIORITIES] = Field(civitai.DEFAULT_PRIORITY, description=(  # type: ignore[valid-type]
        "Queue priority. normal = the civitai.com trainer's High Priority switch; low = switch off (Civitai's default "
        "when omitted); high = API only, effect depends on the account tier. The estimate shows the price"))
    force_upload: bool = Field(False, description="Re-upload every image even if it was uploaded before (each one goes "
                                                  "through Civitai moderation again). Not needed after editing tags: "
                                                  "captions are sent with every training request")
    max_side: int = Field(2048, ge=512, le=4096, description="Images are uploaded as JPEG, downscaled to this long side")
    only_done: bool = Field(True, description="Only upload images whose tagging is finished")
    allow_mature: bool | None = Field(None, description="Allow mature content (default: on when the dataset has NSFW ratings)")
    sample_prompts: list[str] | None = Field(None, max_length=5, description="Preview prompts (default: dataset captions)")
    sample_negative: str | None = Field(None, description="Negative prompt for previews (default: the base model's; "
                                                          "empty string = none)")
    sample_cfg: float | None = Field(None, ge=0, le=30, description="CFG scale for previews (default: Civitai's)")
    sample_strength: float | None = Field(None, ge=0, le=2, description="LoRA strength in previews (default 1.0)")


class ExportRequest(BaseModel):
    format: Literal["civitai", "kohya", "jsonl"] = "civitai"
    image_format: Literal["original", "png", "jpg", "webp"] = "original"
    max_side: int = Field(0, ge=0, description="Downscale so the longest side <= this (0 = keep)")
    repeats: int = Field(10, ge=1, description="kohya folder repeats")
    naming: Literal["original", "sequential"] = "original"
    only_done: bool = False


class QuickTagJSON(BaseModel):
    image_url: str | None = Field(None, description="http(s) URL of the image")
    image_base64: str | None = Field(None, description="Base64 encoded image (data URL prefix allowed)")
    profile: ProfileKey = "illustrious"
    lora_type: LoraType = "character"
    trigger: str = ""
    caption_mode: CaptionMode | None = None
    use_vlm: bool | None = None
    vlm_nsfw: bool | None = None
    vlm_tags: VlmTagMode | None = Field(
        None, description="Danbooru tags from the VLM (JoyCaption): off | extra (add character/copyright/artist) | "
                          "merge (WD14 + all VLM tags) | only (VLM tags only)")
    general_threshold: float | None = Field(None, ge=0, le=1)
    character_threshold: float | None = Field(None, ge=0, le=1)
    max_tags: int | None = Field(None, ge=0)
    blacklist: str | None = None


# ------------------------------------------------------------------ system
@router.get("/health", operation_id="health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


@router.get("/i18n", operation_id="list_languages", summary="Available UI / content languages")
def languages() -> dict[str, Any]:
    return {"default": i18n.default_lang(), "current": i18n.get_lang(), "languages": list(i18n.available().values())}


@router.get("/i18n/{lang}", operation_id="get_ui_translations", include_in_schema=False)
def ui_translations(lang: str) -> dict[str, Any]:
    code = i18n.normalize(lang)
    if code is None:
        raise HTTPException(404, t("msg.unknown_language", code=lang))
    return i18n.ui_catalog(code)


@router.get("/system", operation_id="get_system_info", summary="Tagger / VLM status and all option lists")
def system_info() -> dict[str, Any]:
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        providers = []
    return {
        "wd14": {"default_model": settings.wd14_default_model, "models": wd14_models_view(), "loaded": loaded_models(),
                 "available_providers": providers, "device": settings.ort_device},
        "vlm": vlm.status(),
        "cli": cli.status(),
        "civitai": civitai.info(),
        "a1111": {"configured": a1111.configured(), "subfolder": settings.a1111_lora_subfolder},
        "lora_types": lora_types_view(),
        "caption_modes": caption_modes_view(),
        "prune_groups": {k: tr(f"prune_groups.{k}", default=k) for k in PRUNE_GROUPS},
        "export_formats": exporter.export_formats_view(),
        "bulk_actions": services.bulk_actions_view(),
        "upscale": services.upscale_options(),
        "finder": {"models": {k: {"name": v, "threshold": finder.default_threshold(k)} for k, v in finder.MODELS.items()}},
        "settings_schema": BASE_SETTINGS,
        "nsfw_common": tr("nsfw_common", default=""),
        "lang": i18n.get_lang(),
        "auth": bool(settings.api_key),
    }


class GpuActionRequest(BaseModel):
    model: str | None = Field(None, description="load_wd14 only: WD14 model repo (default: the server default)")


class GpuSettings(BaseModel):
    vlm_sleep_level: Literal[1, 2] | None = Field(
        None, description="How sleep_vlm puts vLLM to sleep. 1 = weights move to system RAM (wakes in seconds); "
                          "2 = weights are dropped, freeing the system RAM too (waking reloads them from disk, "
                          "slower). Applies from the next sleep; a sleeping vLLM wakes the way it was put to sleep")


@router.get("/gpu", operation_id="get_gpu_status",
            summary="VRAM: loaded WD14 / waifu2x models, whether the VLM (vLLM) is sleeping and its sleep level "
                    "(sleep_level = setting, slept_level = level of the current sleep), GPU memory use")
def gpu_status() -> dict[str, Any]:
    return services.gpu_status()


@router.patch("/gpu", operation_id="update_vram_settings", summary="Change VRAM settings: vlm_sleep_level (1 or 2)")
def gpu_settings(body: GpuSettings) -> dict[str, Any]:
    return services.gpu_settings(body.vlm_sleep_level)


@router.post("/gpu/{action}", operation_id="manage_vram",
             summary="Free or load VRAM: release_wd14 | load_wd14 | sleep_vlm | wake_vlm | release_waifu2x | "
                     "release_ccip | unload_forge",
             description="release_wd14 unloads the WD14 models (reloaded automatically on the next tagging). "
                         "release_waifu2x unloads the upscaling models (also done automatically after each "
                         "upscaling job). "
                         "sleep_vlm puts vLLM (JoyCaption) to sleep at vlm_sleep_level (PATCH /gpu): level 1 moves "
                         "the weights to system RAM, level 2 drops them; either way the VRAM is freed and it wakes "
                         "automatically before the next VLM call. Releasing is refused while a "
                         "tagging or upscaling job is queued or running. vLLM must run with --enable-sleep-mode and "
                         "VLLM_SERVER_DEV_MODE=1 (the bundled joycaption service does). "
                         "unload_forge moves the checkpoint of A1111 / Forge out of VRAM (for local training); it "
                         "loads again on the next generation.")
def gpu_action(action: str, body: GpuActionRequest | None = None) -> dict[str, Any]:
    return services.gpu_action(action, body.model if body else None)


@router.get("/profiles", operation_id="list_profiles", summary="List base-model tagging profiles")
def get_profiles() -> list[dict[str, Any]]:
    return list_profiles()


@router.get("/profiles/{key}", operation_id="get_profile", summary="Profile details: guide, defaults, rating map")
def get_profile_detail(key: str) -> dict[str, Any]:
    if key not in PROFILES:
        raise HTTPException(404, t("msg.unknown_profile", profile=key, available=", ".join(PROFILES)))
    return profile_view(key)


@router.get("/profiles/{key}/guide.md", operation_id="get_profile_guide_markdown", response_class=PlainTextResponse,
            summary="Tagging guide for a base model as Markdown")
def get_profile_guide(key: str) -> str:
    if key not in PROFILES:
        raise HTTPException(404, t("msg.unknown_profile", profile=key, available=", ".join(PROFILES)))
    return guide_markdown(key)


# ------------------------------------------------------------------ projects
@router.get("/projects", operation_id="list_projects")
def list_projects() -> list[dict[str, Any]]:
    from . import db

    return [services.project_out(p) for p in db.list_projects()]


_PROJECT_FIELDS = ("profile", "lora_type", "trigger", "class_word")


def _create_project(body: ProjectCreate) -> dict[str, Any]:
    """settings 裡和欄位同名的鍵（trigger、profile…）不能再當成關鍵字參數傳（會變成 500）：
    有填欄位時用欄位的值，沒填時才用 settings 裡的。"""
    extra = dict(body.settings or {})
    extra.pop("name", None)
    named = {k: extra.pop(k) for k in _PROJECT_FIELDS if k in extra}
    args = {k: named[k] if k not in body.model_fields_set and isinstance(named.get(k), str) else getattr(body, k)
            for k in _PROJECT_FIELDS}
    return services.create_project(body.name, **args, **extra)


@router.post("/projects", operation_id="create_project", status_code=201)
def create_project(body: ProjectCreate) -> dict[str, Any]:
    return _create_project(body)


@router.get("/projects/{pid}", operation_id="get_project")
def get_project(pid: str) -> dict[str, Any]:
    return services.project_out(services.require_project(pid))


@router.patch("/projects/{pid}", operation_id="update_project")
def update_project(pid: str, body: ProjectUpdate) -> dict[str, Any]:
    return services.update_project(pid, body.name, body.settings, body.reset_to_profile)


@router.delete("/projects/{pid}", operation_id="delete_project")
def delete_project(pid: str) -> dict[str, Any]:
    services.delete_project(pid)
    return {"deleted": pid}


# ------------------------------------------------------------------ images
def _check_upload_size(files: list[UploadFile]) -> None:
    """MAX_UPLOAD_MB：單一檔案（含 zip）的大小上限，一次上傳幾個檔案都可以（0 = 不限制）。"""
    limit = settings.max_upload_mb * 1024 * 1024
    if limit <= 0:
        return
    for f in files:
        if (f.size or 0) > limit:
            raise HTTPException(413, t("msg.upload_too_large", name=f.filename or "", mb=settings.max_upload_mb))


def _upload_entry(name: str, f: UploadFile) -> storage.Entry:
    """上傳的檔案等到儲存時才從暫存檔讀出來，不必一次把整批圖片讀進記憶體。"""
    def read() -> bytes:
        f.file.seek(0)
        return f.file.read()
    return name, read


@router.get("/projects/{pid}/images", operation_id="list_images",
            summary="List images with tags, natural caption and the final training caption")
def list_images(pid: str, status: str | None = Query(None, description="pending/queued/processing/done/error"),
                search: str | None = Query(None, description="Comma separated tags / text; * wildcard")) -> list[dict[str, Any]]:
    return services.list_images(pid, status, search)


@router.post("/projects/{pid}/upload", operation_id="upload_images",
             summary="Upload images / folders / zip files. Same-name .txt files are imported as existing captions")
async def upload(pid: str, files: list[UploadFile] = File(...),
                 paths: list[str] | None = Form(None, description="Relative paths (same order as files)")) -> dict[str, Any]:
    project = services.require_project(pid)
    _check_upload_size(files)
    trigger = project["settings"].get("trigger", "")
    entries: list[storage.Entry] = []
    zips: list[UploadFile] = []
    for i, f in enumerate(files):
        name = (paths[i] if paths and i < len(paths) and paths[i] else f.filename) or f"file_{i}"
        if name.lower().endswith(".zip"):
            zips.append(f)  # zip 直接從暫存檔讀取，不整包載入記憶體
        else:
            entries.append(_upload_entry(name, f))

    def work() -> dict[str, Any]:
        result = storage.import_entries(pid, entries, trigger=trigger)
        for z in zips:
            try:
                r = storage.import_zip(pid, z.file, trigger=trigger)
            except zipfile.BadZipFile:
                result["skipped"].append({"file": z.filename, "reason": t("msg.zip_corrupt")})
                continue
            result["added"] += r["added"]
            result["added_ids"] += r["added_ids"]
            result["skipped"] += r["skipped"]
        return result

    return await run_in_threadpool(work)


@router.post("/projects/{pid}/import-urls", operation_id="import_image_urls", summary="Download images from URLs")
def import_urls(pid: str, body: UrlImport) -> dict[str, Any]:
    return services.import_urls(pid, body.urls)


@router.get("/import-dirs", operation_id="list_server_import_dirs",
            summary="Folders available in the server import directory (mounted ./import)")
def import_dirs() -> list[dict[str, Any]]:
    return storage.list_import_dirs()


@router.post("/projects/{pid}/import-server", operation_id="import_server_folder",
             summary="Import a folder from the server import directory")
def import_server(pid: str, body: ServerImport) -> dict[str, Any]:
    project = services.require_project(pid)
    try:
        entries = storage.server_dir_entries(body.path, body.recursive)
        return storage.import_entries(pid, entries, trigger=project["settings"].get("trigger", ""))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/images/{iid}/file", operation_id="get_image_file", include_in_schema=False)
def image_file(iid: str) -> FileResponse:
    img = services.require_image(iid)
    return FileResponse(storage.image_path(img), headers={"Cache-Control": "private, max-age=86400"})


@router.get("/images/{iid}/thumb", operation_id="get_image_thumb", include_in_schema=False)
def image_thumb(iid: str) -> FileResponse:
    img = services.require_image(iid)
    path = storage.thumb_path(img)
    return FileResponse(path if path.exists() else storage.image_path(img),
                        headers={"Cache-Control": "private, max-age=604800"})


@router.get("/images/{iid}/cropped", operation_id="get_image_cropped", include_in_schema=False)
def image_cropped(iid: str, size: int = Query(0, ge=0, le=4096)) -> Response:
    """裁掉邊框後的圖（和匯出 / 訓練用的相同）；size > 0 時縮小成 WebP（審查用的縮圖）。"""
    img = services.require_image(iid)
    try:
        data, ext = exporter.convert_image(img, "webp" if size else "original", size, crop=True)
    except OSError as e:
        raise HTTPException(404, t("msg.cannot_read_image", error=e)) from e
    media = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}.get(ext, "application/octet-stream")
    return Response(data, media_type=media, headers={"Cache-Control": "private, max-age=86400"})


@router.patch("/projects/{pid}/images/{iid}", operation_id="update_image_caption",
              summary="Replace an image's tags and/or natural-language caption")
def update_image(pid: str, iid: str, body: ImageUpdate) -> dict[str, Any]:
    return services.update_image(pid, iid, body.tags, body.nl_caption, body.has_blocks, body.clear_blocks_override,
                                 body.has_frame, body.clear_frame_override)


@router.post("/projects/{pid}/blocks/scan", operation_id="detect_white_blocks",
             summary="Detect white blocks (rectangles used to cover other people) in the project's images. Images with "
                     "blocks get the project's block_tag at the end of the caption when block_tag_auto is on")
def scan_blocks(pid: str, body: BlockScanRequest) -> dict[str, Any]:
    return services.scan_blocks(pid, body.force)


@router.post("/projects/{pid}/frames/scan", operation_id="detect_frames",
             summary="Detect frames around the picture (letterbox / pillarbox bars or borders of any color, also "
                     "when a character overlaps them) in the project's images. Images with a frame get the "
                     "project's frame_tag at the end of the caption when frame_tag_auto is on; with frame_crop on, "
                     "the frame is cropped off in exports and training instead",
             description="Returns per scan {scanned, total, with_frame, ids, unscanned}; each image's frame = "
                         "{sides: {top|bottom|left|right: thickness 0–1}, colors: {side: '#rrggbb'}, card, "
                         "crop: {side: fraction cropped off}, v, override}. Images checked by an older version are "
                         "re-checked by a scan without force. White bars that are white blocks (covering other "
                         "people) are left to detect_white_blocks.")
def scan_frames(pid: str, body: BlockScanRequest) -> dict[str, Any]:
    return services.scan_frames(pid, body.force)


@router.post("/projects/{pid}/images/delete", operation_id="delete_images")
def delete_images(pid: str, body: IdList) -> dict[str, Any]:
    return {"deleted": services.delete_images(pid, body.ids)}


# ------------------------------------------------------------------ tagging
@router.post("/projects/{pid}/tag", operation_id="start_tagging",
             summary="Start a background tagging job (WD14 + optional VLM). Poll GET /api/jobs/{job_id}")
def tag(pid: str, body: TagRequest | None = None) -> dict[str, Any]:
    body = body or TagRequest()
    return services.start_tagging(pid, body.ids, body.only_untagged)


@router.post("/projects/{pid}/ai-tag", operation_id="tag_with_claude_or_codex",
             summary="Tag images directly with the logged-in Claude Code or Codex CLI (background job)",
             description="Generates Danbooru tags and / or the natural-language caption. The choice is saved in the "
                         "project settings (vlm_engine, vlm_cli_model, vlm_tags, use_vlm), so images added later use "
                         "the same engine. Existing tags and captions that get replaced are kept and can be restored "
                         "with POST /bulk action=undo_refine. Uses the user's subscription. Poll GET /api/jobs/{job_id}")
def ai_tag(pid: str, body: AiTagRequest) -> dict[str, Any]:
    return services.start_ai_tagging(pid, body.engine, body.model, body.content, body.tag_mode, body.ids,
                                     body.only_untagged)


@router.post("/projects/{pid}/refine", operation_id="refine_captions",
             summary="Correct the tags / captions with the logged-in Claude Code or Codex CLI (background job)",
             description="The model looks at each image with its current tags and caption, removes wrong tags (not "
                         "visible, contradicting, another character), adds clearly visible missing ones and fixes the "
                         "caption. The result goes through the project's prune groups, blacklist, trigger and max_tags, "
                         "so removed traits are not added back. The previous tags / caption are kept and can be "
                         "restored with POST /bulk action=undo_refine. Uses the user's subscription; about 5-10 s per "
                         "image. Poll GET /api/jobs/{job_id}")
def refine_captions(pid: str, body: RefineRequest) -> dict[str, Any]:
    return services.start_refine(pid, body.engine, body.ids, body.model, body.target, body.instructions)


@router.post("/projects/{pid}/upscale", operation_id="upscale_images",
             summary="Upscale low-resolution images, or only remove JPEG noise (scale=1), with waifu2x "
                     "(background job, poll GET /api/jobs/{id})",
             description="Uses nunif's swin_unet waifu2x ONNX models (downloaded on first use, ~17–19 MB each) on "
                         "the same GPU / CPU as WD14. Results are saved as PNG; the original is backed up and can be "
                         "restored with POST /upscale/restore. Re-upscaling always starts from the original. Tags "
                         "do not need to be redone; white blocks are re-detected (manual marks are kept), frames are kept.")
def upscale(pid: str, body: UpscaleRequest | None = None) -> dict[str, Any]:
    b = body or UpscaleRequest()
    return services.start_upscale(pid, ids=b.ids, min_side=b.min_side, style=b.style, noise=b.noise, scale=b.scale)


@router.post("/projects/{pid}/upscale/restore", operation_id="restore_upscaled_images",
             summary="Put the original (pre-upscale) images back")
def upscale_restore(pid: str, body: UpscaleRestoreRequest | None = None) -> dict[str, Any]:
    return services.restore_upscaled(pid, ids=body.ids if body else None)


# ------------------------------------------------------------------ 角色篩選（CCIP）
@router.get("/finder", operation_id="list_character_searches", summary="Character searches (CCIP), newest first")
def finder_list() -> list[dict[str, Any]]:
    return finder.list_sessions()


@router.post("/finder", operation_id="create_character_search", status_code=201,
             summary="Create a character search: pick images of one character out of a pile of images",
             description="Separate from projects. Add reference images of the target character (role=ref), optional "
                         "images of similar characters to exclude (role=neg) and the images to search (role=pool), then "
                         "POST /run. Uses deepghs CCIP (OpenRAIL), downloaded from Hugging Face on first use.")
def finder_create(body: FinderCreate) -> dict[str, Any]:
    return finder.create_session(body.name, body.model)


@router.get("/finder/{sid}", operation_id="get_character_search",
            summary="Search settings and all its images with scores (score = median CCIP difference to the "
                    "references; a pool image matches when manual = 2, or it is the target (manual = 1, or manual is "
                    "not -1 and score <= threshold and score < neg_score, or recovered by people_recover) and it "
                    "passes tag_filter)")
def finder_get(sid: str) -> dict[str, Any]:
    return finder.session_out(finder.require_session(sid), with_images=True)


@router.patch("/finder/{sid}", operation_id="update_character_search",
              summary="Rename, change the model, threshold or tag filter; images are included only when the model "
                      "changed")
def finder_update(sid: str, body: FinderUpdate) -> dict[str, Any]:
    return finder.update_session(sid, body.name, body.model, body.threshold, body.reset_threshold,
                                 body.tag_filter.model_dump() if body.tag_filter else None, body.people_mode,
                                 body.people_min_side, body.people_recover)


@router.delete("/finder/{sid}", operation_id="delete_character_search",
               summary="Delete the search and its stored images (server import folders are never touched)")
def finder_delete(sid: str) -> dict[str, Any]:
    finder.delete_session(sid)
    return {"deleted": sid}


@router.post("/finder/{sid}/upload", operation_id="upload_character_search_images",
             summary="Upload images / folders / zip files to the references (ref), exclusions (neg) or pool")
async def finder_upload(sid: str, role: FinderRole = Query(...), files: list[UploadFile] = File(...),
                        paths: list[str] | None = Form(None, description="Relative paths (same order as files)")
                        ) -> dict[str, Any]:
    finder.require_session(sid)
    _check_upload_size(files)
    entries, zips = [], []
    for i, f in enumerate(files):
        name = (paths[i] if paths and i < len(paths) and paths[i] else f.filename) or f"file_{i}"
        if name.lower().endswith(".zip"):
            zips.append((name, f.file))
        else:
            entries.append(_upload_entry(name, f))
    return await run_in_threadpool(finder.add_uploads, sid, role, entries, zips)


@router.post("/finder/{sid}/import-server", operation_id="import_server_folder_to_character_search",
             summary="Add a server import folder (files are referenced, not copied)")
def finder_import_server(sid: str, body: FinderServerImport) -> dict[str, Any]:
    return finder.add_server_folder(sid, body.role, body.path, body.recursive)


@router.post("/finder/{sid}/import-project", operation_id="import_project_to_character_search",
             summary="Add images of a project")
def finder_import_project(sid: str, body: FinderProjectImport) -> dict[str, Any]:
    return finder.add_from_project(sid, body.role, body.project_id, body.ids)


class FinderCopyPool(BaseModel):
    source_id: str = Field(..., description="Character search whose images to search (pool) are added to this one")


@router.post("/finder/{sid}/import-finder", operation_id="copy_character_search_pool",
             summary="Reuse the images to search (pool) of another character search",
             description="For searching another character in the same images. CCIP features (when both searches use "
                         "the same model), WD14 tags and duplicate fingerprints come along, so only the references "
                         "need processing; scores, group-shot results and manual marks depend on the references and "
                         "are not copied. SMB / server-folder images keep their path, uploaded images and thumbnails "
                         "are hard-linked. Images already in this search are skipped (duplicates). Returns added, "
                         "duplicates and reused (images whose features can be used as they are).")
def finder_import_finder(sid: str, body: FinderCopyPool) -> dict[str, Any]:
    return finder.add_from_finder(sid, body.source_id)


@router.post("/finder/{sid}/images/delete", operation_id="remove_character_search_images")
def finder_remove(sid: str, body: IdList) -> dict[str, Any]:
    return {"removed": finder.remove_images(sid, body.ids)}


@router.post("/finder/{sid}/clear", operation_id="clear_character_search_role",
             summary="Remove every image of one role")
def finder_clear(sid: str, role: FinderRole = Query(...)) -> dict[str, Any]:
    return {"removed": finder.remove_images(sid, role=role)}


@router.post("/finder/{sid}/manual", operation_id="mark_character_search_images",
             summary="Manually mark pool images as the target or not; kept when the threshold changes or on re-runs")
def finder_manual(sid: str, body: FinderManual) -> dict[str, Any]:
    return {"updated": finder.set_manual(sid, body.ids, body.action)}


@router.post("/finder/{sid}/run", operation_id="run_character_search",
             summary="Compute missing CCIP features and score the pool (background job, poll GET /api/jobs/{id})")
def finder_run(sid: str, body: FinderRun | None = None) -> dict[str, Any]:
    return finder.start(sid, free_vram=bool(body and body.free_vram), tags=bool(body and body.tags))


@router.post("/finder/{sid}/hash", operation_id="fingerprint_character_search_images",
             summary="Read images that have no duplicate fingerprint yet (background job; returns job = null when "
                     "every image already has one)")
def finder_hash(sid: str, body: FinderHash | None = None) -> dict[str, Any]:
    return {"job": finder.start_hash(sid, body.role if body else "pool")}


@router.post("/finder/{sid}/people", operation_id="process_character_search_group_shots",
             summary="Find the people in target images with several people and crop / mask them according to "
                     "people_mode (background job; returns job = null when everything is processed)",
             description="Each person is compared with the references (CCIP); the most similar one within the "
                         "threshold is the target. Images where heads overlap, the crop would be too small, or the "
                         "target is unclear are skipped and stay as they are; for tag_filter they get the tag "
                         "people_overlap / people_small / people_no_target / people_ambiguous. With people_recover, "
                         "non-matching images within threshold + people_recover are checked too, and those with a "
                         "person within the threshold become targets (tag people_recovered). GET /finder/{sid} "
                         "returns per image people = {n, d: [[difference, exclusion difference] per person], crop, "
                         "mask, side (crop short side)} and people_tags = {mode: tags}.")
def finder_people(sid: str) -> dict[str, Any]:
    return {"job": finder.start_people(sid)}


@router.get("/finder/{sid}/duplicates", operation_id="find_character_search_duplicates",
            summary="Groups of nearly identical images; the first id of each group is the suggested one to keep",
            description="threshold: average difference of 32×32 thumbnails (0–255). ≤ 2 = practically identical "
                        "(size, compression, subtitles); 3–6 = the same shot, mouth or blinking differs; 7–11 = "
                        "expressions and gestures differ too; higher also groups camera moves. scope = matches only "
                        "looks at the current results (exclude the others with POST /finder/{sid}/manual); all = the "
                        "whole set (remove the others with POST /finder/{sid}/images/delete). missing > 0 means some "
                        "images need POST /hash first.")
def finder_duplicates(sid: str, role: FinderRole = Query("pool"),
                      threshold: float = Query(finder.DUP_DEFAULT, gt=0, le=finder.DUP_MAX),
                      scope: Literal["all", "matches"] = Query("all")) -> dict[str, Any]:
    return finder.duplicates(sid, role, threshold, scope)


@router.post("/finder/{sid}/download", operation_id="download_character_search_results",
             summary="Zip the selected images (default: the current matches) → download_url")
def finder_download(sid: str, body: FinderSelection | None = None) -> dict[str, Any]:
    path, count = finder.download(sid, body.ids if body else None)
    return {"download_url": services.absolute_url(f"/api/exports/{path.name}"), "file": path.name, "count": count}


@router.post("/finder/{sid}/to-project/check", operation_id="check_character_search_import_duplicates",
             summary="Before importing: which selected images are already in the project, and which are similar",
             description="existing = selected images byte-identical to an image already in project_id (skipped by "
                         "default; import them anyway with allow_duplicates). similar = groups of nearly identical "
                         "images within the selection (same format as GET /duplicates; the first id is the suggested "
                         "one to keep). people = ids exported as processed group shots (crop or mask). Leave unwanted "
                         "ids out of the ids sent to /to-project.")
def finder_import_check(sid: str, body: FinderImportCheck) -> dict[str, Any]:
    return finder.import_check(sid, body.ids, body.project_id, body.threshold)


@router.post("/finder/{sid}/to-project", operation_id="import_character_search_results_to_project",
             summary="Import the selected images (default: the current matches) into a new or existing project")
def finder_to_project(sid: str, body: FinderToProject) -> dict[str, Any]:
    finder.require_session(sid)
    if body.project_id:
        pid = body.project_id
    elif body.new_project:
        pid = _create_project(body.new_project)["id"]
    else:
        raise HTTPException(400, t("msg.finder_need_project"))
    result = finder.to_project(sid, body.ids, pid, allow_duplicates=body.allow_duplicates)
    return {"project": services.project_out(services.require_project(pid)), **result}


@router.get("/finder/images/{fid}/thumb", operation_id="get_character_search_thumb", include_in_schema=False)
def finder_thumb(fid: str, people: Literal["crop", "mask"] | None = Query(None)) -> FileResponse:
    img = finder.get_image(fid, full=people is not None)
    try:
        path = finder.ensure_people_thumb(img, people) if people else finder.ensure_thumb(img)
    except Exception as e:  # noqa: BLE001  壞檔或檔案已被移走
        raise HTTPException(404, t("msg.cannot_read_image", error=e)) from e
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})


@router.get("/finder/images/{fid}/file", operation_id="get_character_search_file", include_in_schema=False)
def finder_file(fid: str, people: Literal["crop", "mask"] | None = Query(None)) -> Response:
    if people:  # 多人圖處理後的樣子（預覽用）
        buf = io.BytesIO()
        finder.people_image(finder.get_image(fid, full=True), people).save(buf, "JPEG", quality=92)
        return Response(buf.getvalue(), media_type="image/jpeg")
    img = finder.get_image(fid)
    if finder.is_remote(img):  # SMB：讀出來直接回傳
        media = mimetypes.guess_type(img["original_name"])[0] or "application/octet-stream"
        return Response(finder.read_bytes(img["path"]), media_type=media)
    if not os.path.isfile(img["path"]):
        raise HTTPException(404, t("msg.image_not_found", iid=fid))
    return FileResponse(img["path"])


# ------------------------------------------------------------------ SMB 來源
@router.get("/smb", operation_id="list_smb_connections", summary="Saved SMB (NAS / Windows share) connections; "
                                                                  "passwords are never returned")
def smb_list() -> list[dict[str, Any]]:
    return smb.list_connections()


@router.post("/smb", operation_id="create_smb_connection", status_code=201,
             summary="Save an SMB connection (tested before saving)")
def smb_create(body: SmbConnectionIn) -> dict[str, Any]:
    return smb.create(**body.model_dump())


@router.patch("/smb/{cid}", operation_id="update_smb_connection")
def smb_update(cid: str, body: SmbConnectionPatch) -> dict[str, Any]:
    return smb.update(cid, **body.model_dump(exclude_none=True))


@router.delete("/smb/{cid}", operation_id="delete_smb_connection",
               summary="Delete a connection; character-search images added from it can no longer be read")
def smb_delete(cid: str) -> dict[str, Any]:
    smb.delete(cid)
    return {"deleted": cid}


@router.post("/smb/test", operation_id="test_smb_connection", summary="Check host, credentials and share")
def smb_test(body: SmbTest) -> dict[str, Any]:
    # 只用實際傳入的欄位覆蓋已存的設定（沒傳的連接埠不能被預設值 445 蓋掉）
    return smb.test_settings(body.model_dump(exclude={"id"}, exclude_unset=bool(body.id)), body.id)


@router.get("/smb/{cid}/browse", operation_id="browse_smb_folder",
            summary="Sub folders and images (name, size, mtime) in one folder of the share")
def smb_browse(cid: str, path: str = Query("", description="Folder inside the share")) -> dict[str, Any]:
    return smb.browse(cid, path)


@router.get("/smb/{cid}/thumb", operation_id="get_smb_thumbnail", include_in_schema=False)
def smb_thumb(cid: str, path: str = Query(...), v: str = Query("", description="size-mtime from browse")) -> FileResponse:
    # 網址裡有 v（大小-修改時間），檔案變了網址就變，瀏覽器可以放心快取
    return FileResponse(smb.thumb(cid, path, v), media_type="image/webp",
                        headers={"Cache-Control": "private, max-age=86400"})


@router.get("/smb/{cid}/file", operation_id="get_smb_file", include_in_schema=False)
def smb_file(cid: str, path: str = Query(...)) -> Response:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    media = mimetypes.guess_type(name)[0] or "application/octet-stream"
    if not media.startswith("image/"):
        raise HTTPException(400, t("msg.smb_not_image", name=name))
    return Response(smb.read_bytes(cid, path), media_type=media)


@router.post("/smb/import", operation_id="import_from_smb",
             summary="Import folders and images from SMB (background job, poll GET /api/jobs/{id})",
             description="items are the selected folders and images, possibly from several connections. "
                         "target=project downloads the images (and same-name .txt captions) into the project. "
                         "target=finder only stores the SMB paths in a character search; files are read when needed.")
def smb_import(body: SmbImport) -> dict[str, Any]:
    return smb.start_import([i.model_dump() for i in body.items], body.recursive, body.target, body.project_id,
                            body.session_id, body.role)


@router.get("/jobs/{jid}", operation_id="get_job")
def get_job(jid: str) -> dict[str, Any]:
    job = jobs.get(jid)
    if job is None:
        raise HTTPException(404, t("msg.job_not_found"))
    return job.to_dict()


@router.post("/jobs/{jid}/cancel", operation_id="cancel_job")
def cancel_job(jid: str) -> dict[str, Any]:
    job = jobs.cancel(jid)
    if job is None:
        raise HTTPException(404, t("msg.job_not_found"))
    return job.to_dict()


@router.get("/projects/{pid}/jobs", operation_id="list_project_jobs")
def project_jobs(pid: str) -> list[dict[str, Any]]:
    services.require_project(pid)
    return [j.to_dict() for j in jobs.list_for_project(pid)[:20]]


@router.get("/projects/{pid}/stats", operation_id="get_tag_stats", summary="Tag frequency across the dataset")
def stats(pid: str) -> dict[str, Any]:
    return services.tag_stats(pid)


@router.post("/projects/{pid}/bulk", operation_id="bulk_edit_tags", summary="Bulk add/remove/replace/re-apply tags")
def bulk(pid: str, body: BulkRequest) -> dict[str, Any]:
    return services.bulk_edit(pid, body.action, body.ids, body.tags, body.find, body.replace, body.position)


@router.get("/projects/{pid}/captions", operation_id="list_captions",
            summary="Final training captions exactly as they will be exported")
def captions(pid: str, limit: int = Query(1000, ge=1, le=5000), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    return services.captions(pid, limit, offset)


# ------------------------------------------------------------------ export
def _export(pid: str, body: ExportRequest):
    services.require_project(pid)
    try:
        return exporter.export_dataset(pid, body.format, body.image_format, body.max_side, body.repeats,
                                       body.naming, body.only_done)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/projects/{pid}/export", operation_id="download_dataset_zip", response_class=FileResponse,
            summary="Build and download the training zip (Civitai: images + same-name .txt)")
def export_get(pid: str, format: Literal["civitai", "kohya", "jsonl"] = "civitai",
               image_format: Literal["original", "png", "jpg", "webp"] = "original",
               max_side: int = Query(0, ge=0),  # 範圍和 ExportRequest 相同：錯的值回 422，不是 500
               repeats: int = Query(10, ge=1), naming: Literal["original", "sequential"] = "original",
               only_done: bool = False) -> FileResponse:
    path, excluded = _export(pid, ExportRequest(format=format, image_format=image_format, max_side=max_side,
                                                repeats=repeats, naming=naming, only_done=only_done))
    return FileResponse(path, filename=path.name, media_type="application/zip",
                        headers={"X-Excluded-Count": str(len(excluded))})


@router.post("/projects/{pid}/export", operation_id="export_dataset",
             summary="Build the training zip and return a download URL (for agents)")
def export_post(pid: str, body: ExportRequest) -> dict[str, Any]:
    path, excluded = _export(pid, body)
    return {"download_url": services.absolute_url(f"/api/exports/{path.name}"), "file": path.name,
            "size_bytes": path.stat().st_size, "excluded": excluded}


@router.get("/exports/{name}", operation_id="get_export_file", include_in_schema=False)
def export_file(name: str) -> FileResponse:
    path = (settings.exports_dir / name).resolve()
    if path.parent != settings.exports_dir.resolve() or not path.is_file():
        raise HTTPException(404, t("msg.export_not_found"))
    return FileResponse(path, filename=path.name, media_type="application/zip")


# ------------------------------------------------------------------ quick tag
def _quick(im, **kw: Any) -> dict[str, Any]:
    overrides = {k: v for k, v in kw.items() if v is not None and k not in ("profile", "lora_type")}
    result = quick_tag(im, kw.get("profile") or "illustrious", kw.get("lora_type") or "character", **overrides)
    result.pop("settings", None)
    return result


@router.post("/quick-tag", operation_id="quick_tag_upload",
             summary="Tag a single uploaded image without creating a project")
async def quick_tag_upload(file: UploadFile = File(...), profile: str = Form("illustrious"),
                           lora_type: str = Form("character"), trigger: str = Form(""),
                           caption_mode: str | None = Form(None), use_vlm: bool | None = Form(None),
                           vlm_nsfw: bool | None = Form(None), vlm_tags: VlmTagMode | None = Form(None)) -> dict[str, Any]:
    if profile not in PROFILES:
        raise HTTPException(400, t("msg.unknown_profile", profile=profile, available=", ".join(PROFILES)))
    _check_upload_size([file])
    im = services.decode_image(await file.read())
    return await run_in_threadpool(_quick, im, profile=profile, lora_type=lora_type, trigger=trigger,
                                   caption_mode=caption_mode, use_vlm=use_vlm, vlm_nsfw=vlm_nsfw, vlm_tags=vlm_tags)


@router.post("/quick-tag/json", operation_id="quick_tag",
             summary="Tag a single image given by URL or base64, returns the training caption for the chosen base model")
def quick_tag_json(body: QuickTagJSON) -> dict[str, Any]:
    if body.image_base64:
        data = body.image_base64.split(",", 1)[1] if body.image_base64.startswith("data:") else body.image_base64
        try:
            im = services.decode_image(base64.b64decode(data, validate=False))
        except binascii.Error as e:
            raise HTTPException(400, t("msg.invalid_base64")) from e
    elif body.image_url:
        im = services.fetch_image(body.image_url)
    else:
        raise HTTPException(400, t("msg.image_required"))
    return _quick(im, **body.model_dump(exclude={"image_url", "image_base64"}))


# ------------------------------------------------------------------ Civitai 雲端訓練
@router.get("/civitai", operation_id="get_civitai_training_info",
            summary="Whether Civitai cloud training is configured, and the training ecosystem per base model")
def civitai_info() -> dict[str, Any]:
    return civitai.info()


@router.post("/projects/{pid}/civitai/prepare", operation_id="prepare_civitai_training",
             summary="Upload the dataset to Civitai and estimate the Buzz cost (does not start training)")
def civitai_prepare(pid: str, body: CivitaiTrainRequest) -> dict[str, Any]:
    services.require_project(pid)
    try:
        return civitai.prepare(pid, body.model_dump()).to_dict()
    except ValueError as e:  # 沒有可上傳的圖片
        raise HTTPException(400, str(e)) from e


@router.get("/civitai/prepare/{prep_id}", operation_id="get_civitai_preparation",
            summary="Upload progress and cost estimate of a Civitai training preparation")
def civitai_prep_status(prep_id: str) -> dict[str, Any]:
    return civitai.get_prep(prep_id).to_dict()


@router.post("/civitai/prepare/{prep_id}/submit", operation_id="submit_civitai_training",
             summary="Start the prepared Civitai training run (spends Buzz)")
def civitai_submit(prep_id: str) -> dict[str, Any]:
    return civitai.submit(prep_id)


@router.get("/projects/{pid}/civitai/runs", operation_id="list_civitai_training_runs",
            summary="Civitai training runs of a project with status, epochs and LoRA download links")
def civitai_runs(pid: str) -> list[dict[str, Any]]:
    services.require_project(pid)
    return civitai.list_runs(pid)


class A1111Import(BaseModel):
    epoch: int = Field(..., ge=1, description="Epoch to import (see summary.epochs of the run)")
    overwrite: bool = Field(False, description="Replace a different file with the same name in Forge")


@router.get("/a1111", operation_id="get_a1111_status",
            summary="Whether A1111 / Forge is configured (A1111_URL) and has the LoRA import API")
def a1111_status() -> dict[str, Any]:
    return a1111.status(max_age=0)


@router.post("/civitai/runs/{wid}/a1111", operation_id="import_lora_to_a1111",
             summary="Import one epoch of a finished Civitai training into A1111 / Forge's Lora folder",
             description="Forge downloads the .safetensors itself (needs Forge Neo Chino's POST /sdapi/v1/lora/import) "
                         "and gets the trigger word as activation text, the base model type and a sample image as "
                         "preview. HTTP 409 = a different file with the same name exists; retry with overwrite=true.")
def a1111_import(wid: str, body: A1111Import) -> dict[str, Any]:
    try:
        return a1111.import_epoch(wid, body.epoch, body.overwrite)
    except a1111.A1111Conflict as e:
        raise HTTPException(409, str(e)) from e


@router.get("/civitai/active", operation_id="list_active_civitai_trainings",
            summary="Civitai training runs in progress in any project (plus runs finished in the last 24 h), "
                    "with progress: percent, epochs / steps done and estimated remaining seconds")
def civitai_active() -> list[dict[str, Any]]:
    return civitai.active_runs()


@router.get("/civitai/runs/{workflow_id}", operation_id="get_civitai_training_run")
def civitai_run(workflow_id: str) -> dict[str, Any]:
    return civitai.refresh_run(workflow_id)


@router.post("/civitai/runs/{workflow_id}/cancel", operation_id="cancel_civitai_training_run")
def civitai_cancel(workflow_id: str) -> dict[str, Any]:
    return civitai.cancel_workflow(workflow_id)


# ------------------------------------------------------------------ 本機訓練（AI Toolkit）
class TrainProjectCreate(BaseModel):
    name: str = Field("", max_length=120, description="Empty = the name of the tag project or folder")
    source: Literal[aitoolkit.SOURCES] = Field("project", description=(  # type: ignore[valid-type]
        "project: a tag project (project_id); folder: a folder of images with same-name .txt captions inside the "
        "server import folder (folder, see GET /import-dirs)"))
    project_id: str | None = None
    folder: str | None = None
    model: str | None = Field(None, description="Base model id from GET /aitoolkit. Empty = from the tag project's base model")


class TrainProjectUpdate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class LocalTrainRequest(BaseModel):
    """Same settings as the Civitai trainer. Omitted (null) values use the base model's defaults from GET /aitoolkit."""
    model: str | None = Field(None, description="Base model id from GET /aitoolkit: sd15, sdxl, illustrious, noobai, anima")
    base_model: str = Field("", description="SD family only. A .safetensors file name from base_models in GET /aitoolkit. "
                                            "Empty = the model's default")
    steps: int | None = Field(None, ge=1, le=100000)
    epochs: int | None = Field(None, ge=1, le=100, description="Saved checkpoints with sample images; steps are split evenly")
    batch_size: int | None = Field(None, ge=1, le=4)
    lr: float | None = Field(None, gt=0, le=1)
    lr_scheduler: Literal[civitai.LR_SCHEDULERS] | None = None  # type: ignore[valid-type]
    optimizer: Literal[civitai.OPTIMIZERS] | None = None  # type: ignore[valid-type]
    network_dim: int | None = Field(None, ge=1, le=256)
    network_alpha: int | None = Field(None, ge=1, le=256)
    noise_offset: float | None = Field(None, ge=0, le=1)
    flip_augmentation: bool | None = None
    shuffle_tokens: bool | None = Field(None, description="Shuffle caption tags")
    keep_tokens: int | None = Field(None, ge=0, le=10, description="Tags kept at the front when shuffling")
    trigger_word: str | None = Field(None, description="Added to captions that do not have it yet")
    min_snr_gamma: int | None = Field(None, ge=0, le=20, description="SD family only")
    train_text_encoder: bool | None = Field(None, description="SD family only")
    text_encoder_lr: float | None = Field(None, gt=0, le=1, description="SD family only; used when train_text_encoder")
    continue_from: str = Field("", description="Continue from an earlier run of this training project: <run id>:<epoch>")
    # 每個解析度都要在合理範圍內（0、負數、超大值要在這裡擋下，不能等 AI Toolkit 開始訓練才失敗）
    resolutions: list[Annotated[int, Field(ge=256, le=4096)]] | None = Field(
        None, description="Training resolutions (bucket sizes), 256–4096 each; GET /aitoolkit → resolutions lists the "
                          "usual ones")
    cache_latents: bool = Field(True, description="Cache image latents to disk (faster, more disk)")
    cache_text: bool = Field(False, description="Cache text embeddings (faster). Ignored with shuffle_tokens or train_text_encoder")
    max_side: int = Field(2048, ge=512, le=4096, description="Images larger than this long side are downscaled in the snapshot")
    only_done: bool = Field(True, description="Tag projects: only images whose tagging is finished")
    sample_prompts: list[str] | None = Field(None, max_length=5, description="Preview prompts (default: dataset captions)")
    sample_negative: str | None = Field(None, description="Negative prompt for previews (default: the base model's)")
    sample_cfg: float | None = Field(None, ge=0, le=30)
    sample_strength: float | None = Field(None, ge=0, le=2)


@router.get("/aitoolkit", operation_id="get_local_training_info",
            summary="Local training (AI Toolkit): whether the service is online, base models, defaults, checkpoints")
def aitoolkit_info() -> dict[str, Any]:
    return aitoolkit.info()


@router.get("/train/projects", operation_id="list_training_projects", summary="List local training projects")
def train_projects() -> list[dict[str, Any]]:
    return aitoolkit.list_projects()


@router.post("/train/projects", operation_id="create_training_project", summary="Create a local training project")
def train_project_create(body: TrainProjectCreate) -> dict[str, Any]:
    return aitoolkit.create_project(body.name, body.source, body.project_id, body.folder, body.model)


@router.post("/projects/{pid}/train-project", operation_id="get_training_project_for_tag_project",
             summary="The training project of a tag project (created when there is none yet)")
def train_project_for(pid: str) -> dict[str, Any]:
    return aitoolkit.project_for(pid)


@router.get("/train/projects/{tid}", operation_id="get_training_project", summary="Training project with its dataset and runs")
def train_project(tid: str) -> dict[str, Any]:
    return aitoolkit.get_project(tid)


@router.patch("/train/projects/{tid}", operation_id="rename_training_project", summary="Rename a training project")
def train_project_rename(tid: str, body: TrainProjectUpdate) -> dict[str, Any]:
    return aitoolkit.rename_project(tid, body.name)


@router.delete("/train/projects/{tid}", operation_id="delete_training_project",
               summary="Delete a training project with its runs, snapshots and LoRA files (refused while a run is active)")
def train_project_delete(tid: str) -> dict[str, bool]:
    aitoolkit.delete_project(tid)
    return {"ok": True}


@router.post("/train/projects/{tid}/runs", operation_id="start_local_training",
             summary="Start a local training run",
             description="Copies the dataset into a snapshot in the background, frees the VRAM LoRA Tag Studio holds "
                         "(not Forge's: unload it with POST /gpu/unload_forge) and queues the job in AI Toolkit.")
def train_run_start(tid: str, body: LocalTrainRequest) -> dict[str, Any]:
    return aitoolkit.start_run(tid, body.model_dump())


@router.get("/train/active", operation_id="list_active_local_trainings", summary="Local training runs in progress")
def train_active() -> list[dict[str, Any]]:
    return aitoolkit.active_runs()


@router.get("/train/runs/{rid}", operation_id="get_local_training", summary="Local training run: status, progress, epochs")
def train_run(rid: str) -> dict[str, Any]:
    return aitoolkit.get_run(rid)


@router.post("/train/runs/{rid}/stop", operation_id="stop_local_training", summary="Stop a local training run")
def train_run_stop(rid: str) -> dict[str, Any]:
    return aitoolkit.stop_run(rid)


@router.delete("/train/runs/{rid}", operation_id="delete_local_training",
               summary="Delete a finished run with its snapshot and LoRA files")
def train_run_delete(rid: str) -> dict[str, bool]:
    aitoolkit.delete_run(rid)
    return {"ok": True}


@router.get("/train/runs/{rid}/loss", operation_id="get_local_training_loss", summary="Loss curve (up to 300 averaged points)")
def train_run_loss(rid: str) -> dict[str, Any]:
    return aitoolkit.loss(rid)


@router.get("/train/runs/{rid}/log", operation_id="get_local_training_log", summary="End of the training log",
            response_class=PlainTextResponse)
def train_run_log(rid: str) -> str:
    return aitoolkit.log_tail(rid)


@router.get("/train/runs/{rid}/files/{path:path}", operation_id="get_local_training_file", summary="A LoRA or sample image of a run")
def train_run_file(rid: str, path: str) -> FileResponse:
    f = aitoolkit.run_file(rid, path)
    return FileResponse(f, filename=f.name if f.suffix == ".safetensors" else None)


@router.post("/train/runs/{rid}/a1111", operation_id="import_local_lora_to_a1111",
             summary="Send one epoch of a local training run to A1111 / Forge's Lora folder",
             description="Uploads the .safetensors (needs Forge Neo Chino's POST /sdapi/v1/lora/upload). HTTP 409 = a "
                         "different file with the same name exists; retry with overwrite=true.")
def train_run_to_a1111(rid: str, body: A1111Import) -> dict[str, Any]:
    try:
        return aitoolkit.to_forge(rid, body.epoch, body.overwrite)
    except a1111.A1111Conflict as e:
        raise HTTPException(409, str(e)) from e
