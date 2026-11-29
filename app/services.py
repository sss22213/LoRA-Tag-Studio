"""REST API 與 MCP 共用的業務邏輯。"""
from __future__ import annotations

import fnmatch
import io
import json
import ipaddress
import shutil
import socket
import subprocess
import zlib
from collections import Counter
from pathlib import PurePosixPath
from typing import Any, Iterable
from urllib.parse import urlparse

import httpx
from PIL import Image

from . import db, jobs, storage
from concurrent.futures import ThreadPoolExecutor

from .config import settings
from .pipeline import block_tags, caption_for, config_problem, crops_frame, frame_tags
from .i18n import t, tr
from .profiles import PROFILES, default_settings, normalize_settings, profile_name
from .tagging.blocks import detect_white_blocks, has_blocks
from .tagging.frames import can_crop, crop_box, detect_frame, has_frame, is_stale
from .tagging.postprocess import (
    apply_filters,
    count_tokens_estimate,
    matches_blacklist,
    policy_flag,
    select_tags,
    split_tags,
    training_hints,
)


class NotFound(Exception):
    pass


class BadRequest(Exception):
    pass


# ------------------------------------------------------------------ 序列化
def image_out(img: dict[str, Any], s: dict[str, Any]) -> dict[str, Any]:
    caption = caption_for(img, s)
    return {
        "id": img["id"],
        "project_id": img["project_id"],
        "original_name": img["original_name"],
        "rel_path": img["rel_path"],
        "width": img["width"],
        "height": img["height"],
        "status": img["status"],
        "error": img["error"],
        "tags": img["tags"],
        "nl_caption": img["nl_caption"],
        "rating": img["rating"],
        "caption": caption,
        "token_estimate": count_tokens_estimate(caption),
        "blocks": img.get("blocks"),  # 白色色塊偵測結果（null = 尚未偵測）
        "has_blocks": has_blocks(img.get("blocks")),
        "block_tag_applied": bool(block_tags(img, s)),  # caption 已加上白色色塊關鍵字
        "frame": img.get("frame"),  # 邊框偵測結果：sides = 各邊的厚度（比例），null = 尚未偵測
        "has_frame": has_frame(img.get("frame")),
        "frame_tag_applied": bool(frame_tags(img, s)),  # caption 已加上邊框關鍵字
        "frame_cropped": crops_frame(img, s),  # 匯出 / 訓練時會裁掉邊框（範圍：frame.crop）
        "frame_stale": is_stale(img.get("frame")),  # 舊版的偵測結果，開啟專案時會自動重新偵測
        "upscale": img.get("upscale"),  # waifu2x 放大 / 降噪紀錄（含原圖尺寸），null = 沒處理過
        # 上次用 Claude / Codex 修正的紀錄（可以還原），null = 沒修正過
        "refined": ({k: prev.get(k) for k in ("engine", "model", "changes", "kind", "at")}
                    if (prev := (img.get("raw") or {}).get("refine_prev")) else None),
        "lossy": _is_lossy(img),  # 目前的檔案有壓縮雜訊（JPEG / 有損 WebP），可以只降噪
        "flag": policy_flag(img["tags"], img.get("rating"), img.get("nl_caption") or ""),
        "image_url": f"/api/images/{img['id']}/file?v={int(img['updated_at'])}",
        "thumb_url": f"/api/images/{img['id']}/thumb?v={int(img['updated_at'])}",
        **_cropped(img),
    }


def _cropped(img: dict[str, Any]) -> dict[str, Any]:
    """裁掉邊框後的樣子（不論專案有沒有開啟裁掉邊框，都可以預覽）：cropped_url = 匯出 / 訓練時實際使用的圖，
    cropped_size = 裁切後的 [寬, 高]（舊版的偵測結果還不知道範圍時是 null）。不能裁的圖兩個都是 null。"""
    frame = img.get("frame")
    if not can_crop(frame):
        return {"cropped_url": None, "cropped_size": None}
    crop = frame.get("crop")  # type: ignore[union-attr]
    box = crop_box(crop, img["width"] or 0, img["height"] or 0)
    sig = zlib.crc32(json.dumps(crop, sort_keys=True).encode()) if crop else 0  # 範圍改變時網址跟著變（避免瀏覽器快取）
    return {"cropped_url": f"/api/images/{img['id']}/cropped?v={int(img['updated_at'])}-{sig}",
            "cropped_size": [box[2] - box[0], box[3] - box[1]] if box else None}


def _is_lossy(img: dict[str, Any]) -> bool:
    ext = img["filename"].rsplit(".", 1)[-1].lower()
    if ext == "webp":  # 有損或無損要看檔頭
        from .upscale import is_lossy

        return is_lossy(storage.image_path(img))
    return ext in ("jpg", "jpeg")


def project_out(p: dict[str, Any]) -> dict[str, Any]:
    s = normalize_settings(p["settings"])
    out = {
        "id": p["id"],
        "name": p["name"],
        "settings": s,
        "profile_name": profile_name(s["profile"]),
        "training_hints": training_hints(s),
        "created_at": p["created_at"],
        "updated_at": p["updated_at"],
    }
    for k in ("image_count", "done_count", "cover_id"):
        if k in p:
            out[k] = p[k]
    job = jobs.active_for_project(p["id"])
    out["active_job"] = job.to_dict() if job else None
    return out


def absolute_url(path: str) -> str:
    return f"{settings.public_base_url}{path}" if settings.public_base_url else path


# ------------------------------------------------------------------ 專案
def require_project(pid: str) -> dict[str, Any]:
    p = db.get_project(pid)
    if p is None:
        raise NotFound(t("msg.project_not_found", pid=pid))
    return p


_NUMERIC_SETTINGS = {"general_threshold": float, "character_threshold": float, "max_tags": int}


def _check_settings(patch: dict[str, Any]) -> None:
    """數值設定的型別不對（例如門檻送成文字）或底模不存在時回 400，不寫入；其他設定由 normalize_settings 修正成預設值。"""
    for key, conv in _NUMERIC_SETTINGS.items():
        value = patch.get(key)
        if value is None:
            continue
        try:
            conv(value)
        except (TypeError, ValueError, OverflowError) as e:
            raise BadRequest(t("msg.bad_setting", setting=key, value=value)) from e
    for key in ("profile", "lora_type"):  # 用來查表，不是文字會變成 500
        if patch.get(key) is not None and not isinstance(patch[key], str):
            raise BadRequest(t("msg.bad_setting", setting=key, value=patch[key]))
    if patch.get("profile") is not None and patch["profile"] not in PROFILES:
        # 不存在的底模直接報錯，不默默改回預設底模（有沒有 reset_to_profile 都一樣）
        raise BadRequest(t("msg.unknown_profile", profile=patch["profile"], available=", ".join(PROFILES)))


def create_project(name: str, profile: str = "illustrious", lora_type: str = "character", trigger: str = "",
                   class_word: str = "", **overrides: Any) -> dict[str, Any]:
    if profile not in PROFILES:
        raise BadRequest(t("msg.unknown_profile", profile=profile, available=", ".join(PROFILES)))
    _check_settings(overrides)
    name = (name or "").strip() or t("msg.untitled_project")
    s = default_settings(profile, lora_type, trigger=trigger.strip(), class_word=class_word.strip(), **overrides)
    return project_out(db.create_project(name, normalize_settings(s)))


def update_project(pid: str, name: str | None = None, patch: dict[str, Any] | None = None,
                   reset_to_profile: bool = False) -> dict[str, Any]:
    p = require_project(pid)
    s = normalize_settings(p["settings"])
    if patch:
        _check_settings(patch)
        if reset_to_profile and patch.get("profile"):
            # 切換底模：套用新底模的預設值，但保留 trigger 等專案資訊
            keep = {k: s[k] for k in ("trigger", "class_word", "blacklist", "vlm_engine", "vlm_cli_model")}
            keep.update({k: v for k, v in patch.items() if k in keep})
            s = default_settings(patch["profile"], patch.get("lora_type", s["lora_type"]), **keep)
        else:
            s.update(patch)
    db.update_project(pid, name=name.strip() if name else None, project_settings=normalize_settings(s))
    return project_out(require_project(pid))


def delete_project(pid: str) -> None:
    require_project(pid)
    jobs.cancel_project(pid)
    db.delete_project(pid)
    storage.delete_project_files(pid)


def list_images(pid: str, status: str | None = None, search: str | None = None) -> list[dict[str, Any]]:
    p = require_project(pid)
    s = normalize_settings(p["settings"])
    imgs = db.list_images(pid, status=status)
    if search:
        def hit(pat: str, text: str) -> bool:
            return fnmatch.fnmatchcase(text, pat) if "*" in pat else pat in text

        pats = [x.lower() for x in split_tags(search)]
        imgs = [i for i in imgs if all(any(hit(pat, t.lower()) for t in i["tags"])
                                       or hit(pat, (i["nl_caption"] or "").lower())
                                       or hit(pat, i["original_name"].lower()) for pat in pats)]
    return [image_out(i, s) for i in imgs]


def require_image(iid: str, pid: str | None = None) -> dict[str, Any]:
    img = db.get_image(iid)
    if img is None or (pid and img["project_id"] != pid):
        raise NotFound(t("msg.image_not_found", iid=iid))
    return img


def update_image(pid: str, iid: str, tags: Iterable[str] | str | None = None,
                 nl_caption: str | None = None, has_blocks: bool | None = None,
                 clear_blocks_override: bool = False, has_frame: bool | None = None,
                 clear_frame_override: bool = False) -> dict[str, Any]:
    p = require_project(pid)
    img = require_image(iid, pid)
    fields: dict[str, Any] = {}
    if has_blocks is not None or clear_blocks_override:  # 手動標記有沒有白色色塊（覆蓋偵測結果）
        fields["blocks"] = {**(img.get("blocks") or {"rects": [], "area": 0}),
                            "override": None if clear_blocks_override else bool(has_blocks)}
    if has_frame is not None or clear_frame_override:  # 手動標記有沒有邊框（覆蓋偵測結果）
        fields["frame"] = {**(img.get("frame") or {"sides": {}, "colors": {}}),
                           "override": None if clear_frame_override else bool(has_frame)}
    if tags is not None:
        fields["tags"] = split_tags(tags)
    if nl_caption is not None:
        fields["nl_caption"] = nl_caption.strip()
    if fields:
        if (tags is not None or nl_caption is not None) and img["status"] in ("pending", "error"):
            fields["status"], fields["error"] = "done", None
        db.update_image(iid, **fields)
    return image_out(require_image(iid), normalize_settings(p["settings"]))


def scan_blocks(pid: str, force: bool = False) -> dict[str, Any]:
    """偵測白色色塊。預設只偵測還沒偵測過的圖片（新匯入的圖片會自動偵測）；force 重新偵測全部，保留手動標記。"""
    require_project(pid)
    imgs = db.list_images(pid)
    todo = [i for i in imgs if force or i.get("blocks") is None]

    def scan(img: dict[str, Any]) -> None:
        try:
            with Image.open(storage.image_path(img)) as im:
                found = detect_white_blocks(im)
        except OSError:
            return
        if (img.get("blocks") or {}).get("override") is not None:
            found["override"] = img["blocks"]["override"]
        db.update_image(img["id"], blocks=found)
        img["blocks"] = found

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(scan, todo))
    with_blocks = [i["id"] for i in imgs if has_blocks(i.get("blocks"))]
    return {"scanned": len(todo), "total": len(imgs), "with_blocks": len(with_blocks), "ids": with_blocks,
            "unscanned": sum(1 for i in imgs if i.get("blocks") is None)}


def scan_frames(pid: str, force: bool = False) -> dict[str, Any]:
    """偵測邊框（上下 / 左右黑邊、任何顏色的色條、卡面外框）。預設只偵測還沒偵測過的圖片和舊版的偵測結果
    （新匯入的圖片會自動偵測）；force 重新偵測全部，保留手動標記。還沒偵測過白色色塊的圖片會一起偵測（貼邊的白色色塊不算邊框）。"""
    require_project(pid)
    imgs = db.list_images(pid)
    todo = [i for i in imgs if force or i.get("frame") is None or is_stale(i.get("frame"))]

    def scan(img: dict[str, Any]) -> None:
        fields: dict[str, Any] = {}
        try:
            with Image.open(storage.image_path(img)) as im:
                im.load()
                if img.get("blocks") is None:
                    fields["blocks"] = img["blocks"] = detect_white_blocks(im)
                found = detect_frame(im, img["blocks"].get("rects", []))
        except OSError:
            return
        if (img.get("frame") or {}).get("override") is not None:
            found["override"] = img["frame"]["override"]
        db.update_image(img["id"], frame=found, **fields)
        img["frame"] = found

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(scan, todo))
    with_frame = [i["id"] for i in imgs if has_frame(i.get("frame"))]
    return {"scanned": len(todo), "total": len(imgs), "with_frame": len(with_frame), "ids": with_frame,
            "unscanned": sum(1 for i in imgs if i.get("frame") is None)}


def upscale_options() -> dict[str, Any]:
    from . import upscale

    return {"styles": list(upscale.STYLES), "noises": list(upscale.NOISES), "scales": list(upscale.SCALES),
            "default_min_side": upscale.DEFAULT_MIN_SIDE, "too_small": upscale.TOO_SMALL,
            "downloaded_models": upscale.downloaded_models()}


def start_upscale(pid: str, ids: list[str] | None = None, min_side: int = 1024, style: str = "art",
                  noise: str | int = "auto", scale: str | int = "auto") -> dict[str, Any]:
    """用 waifu2x 放大或只降噪（scale=1）圖片（背景工作）。
    沒指定 ids 時：放大 → 短邊低於 min_side、還沒處理過的圖；只降噪 → 還沒處理過的 JPEG / 有損 WebP（不論大小）。"""
    from . import upscale

    require_project(pid)
    noise, scale = str(noise).lower(), str(scale).lower()
    if style not in upscale.STYLES or noise not in upscale.NOISES or scale not in upscale.SCALES:
        raise BadRequest(t("msg.upscale_bad_option", styles=", ".join(upscale.STYLES),
                           noises=", ".join(upscale.NOISES), scales=", ".join(upscale.SCALES)))
    if scale == "1" and noise == "none":
        raise BadRequest(t("msg.upscale_nothing_to_do"))
    imgs = db.list_images(pid, ids=ids)
    denoise_only = scale == "1"
    if ids is None:
        imgs = [i for i in imgs if not i.get("upscale")]
        imgs = [i for i in imgs if upscale.is_lossy(upscale.source_path(i))] if denoise_only \
            else [i for i in imgs if min(upscale.original_size(i)) < min_side]
    elif denoise_only and noise == "auto":  # 自動只對有壓縮雜訊的圖降噪，其他的不排進工作
        imgs = [i for i in imgs if upscale.is_lossy(upscale.source_path(i))]
    params = {"style": style, "noise": noise, "scale": scale, "min_side": min_side}
    return jobs.submit(pid, [i["id"] for i in imgs], kind="upscale", params=params).to_dict()


def restore_upscaled(pid: str, ids: list[str] | None = None) -> dict[str, Any]:
    """把放大過的圖換回原圖（沒指定 ids = 全部）。"""
    from . import upscale

    require_project(pid)
    restored, skipped = 0, []
    for img in db.list_images(pid, ids=ids):
        if not img.get("upscale"):
            continue
        if img["status"] in ("queued", "processing"):
            skipped.append({"file": img["original_name"], "reason": t("msg.upscale_busy")})
            continue
        try:
            upscale.restore_image(img)
            restored += 1
        except (OSError, ValueError) as e:
            skipped.append({"file": img["original_name"], "reason": str(e)})
    if restored:
        db.touch_project(pid)
    return {"restored": restored, "skipped": skipped}


def delete_images(pid: str, ids: list[str]) -> int:
    require_project(pid)
    removed = db.delete_images(pid, ids)
    for img in removed:
        storage.delete_image_files(img)
    return len(removed)


# ------------------------------------------------------------------ 匯入
def _check_host(request: httpx.Request) -> None:
    """避免 SSRF：預設禁止下載內網 / 本機位址（ALLOW_PRIVATE_URLS=1 可解除）。"""
    if settings.allow_private_urls:
        return
    host = request.url.host
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise BadRequest(t("msg.cannot_resolve_host", host=host)) from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        # 只允許公網位址：is_private 不含 CGNAT（100.64.0.0/10，Tailscale 常用）等非公網範圍，所以用 is_global
        if not ip.is_global or ip.is_multicast:
            raise BadRequest(t("msg.private_url_blocked", host=host))


def _http_client() -> httpx.Client:
    return httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "lora-tag-studio/1.0"},
                        event_hooks={"request": [_check_host]})


URL_MAX_BYTES = 50 * 1024 * 1024  # 從網址下載的單一檔案上限（msg.file_too_large）


def _download(client: httpx.Client, url: str) -> bytes:
    """邊下載邊檢查大小，超過上限就中斷（不先把整個檔案讀進記憶體）。"""
    with client.stream("GET", url) as r:
        r.raise_for_status()
        try:
            declared = int(r.headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > URL_MAX_BYTES:
            raise BadRequest(t("msg.file_too_large"))
        buf = bytearray()
        for chunk in r.iter_bytes():
            buf += chunk
            if len(buf) > URL_MAX_BYTES:
                raise BadRequest(t("msg.file_too_large"))
        return bytes(buf)


def import_urls(pid: str, urls: list[str]) -> dict[str, Any]:
    p = require_project(pid)
    trigger = normalize_settings(p["settings"])["trigger"]
    entries, skipped = [], []
    with _http_client() as client:
        for url in urls[:500]:
            if urlparse(url).scheme not in ("http", "https"):
                skipped.append({"file": url, "reason": t("msg.http_only")})
                continue
            try:
                data = _download(client, url)
                name = PurePosixPath(urlparse(url).path).name or "image"
                if not PurePosixPath(name).suffix:
                    name += ".png"
                entries.append(storage.bytes_entry(name, data))
            except Exception as e:  # noqa: BLE001
                skipped.append({"file": url, "reason": str(e)})
    result = storage.import_entries(pid, entries, trigger=trigger)
    result["skipped"] = skipped + result["skipped"]
    return result


def decode_image(data: bytes) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except Exception as e:  # noqa: BLE001
        raise BadRequest(t("msg.cannot_read_image", error=e)) from e


def fetch_image(url: str) -> Image.Image:
    if urlparse(url).scheme not in ("http", "https"):
        raise BadRequest(t("msg.http_only"))
    try:
        with _http_client() as client:
            data = _download(client, url)
    except httpx.HTTPError as e:
        raise BadRequest(t("msg.download_failed", error=e)) from e
    return decode_image(data)


# ------------------------------------------------------------------ 標註
def start_tagging(pid: str, ids: list[str] | None = None, only_untagged: bool = False) -> dict[str, Any]:
    project = require_project(pid)
    problem = config_problem(normalize_settings(project["settings"]))
    if problem:
        raise BadRequest(problem)
    imgs = db.list_images(pid, ids=ids)
    if only_untagged:
        imgs = [i for i in imgs if i["status"] in ("pending", "error")]
    return jobs.submit(pid, [i["id"] for i in imgs]).to_dict()


AI_TAG_CONTENTS = ("both", "tags", "caption")
AI_TAG_MODES = ("only", "merge")


def start_ai_tagging(pid: str, engine: str, model: str = "", content: str = "both", tag_mode: str = "only",
                     ids: list[str] | None = None, only_untagged: bool = False) -> dict[str, Any]:
    """直接用已登入的 Claude / Codex CLI 標註（背景工作）。

    content：both = 標籤和自然語句；tags / caption = 只產生一種，另一種不動。tag_mode：only = 標籤全部由模型產生
    （WD14 只負責分級）；merge = 和 WD14 的標籤合併。選擇會存進專案設定：之後加入的圖片用同一個引擎，
    「重新套用」也不會把模型產生的標籤換回 WD14 的。原本的內容會留著，可以還原。"""
    from .tagging import cli

    p = require_project(pid)
    st = cli.status().get(engine)
    if st is None:
        raise BadRequest(t("msg.cli_bad_engine", engines=", ".join(cli.ENGINES)))
    if not st["available"]:
        raise BadRequest(t(f"msg.cli_{st['reason']}", engine=engine))
    if content not in AI_TAG_CONTENTS or tag_mode not in AI_TAG_MODES:
        raise BadRequest(t("msg.ai_tag_bad_option", contents=", ".join(AI_TAG_CONTENTS), modes=", ".join(AI_TAG_MODES)))
    s = normalize_settings(p["settings"])
    if content != "tags" and s["caption_mode"] not in ("natural", "hybrid"):
        raise BadRequest(t("msg.ai_tag_no_caption"))
    imgs = db.list_images(pid, ids=ids)
    if only_untagged:
        imgs = [i for i in imgs if i["status"] in ("pending", "error")]
    if not imgs:
        raise BadRequest(t("msg.ai_tag_nothing"))
    model = model or cli.default_model(engine)
    patch: dict[str, Any] = {"vlm_engine": engine, "vlm_cli_model": model}
    if content != "caption":
        patch["vlm_tags"] = tag_mode
    if content != "tags":
        patch["use_vlm"] = True
    update_project(pid, patch=patch)
    params = {"engine": engine, "model": model, "only": None if content == "both" else content}
    return jobs.submit(pid, [i["id"] for i in imgs], params=params).to_dict()


def tag_stats(pid: str) -> dict[str, Any]:
    require_project(pid)
    imgs = db.list_images(pid)
    counter: Counter[str] = Counter()
    for i in imgs:
        counter.update({t for t in i["tags"]})
    ratings = Counter(i["rating"] or "unknown" for i in imgs)
    status = Counter(i["status"] for i in imgs)
    return {
        "images": len(imgs),
        "unique_tags": len(counter),
        "tags": [{"tag": t, "count": c} for t, c in counter.most_common()],
        "ratings": dict(ratings),
        "status": dict(status),
    }


BULK_ACTIONS = ("add", "remove", "replace", "reapply", "filter", "clear_nl", "undo_refine")


def bulk_actions_view() -> dict[str, str]:
    return {a: tr(f"bulk_actions.{a}", default=a) for a in BULK_ACTIONS}


def bulk_edit(pid: str, action: str, ids: list[str] | None = None, tags: Iterable[str] | str | None = None,
              find: str = "", replace: str = "", position: str = "back") -> dict[str, Any]:
    if action not in BULK_ACTIONS:
        raise BadRequest(t("msg.unknown_action", action=action, available=", ".join(BULK_ACTIONS)))
    p = require_project(pid)
    s = normalize_settings(p["settings"])
    tag_list = split_tags(tags)
    patterns = [t.lower() for t in tag_list]
    find_c, repl = (split_tags(find) or [""])[0].lower(), split_tags(replace)
    changed = 0
    for img in db.list_images(pid, ids=ids):
        old, nl = list(img["tags"]), img["nl_caption"]
        new = list(old)
        if action == "add":
            existing = {t.lower() for t in old}
            extra = [t for t in tag_list if t.lower() not in existing]
            new = extra + old if position == "front" else old + extra
        elif action == "remove":
            new = [t for t in old if not matches_blacklist(t, patterns)]
        elif action == "replace":
            new = []
            for t in old:
                new.extend(repl if t.lower() == find_c else [t])
            new = split_tags(new)
        elif action == "reapply":
            if img.get("raw"):
                new = select_tags(img["raw"], s)
        elif action == "filter":
            new = apply_filters(old, s)
        elif action == "clear_nl":
            nl = ""
        elif action == "undo_refine":  # 還原上次 Claude / Codex 的修正
            prev = (img.get("raw") or {}).get("refine_prev")
            if not prev:
                continue
            raw = {k: v for k, v in img["raw"].items() if k != "refine_prev"}
            db.update_image(img["id"], tags=prev["tags"], nl_caption=prev["nl_caption"], raw=raw)
            changed += 1
            continue
        if new != old or nl != img["nl_caption"]:
            db.update_image(img["id"], tags=new, nl_caption=nl)
            changed += 1
    db.touch_project(pid)
    return {"action": action, "changed": changed}


def start_refine(pid: str, engine: str, ids: list[str] | None = None, model: str = "", target: str = "both",
                 instructions: str = "") -> dict[str, Any]:
    """用已登入的 Claude / Codex CLI 看圖修正標註（背景工作）。預設處理所有標註完成的圖片。"""
    from .tagging import cli, refine

    p = require_project(pid)
    st = cli.status().get(engine)
    if st is None:
        raise BadRequest(t("msg.cli_bad_engine", engines=", ".join(cli.ENGINES)))
    if not st["available"]:
        raise BadRequest(t(f"msg.cli_{st['reason']}", engine=engine))
    if target not in refine.TARGETS:
        raise BadRequest(t("msg.refine_bad_target", targets=", ".join(refine.TARGETS)))
    imgs = [i for i in db.list_images(pid, ids=ids) if i["status"] == "done" and (i["tags"] or i["nl_caption"])]
    if not imgs:
        raise BadRequest(t("msg.refine_nothing"))
    params = {"engine": engine, "model": model or cli.default_model(engine), "target": target,
              "instructions": (instructions or "").strip()[:2000]}
    return jobs.submit(p["id"], [i["id"] for i in imgs], kind="refine", params=params).to_dict()


def captions(pid: str, limit: int = 1000, offset: int = 0) -> dict[str, Any]:
    p = require_project(pid)
    s = normalize_settings(p["settings"])
    imgs = db.list_images(pid)
    items = [
        {"image_id": i["id"], "file": i["original_name"], "status": i["status"], "caption": caption_for(i, s)}
        for i in imgs[offset: offset + limit]
    ]
    return {"total": len(imgs), "offset": offset, "items": items}


# ---------------------------------------------------------------- VRAM
GPU_ACTIONS = ("release_wd14", "load_wd14", "sleep_vlm", "wake_vlm", "release_waifu2x", "release_ccip", "unload_forge")


def _gpu_memory() -> dict[str, int] | None:
    """整張 GPU 的 VRAM 用量（含其他程式）；容器裡沒有 nvidia-smi 時不顯示。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        used, total = (int(float(x)) for x in out.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return {"used_mb": used, "total_mb": total}


def gpu_status() -> dict[str, Any]:
    """WD14 / waifu2x / CCIP 是否載入、VLM（vLLM）是否休眠、是否有工作進行中，以及 GPU 的 VRAM 用量。"""
    from . import a1111, finder, upscale
    from .tagging import vlm
    from .tagging.wd14 import loaded_models

    return {
        # 不等 Forge：連不上時檢查要等到逾時，VRAM 選單會好幾秒打不開
        "forge": a1111.status(wait=False) if a1111.configured() else {"configured": False},
        "wd14": {"loaded": loaded_models(), "default_model": settings.wd14_default_model},
        "waifu2x": {"loaded": upscale.loaded_models()},
        "ccip": {"loaded": finder.loaded_models()},
        "vlm": {"backend": settings.vlm_backend, "model": settings.vlm_model, **vlm.sleep_status(),
                "sleep_level": vlm.sleep_level(), "slept_level": vlm.slept_level()},
        "busy": jobs.any_active(),
        "memory": _gpu_memory(),
    }


def gpu_settings(vlm_sleep_level: int | None = None) -> dict[str, Any]:
    """VRAM 相關設定：VLM 的休眠等級（1 = 權重留在系統記憶體、喚醒快；2 = 連系統記憶體一起釋放、喚醒要重新讀權重）。"""
    from .tagging import vlm

    if vlm_sleep_level is not None:
        try:
            vlm.set_sleep_level(vlm_sleep_level)
        except vlm.VLMError as e:
            raise BadRequest(str(e)) from e
    return gpu_status()


def gpu_action(action: str, model: str | None = None) -> dict[str, Any]:
    """手動釋放 / 載入 VRAM。工作進行中不能釋放（會被下一張圖自動載回，或打斷 VLM）。"""
    from . import a1111, finder, upscale
    from .tagging import vlm
    from .tagging.wd14 import get_tagger, unload_all

    if action not in GPU_ACTIONS:
        raise BadRequest(t("msg.gpu_bad_action", action=action, available=", ".join(GPU_ACTIONS)))
    if action in ("release_wd14", "sleep_vlm", "release_waifu2x", "release_ccip") and jobs.any_active():
        raise BadRequest(t("msg.gpu_busy"))
    try:
        if action == "release_wd14":
            unload_all()
        elif action == "release_waifu2x":
            upscale.unload_all()
        elif action == "release_ccip":
            finder.unload_all()
        elif action == "load_wd14":
            get_tagger(model or None)
        elif action == "sleep_vlm":
            vlm.sleep()
        elif action == "unload_forge":
            a1111.unload()
        else:
            vlm.wake_up()
    except vlm.VLMError as e:
        raise BadRequest(str(e)) from e
    except Exception as e:  # noqa: BLE001  WD14 下載 / 載入失敗
        if action != "load_wd14":
            raise
        raise BadRequest(t("msg.wd14_load_failed", error=e)) from e
    return gpu_status()
