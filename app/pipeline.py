"""單張圖片的標註流程：WD14 標籤 →（選用）VLM Danbooru 標籤 →（選用）VLM 自然語句 → 後處理。"""
from __future__ import annotations

import logging
import re
from typing import Any

from PIL import Image

from .i18n import t
from .profiles import default_settings, normalize_settings
from .tagging import vlm
from .tagging.blocks import has_blocks
from .tagging.frames import can_crop, has_frame
from .tagging.postprocess import (build_caption, canon, count_tokens_estimate, select_tags, split_tags, top_rating,
                                  vlm_tag_groups)
from .tagging.wd14 import get_tagger

log = logging.getLogger(__name__)


def needs_vlm(s: dict[str, Any]) -> bool:
    """是否要用 VLM 產生自然語句（只有 natural / hybrid 模式會用到）。"""
    return bool(s.get("use_vlm")) and s.get("caption_mode") in ("natural", "hybrid")


def needs_vlm_tags(s: dict[str, Any]) -> bool:
    """是否要用 VLM 產生 Danbooru 標籤。"""
    return s.get("vlm_tags", "off") != "off"


def config_problem(s: dict[str, Any]) -> str | None:
    """設定組合在標註時不會產生任何內容（WD14 關閉、VLM 也不會執行）時回傳說明。

    WD14 關閉時 tag_pil 會保留既有標籤，所以這種組合標註後什麼都不會改變。
    trigger_only 模式本來就不需要標籤，不算問題。
    """
    if s.get("caption_mode") == "trigger_only" or s.get("use_wd14", True) or needs_vlm(s) or needs_vlm_tags(s):
        return None
    return t("msg.nothing_to_generate")


def tag_pil(im: Image.Image, s: dict[str, Any], prev: dict[str, Any] | None = None,
            only: str | None = None) -> dict[str, Any]:
    """對 PIL 圖片執行標註，回傳要寫回的欄位。only：tags = 自然語句不動；caption = 已有的標籤不動。"""
    prev = prev or {}
    raw = prev.get("raw")
    tags = list(prev.get("tags") or [])
    nl = prev.get("nl_caption") or ""
    errors: list[str] = []

    fresh = False  # 有新的 WD14 / VLM 結果才重組標籤，否則保留原本的（例如匯入的 .txt）
    if s.get("use_wd14", True) and not (only == "caption" and tags):
        raw = get_tagger(s.get("wd14_model") or None).predict(im)
        fresh = True

    if needs_vlm_tags(s) and only != "caption":
        # VLM 標籤存進 raw["vlm"]，之後「重新套用」可以不必再呼叫 VLM
        try:
            raw = {**(raw or {}), "vlm": vlm.tag_image(im, s)}
            fresh = True
        except vlm.VLMError as e:
            errors.append(str(e))
        except Exception as e:  # noqa: BLE001
            log.exception("VLM 標籤失敗")
            errors.append(t("msg.vlm_failed", error=e))

    if fresh:
        tags = select_tags(raw or {}, s)

    if needs_vlm(s) and only != "tags":
        try:
            nl = vlm.caption_image(im, s, hint_tags=tags or None)
        except vlm.VLMError as e:
            errors.append(str(e))
        except Exception as e:  # noqa: BLE001
            log.exception("VLM caption 失敗")
            errors.append(t("msg.vlm_failed", error=e))

    return {
        "raw": raw,
        "tags": tags,
        "nl_caption": nl,
        "rating": top_rating(raw),
        "status": "error" if errors else "done",
        "error": "；".join(errors) or None,
    }


# 描述邊框的標籤 / 句子：邊框裁掉後就不該留在 caption 裡
FRAME_TAG_RE = re.compile(r"^(?:[a-z]+ )?border$|^(?:letterboxed|pillarboxed|rounded corners|framed)$")
FRAME_NL_RE = re.compile(r"\b(?:pillarbox|letterbox)\w*", re.I)


def caption_for(img: dict[str, Any], s: dict[str, Any]) -> str:
    raw = img.get("raw") or {}
    # 分級標籤要放在「人數 + 角色 / 作品 / 畫師」之後的底模，需要知道哪些標籤屬於這些類別
    vlm = vlm_tag_groups(raw, s)
    chars = [n for n, _ in raw.get("character", [])] + vlm["character"] + vlm["copyright"] + vlm["artist"]
    tags, nl = img.get("tags") or [], img.get("nl_caption") or ""
    if crops_frame(img, s):
        tags, nl = drop_frame_words(tags, nl, s, bool((img.get("frame") or {}).get("card")))
    return build_caption(s, tags, nl, img.get("rating"), chars, extra_tags(img, s))


def crops_frame(img: dict[str, Any], s: dict[str, Any]) -> bool:
    """專案開啟「裁掉邊框」、而且這張圖的邊框位置已知：匯出 / 訓練時會裁掉邊框。"""
    return bool(s.get("frame_crop")) and can_crop(img.get("frame"))


def drop_frame_words(tags: list[str], nl: str, s: dict[str, Any], card: bool = False) -> tuple[list[str], str]:
    """邊框裁掉後，拿掉描述邊框的標籤（border、pillarboxed…、邊框關鍵字；卡面再拿掉 card (medium)）和句子。"""
    own = {canon(k).lower() for k in split_tags(s.get("frame_tag"))}

    def is_frame(tag: str) -> bool:
        c = canon(tag).lower()
        return c in own or bool(FRAME_TAG_RE.match(c)) or (card and c == "card (medium)")

    if FRAME_NL_RE.search(nl):
        parts = re.split(r"(?<=[.!?])\s+", nl)
        nl = " ".join(p for p in parts if not FRAME_NL_RE.search(p))
    return [tg for tg in tags if not is_frame(tg)], nl


def block_tags(img: dict[str, Any], s: dict[str, Any]) -> list[str]:
    """有白色色塊、且專案開啟「自動加入色塊關鍵字」時要加的標籤。"""
    return split_tags(s.get("block_tag")) if s.get("block_tag_auto") and has_blocks(img.get("blocks")) else []


def frame_tags(img: dict[str, Any], s: dict[str, Any]) -> list[str]:
    """有邊框、且專案開啟「自動加入邊框關鍵字」時要加的標籤。邊框會被裁掉的圖不加（圖裡已經沒有邊框）。"""
    if not s.get("frame_tag_auto") or not has_frame(img.get("frame")) or crops_frame(img, s):
        return []
    return split_tags(s.get("frame_tag"))


def extra_tags(img: dict[str, Any], s: dict[str, Any]) -> list[str]:
    """加在 caption 最後的關鍵字：白色色塊、邊框。"""
    return block_tags(img, s) + frame_tags(img, s)


def quick_tag(im: Image.Image, profile: str = "illustrious", lora_type: str = "character",
              **overrides: Any) -> dict[str, Any]:
    """不建立專案，直接對單張圖片產生 caption（給 API / LLM 使用）。"""
    s = normalize_settings(default_settings(profile, lora_type, **overrides))
    result = tag_pil(im, s)
    caption = caption_for(result, s)
    return {
        "caption": caption,
        "tags": result["tags"],
        "nl_caption": result["nl_caption"],
        "rating": result["rating"],
        "token_estimate": count_tokens_estimate(caption),
        "error": result["error"],
        "settings": s,
    }
