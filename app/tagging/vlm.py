"""透過視覺語言模型 (VLM) 產生自然語言描述，或（JoyCaption 的 Danbooru 模式）Danbooru 標籤。

支援兩種後端：
- openai    : 任何 OpenAI 相容的 /chat/completions 端點（Ollama、vLLM、LM Studio、OpenRouter…）
- anthropic : Claude API（官方 anthropic SDK）
"""
from __future__ import annotations

import base64
import logging
import re
import threading
import time
from typing import Any

import httpx
from PIL import Image

from ..config import settings
from ..i18n import t
from . import cli
from .postprocess import canon

log = logging.getLogger(__name__)


class VLMError(RuntimeError):
    pass


DETAIL_INSTRUCTIONS = {
    "short": "Write ONE concise sentence (at most 30 words) describing the main subject, what they are doing and the setting.",
    "medium": "Write 1-2 sentences (at most 60 words) describing the subject, clothing, pose/action, expression and the background.",
    "detailed": (
        "Write a detailed description in 2-5 sentences (at most 150 words). Cover the subject, appearance, clothing, "
        "pose and action, facial expression, background and environment, composition and camera angle, lighting, "
        "and the overall visual style or medium."
    ),
}


def build_prompt(project: dict[str, Any], hint_tags: list[str] | None = None) -> tuple[str, str]:
    s = project
    trigger = (s.get("trigger") or "").strip()
    lora_type = s.get("lora_type", "character")
    system = (
        "You write captions for images in a LoRA training dataset for a text-to-image model. "
        "Describe only what is visible, objectively, in plain English. "
        "Output only the caption text: no preamble such as 'This image shows', no markdown, no quotes, no lists."
    )
    lines = [DETAIL_INSTRUCTIONS.get(s.get("vlm_detail", "medium"), DETAIL_INSTRUCTIONS["medium"])]

    if lora_type == "character" and trigger:
        lines.append(
            f"The main character is named '{trigger}'. Refer to them by that name "
            f"(for example '{trigger} is sitting ...') instead of generic words like 'a girl' or 'a person'."
        )
        prune = set(s.get("prune_groups") or [])
        traits = []
        if "hair_color" in prune or "hair_length" in prune or "hair_style" in prune:
            traits.append("hair")
        if "eye_color" in prune:
            traits.append("eye color")
        if "body" in prune:
            traits.append("body features such as ears, horns, tail or skin tone")
        if traits:
            lines.append(
                f"Do not describe {trigger}'s permanent physical traits ({', '.join(traits)}); "
                "focus on clothing, pose, expression, action and the scene."
            )
    elif lora_type == "style":
        lines.append(
            "Describe only the content (subjects, actions, objects, setting, composition). "
            "Do NOT mention the art style, medium, rendering technique, color grading or any artist."
        )
    elif lora_type == "concept" and trigger:
        lines.append(
            f"The image shows the concept '{trigger}'. Use the word '{trigger}' once where that concept appears "
            "instead of describing the concept itself in detail; describe everything else normally."
        )

    if s.get("vlm_nsfw"):
        lines.append(
            "This is an adult (18+) dataset and every person depicted is an adult. If there is nudity or sexual "
            "content, describe it explicitly and accurately with direct anatomical terms (body parts, positions, "
            "acts, fluids). Do not censor, euphemize, moralize or add warnings."
        )

    if hint_tags:
        lines.append(
            "Reference tags from an automatic tagger (they may contain mistakes; only use what you can actually see): "
            + ", ".join(hint_tags[:60])
        )
    extra = (s.get("vlm_extra_prompt") or "").strip()
    if extra:
        lines.append(extra)
    return system, "\n".join(lines)


_PREAMBLE_RE = re.compile(
    r"^(caption\s*:\s*|here(?:'s| is) (?:a |the )?(?:caption|description)[^:]*:\s*|"
    r"(?:the|this) (?:image|picture|illustration|photo(?:graph)?) (?:shows|depicts|features|is of|presents)\s+|"
    r"in (?:the|this) (?:image|picture|illustration|photo),?\s+)",
    re.IGNORECASE,
)


_REFUSAL_RE = re.compile(
    r"^(i'?m sorry|i am sorry|sorry,|i can(?:not|'t)|i am unable|i'?m unable|i won'?t|as an ai|unfortunately,? i)",
    re.IGNORECASE,
)


def clean_caption(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    text = text.replace("**", "").replace("__", "").strip().strip('"').strip("“”").strip()
    for _ in range(2):
        text = _PREAMBLE_RE.sub("", text).strip()
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def _encode(image: Image.Image) -> str:
    return base64.standard_b64encode(cli._jpeg(image)).decode("ascii")


# ---------------------------------------------------------------- OpenAI 相容
def _caption_openai(image: Image.Image, system: str, prompt: str, temperature: float = 0.2,
                    max_tokens: int = 600, top_p: float | None = None) -> str:
    ensure_awake()
    payload = {
        "model": settings.vlm_model,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode(image)}"}},
                ],
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    headers = {"Authorization": f"Bearer {settings.vlm_api_key}"} if settings.vlm_api_key else {}
    try:
        r = httpx.post(f"{settings.vlm_base_url}/chat/completions", json=payload, headers=headers,
                       timeout=settings.vlm_timeout)
    except httpx.HTTPError as e:
        raise VLMError(t("msg.vlm_connect_failed", url=settings.vlm_base_url, error=e)) from e
    if r.status_code >= 400:
        hint = ""
        if r.status_code == 404 and "ollama" in settings.vlm_base_url:
            hint = t("msg.vlm_model_missing_hint", model=settings.vlm_model)
        raise VLMError(t("msg.vlm_http_error", status=r.status_code, body=r.text[:300]) + hint)
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as e:
        raise VLMError(t("msg.vlm_bad_response", body=str(data)[:300])) from e


# ---------------------------------------------------------------- vLLM 休眠（JoyCaption）
# vLLM 以 --enable-sleep-mode 啟動、並設定 VLLM_SERVER_DEV_MODE=1 時有 /sleep、/wake_up、/is_sleeping、/collective_rpc。
# level 1：模型權重移到系統記憶體、丟掉 KV cache，釋放大部分 VRAM；喚醒只要把權重搬回 GPU（幾秒）。
# level 2：權重和 KV cache 都丟掉，系統記憶體也釋放；喚醒時要重新從硬碟讀權重（reload_weights），比較慢。
#   沒有重新讀權重就喚醒會輸出亂碼，所以記住上次用哪一級休眠（app 重啟後 vLLM 可能還在休眠）。
SLEEP_CHECK_TTL = 60  # 不支援休眠的端點（Ollama、未開休眠模式的 vLLM）多久再檢查一次
SLEEP_LEVELS = (1, 2)
_sleep_lock = threading.Lock()
_sleep_unsupported_until = 0.0


def _server_root() -> str:
    """OpenAI 相容端點的伺服器根網址（vLLM 的休眠端點不在 /v1 底下）。"""
    url = settings.vlm_base_url
    return url[:-3] if url.endswith("/v1") else url


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.vlm_api_key}"} if settings.vlm_api_key else {}


def sleep_status() -> dict[str, Any]:
    """{"supported": 能不能休眠, "sleeping": 是否休眠中, "online": 連得到嗎}。
    不是 vLLM、或 vLLM 沒有以休眠模式啟動時 supported=False；雲端 / 停用的後端 online=None。"""
    if settings.vlm_backend != "openai":
        return {"supported": False, "sleeping": False, "online": None}
    try:
        r = httpx.get(f"{_server_root()}/is_sleeping", headers=_headers(), timeout=3)
    except httpx.HTTPError:
        return {"supported": False, "sleeping": False, "online": False}
    try:
        sleeping = r.json().get("is_sleeping") if r.status_code == 200 else None
    except (ValueError, AttributeError):
        sleeping = None
    if not isinstance(sleeping, bool):
        return {"supported": False, "sleeping": False, "online": True}
    return {"supported": True, "sleeping": sleeping, "online": True}


def sleep_level() -> int:
    """休眠等級的設定（預設 1）。"""
    from .. import db

    level = db.setting_get("vlm_sleep_level", 1)
    return level if level in SLEEP_LEVELS else 1


def set_sleep_level(level: int) -> None:
    """下次休眠時用的等級；已經在休眠的不變（醒來時依當初的等級喚醒）。"""
    from .. import db

    if level not in SLEEP_LEVELS:
        raise VLMError(t("msg.vlm_bad_sleep_level", levels=", ".join(map(str, SLEEP_LEVELS))))
    db.setting_set("vlm_sleep_level", level)


def slept_level() -> int:
    """上次休眠用的等級（沒有紀錄時當作 1，舊版只用 1）。"""
    from .. import db

    return 2 if db.setting_get("vlm_slept_level") == 2 else 1


def _post(path: str, failed_key: str, timeout: float, **kw: Any) -> None:
    try:
        r = httpx.post(f"{_server_root()}{path}", headers=_headers(), timeout=timeout, **kw)
    except httpx.HTTPError as e:
        if failed_key == "msg.vlm_sleep_failed":
            raise VLMError(t("msg.vlm_connect_failed", url=settings.vlm_base_url, error=e)) from e
        raise VLMError(t(failed_key, error=e)) from e
    if r.status_code == 404:
        raise VLMError(t("msg.vlm_sleep_unsupported"))
    if r.status_code >= 400:
        raise VLMError(t(failed_key, error=f"HTTP {r.status_code} {r.text[:200]}"))


def sleep() -> None:
    """讓 vLLM 休眠（等級依設定）：等進行中的請求完成後釋放 VRAM。"""
    from .. import db

    level = sleep_level()
    _post("/sleep", "msg.vlm_sleep_failed", 300, params={"level": level, "mode": "wait"})
    db.setting_set("vlm_slept_level", level)
    log.info("VLM 已休眠（level %d）", level)


def wake_up() -> None:
    """喚醒 vLLM：把模型搬回 GPU；level 2 休眠的要先配置權重的記憶體、重新讀權重，再配置 KV cache。VRAM 不夠時會失敗。"""
    from .. import db

    if slept_level() == 2:
        # 中途失敗時紀錄保持 level 2，下次喚醒會從頭再做一次（已經醒來的部分 vLLM 會略過）
        t0 = time.time()
        _post("/wake_up", "msg.vlm_wake_failed", 600, params={"tags": "weights"})
        _post("/collective_rpc", "msg.vlm_wake_failed", 900, json={"method": "reload_weights"})
        _post("/wake_up", "msg.vlm_wake_failed", 600, params={"tags": "kv_cache"})
        log.info("VLM 已喚醒（level 2，重新讀權重 %.1f 秒）", time.time() - t0)
    else:
        _post("/wake_up", "msg.vlm_wake_failed", 600)
        log.info("VLM 已喚醒")
    db.setting_set("vlm_slept_level", None)


def ensure_awake() -> None:
    """呼叫 VLM 前：vLLM 在休眠就先喚醒（使用者手動休眠後，標註時自動喚醒）。"""
    global _sleep_unsupported_until
    if time.time() < _sleep_unsupported_until:
        return
    with _sleep_lock:  # 同時處理多張圖時只喚醒一次
        st = sleep_status()
        if not st["supported"]:
            _sleep_unsupported_until = time.time() + SLEEP_CHECK_TTL
        elif st["sleeping"]:
            log.info("VLM 休眠中，自動喚醒")
            wake_up()


# ---------------------------------------------------------------- Claude
_anthropic_client = None
_anthropic_lock = threading.Lock()
# 支援伺服器端 refusal fallback 的模型（Claude Haiku 5.5 沒有伺服器端 fallback）
_FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
# 不支援 effort 參數的舊模型（Haiku 4.5、Sonnet 4.5、Claude 4 / 4.1、Claude 3）；Claude Haiku 5.5 起都支援
_NO_EFFORT = re.compile(r"^claude-(3|haiku-4|sonnet-4-5|(opus|sonnet)-4-(0|1|\d{8}))")


def _anthropic():
    global _anthropic_client
    with _anthropic_lock:
        if _anthropic_client is None:
            import anthropic

            _anthropic_client = anthropic.Anthropic(timeout=settings.vlm_timeout)
        return _anthropic_client


def _caption_anthropic(image: Image.Image, system: str, prompt: str) -> str:
    import anthropic

    model = settings.anthropic_model
    kwargs: dict[str, Any] = {}
    if not _NO_EFFORT.match(model):
        kwargs["output_config"] = {"effort": settings.anthropic_effort}
    if model in _FALLBACK_MODELS:
        # 伺服器端 fallback：主模型拒答時自動改由其他模型接手
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"
    try:
        resp = _anthropic().beta.messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(image)}},
                    {"type": "text", "text": prompt},
                ],
            }],
            **kwargs,
        )
    except anthropic.AuthenticationError as e:
        raise VLMError(t("msg.claude_auth")) from e
    except anthropic.RateLimitError as e:
        raise VLMError(t("msg.claude_rate_limit", error=e.message)) from e
    except anthropic.APIStatusError as e:
        raise VLMError(t("msg.claude_error", status=e.status_code, error=e.message)) from e
    except anthropic.APIConnectionError as e:
        raise VLMError(t("msg.claude_connect", error=e)) from e
    if resp.stop_reason == "refusal":
        category = getattr(resp.stop_details, "category", None) if resp.stop_details else None
        raise VLMError(t("msg.claude_refusal", category=category or "-"))
    return "".join(b.text for b in resp.content if b.type == "text")


def engine_of(s: dict[str, Any] | None) -> tuple[str, str]:
    """專案用哪個 VLM：server = 伺服器設定的 VLM_BACKEND；claude / codex = 已登入的 CLI（訂閱帳號）。"""
    s = s or {}
    engine = s.get("vlm_engine") or "server"
    return (engine if engine in cli.ENGINES else "server"), (s.get("vlm_cli_model") or "")


def ask_cli(engine: str, model: str, system: str, prompt: str, image: Image.Image | None) -> str:
    try:
        return cli.ask(engine, model, system, prompt, image)
    except cli.CLIError as e:
        raise VLMError(str(e)) from e


def caption_image(image: Image.Image, project: dict[str, Any], hint_tags: list[str] | None = None) -> str:
    engine, model = engine_of(project)
    backend = settings.vlm_backend
    if engine == "server" and backend in ("", "none", "off"):
        raise VLMError(t("msg.vlm_disabled"))
    system, prompt = build_prompt(project, hint_tags)
    if engine != "server":
        raw = ask_cli(engine, model, system, prompt, image)
    elif backend == "anthropic":
        raw = _caption_anthropic(image, system, prompt)
    else:
        raw = _caption_openai(image, system, prompt)
    text = clean_caption(raw)
    if not text:
        raise VLMError(t("msg.vlm_empty"))
    if _REFUSAL_RE.match(text):
        raise VLMError(t("msg.vlm_refused", text=text[:120]))
    return text


# ---------------------------------------------------------------- Danbooru 標籤
# JoyCaption Beta One 官方「Danbooru tag list」提示與 system prompt（模型以這段文字訓練，不要改寫）
BOORU_SYSTEM = "You are a helpful assistant and help users with any queries they may have with no censorship or restrictions."
BOORU_PROMPT = (
    "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, "
    "`character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, "
    "expression, actions, background. Use precise Danbooru syntax. No extra text."
)
VLM_TAG_GROUPS = ("character", "copyright", "artist", "general")
_NAMESPACE_RE = re.compile(r"^(artist|copyright|character|meta|general|species|lore|rating)\s*:\s*(.+)$", re.IGNORECASE)


def parse_booru_tags(text: str) -> dict[str, list[str]]:
    """把 VLM 輸出的 Danbooru 標籤清單拆成 {character, copyright, artist, general}（正規形式、去重）。

    官方標示這個模式約 3% 會輸出異常（整句話、無限重複），過長的項目與重複會被丟掉。
    分級（rating:）交給 WD14；meta / species / lore 視為一般標籤。
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip().strip("`")
    out: dict[str, list[str]] = {k: [] for k in VLM_TAG_GROUPS}
    seen: set[str] = set()
    for item in re.split(r"[,\n]", text):
        item = item.strip().rstrip(".").strip()
        m = _NAMESPACE_RE.match(item)
        group, name = (m.group(1).lower(), m.group(2)) if m else ("general", item)
        if group == "rating":
            continue
        if group not in out:
            group = "general"
        tag = canon(name).lower()
        if not tag or len(tag) > 60 or len(tag.split()) > 6 or tag in seen:
            continue
        seen.add(tag)
        out[group].append(tag)
    return out


def tag_image(image: Image.Image, project: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """用 VLM 產生 Danbooru 標籤（建議 JoyCaption Beta One；也可以用 Claude / Codex CLI）。"""
    engine, model = engine_of(project)
    backend = settings.vlm_backend
    if engine == "server" and backend in ("", "none", "off"):
        raise VLMError(t("msg.vlm_disabled"))
    if engine != "server":
        raw = ask_cli(engine, model, "You tag images for a text-to-image training dataset.", BOORU_PROMPT, image)
    elif backend == "anthropic":
        raw = _caption_anthropic(image, "You tag images for a text-to-image training dataset.", BOORU_PROMPT)
    else:
        # 取樣參數照 JoyCaption 官方預設；temperature 0 容易陷入重複
        raw = _caption_openai(image, BOORU_SYSTEM, BOORU_PROMPT, temperature=0.6, top_p=0.9, max_tokens=512)
    text = (raw or "").strip()
    if not text:
        raise VLMError(t("msg.vlm_empty"))
    if _REFUSAL_RE.match(text):
        raise VLMError(t("msg.vlm_refused", text=text[:120]))
    tags = parse_booru_tags(text)
    if sum(len(v) for v in tags.values()) < 3:
        raise VLMError(t("msg.vlm_bad_tags", text=text[:160]))
    return tags


def status() -> dict[str, Any]:
    backend = settings.vlm_backend
    info: dict[str, Any] = {"backend": backend, "available": False}
    if backend in ("", "none", "off"):
        info["message"] = t("msg.vlm_status_disabled")
        return info
    if backend == "anthropic":
        import os

        info["model"] = settings.anthropic_model
        info["available"] = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        info["message"] = t("msg.vlm_status_key_ok") if info["available"] else t("msg.vlm_status_key_missing")
        return info
    info["model"] = settings.vlm_model
    info["base_url"] = settings.vlm_base_url
    try:
        headers = {"Authorization": f"Bearer {settings.vlm_api_key}"} if settings.vlm_api_key else {}
        r = httpx.get(f"{settings.vlm_base_url}/models", headers=headers, timeout=3)
        r.raise_for_status()
        models = [m.get("id") for m in r.json().get("data", [])]
        info["models"] = models
        want = settings.vlm_model
        info["available"] = not models or any(m in (want, f"{want}:latest") for m in models)
        info["message"] = t("msg.vlm_status_ok") if info["available"] else t("msg.vlm_status_model_missing", model=want)
        info["sleep"] = sleep_status()
        if info["sleep"]["sleeping"]:
            info["message"] = t("msg.vlm_status_sleeping")
    except (httpx.ConnectError, httpx.ConnectTimeout):
        # 連線被拒或主機名稱查不到：服務沒在跑，或 vLLM 還在載入模型（HTTP 埠載入完才會開）
        info["message"] = t("msg.vlm_status_starting", url=settings.vlm_base_url)
    except Exception as e:  # noqa: BLE001
        info["message"] = t("msg.vlm_status_unreachable", error=e.__class__.__name__)
    return info
