"""偵測畫面周圍的邊框：上下黑邊（letterbox）、左右黑邊（pillarbox）、L 形或四邊的色條，任何顏色。

每一邊從最外側往內看：和色條顏色相同的像素連續到哪一行為止（每一欄各算一次）。很多欄在同一行結束
＝色條的內緣是一條直線；色條本身要很平（加上去的色條只有壓縮雜訊，場景裡的牆、天空多少有漸層或紋理）。

- 角色常常疊在上下的色條上（特效畫面），所以色條的顏色取邊緣最常見的顏色，而且只要求一部分的欄是直線。
- 單獨一條色條要完全平；成對（上下、左右、相鄰兩邊）的色條要是同一個顏色，可以寬鬆一點。
  場景裡兩側的門框、上方的暗處和下方的桌面顏色多少有差，所以不會成對。
- 左右的色條很少被角色蓋住，兩側卻常常是同色的牆或門，所以左右成對要求比上下嚴格。
- 貼在邊緣的白色色塊（遮住其他人的白色矩形）交給 blocks.py，不算邊框。
- 卡面外框（遊戲卡面的細外框 + 圓角）另外判斷（_card）：四邊最外 1–3 行有一條顏色接近一致的細線，
  和往內 3 px 的畫面逐點不同色，而且角落外側是一塊不是線的顏色的區域（圓角）；或四個圓角是透明的。
  影片邊緣的 1 px 細線是直角，角落就是線的顏色，所以不算。
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from PIL import Image

MAX_SIDE = 768  # 縮小到這個長邊再判斷
DEPTH = 0.35  # 每一邊最多往內找多深（比例）：寬銀幕放在正方形裡的黑邊約 29%
TOL = 20  # 和色條顏色相差多少以內算同一個顏色（RGB 各通道）
MIN_T = 0.005  # 色條至少多厚（比例）
FLAT = 4.5  # 色條的平坦度上限：和色條中位數的平均差距
TIGHT = 3  # 和色條中位數相差這個值以內算「完全同色」
SIDES = ("top", "bottom", "left", "right")
OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
CARD_ROWS = 3  # 卡面的細線在最外 1–3 行（卡面比畫布小一兩 px 時線會往內一點）
CARD_CORNER = 0.006  # 圓角外側檢查的方塊大小（短邊的比例，至少 3 px）
CARD_ENDS = {"top": ("tl", "tr"), "bottom": ("bl", "br"), "left": ("tl", "bl"), "right": ("tr", "br")}


def _strips(a: np.ndarray) -> dict[str, np.ndarray]:
    """四邊的帶狀區域，都轉成「第 0 行是最外側」的方向：(3, 深度, 沿著邊的長度)，每個通道是連續的陣列。"""
    h, w = a.shape[:2]
    dh, dw = max(2, int(h * DEPTH)), max(2, int(w * DEPTH))
    views = {"top": a[:dh], "bottom": a[::-1][:dh],
             "left": a[:, :dw].transpose(1, 0, 2), "right": a[:, ::-1][:, :dw].transpose(1, 0, 2)}
    return {n: np.ascontiguousarray(v.transpose(2, 0, 1)) for n, v in views.items()}


def _edge_colors(s: np.ndarray, n: int = 2) -> list[np.ndarray]:
    """最外 4 行最常見的 n 個顏色（量化成 16 階後取眾數）：角色蓋住一部分色條時也找得到色條的顏色。"""
    edge = s[:, :4].reshape(3, -1).T
    q = edge // 16
    key = (q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]).astype(np.int32)
    vals, counts = np.unique(key, return_counts=True)
    return [np.median(edge[key == vals[i]], axis=0).round().astype(np.int16)
            for i in np.argsort(-counts)[:n] if counts[i] >= 0.1 * len(key)]


def _dev(s: np.ndarray, c: np.ndarray) -> np.ndarray:
    """每個像素和顏色 c 的差距（三個通道裡最大的）。"""
    return np.maximum(np.maximum(np.abs(s[0] - c[0]), np.abs(s[1] - c[1])), np.abs(s[2] - c[2]))


def _band(s: np.ndarray, c: np.ndarray) -> dict[str, Any] | None:
    """這一邊以 c 為顏色的色條：厚度、內緣是直線的比例、沒被蓋住的比例、平坦度。"""
    depth = s.shape[1]
    bad = _dev(s, c) > TOL
    d = np.where(bad.any(axis=0), bad.argmax(axis=0), depth)  # 每一欄的色條在哪一行結束
    ends = d[(d >= 1) & (d < depth)]
    if ends.size == 0:
        return None
    t = int(np.convolve(np.bincount(ends, minlength=depth), np.ones(5, dtype=int), mode="same").argmax())
    straight = (np.abs(d - t) <= 2) & (d >= 1)  # 在同一行（±2）結束的欄：內緣是直線
    if not straight.any():
        return None
    thick = int(np.median(d[straight]))
    clean = d >= max(1, t - 2)  # 沒被蓋住的欄
    region = s[:, : max(1, thick - 2)][:, :, clean].reshape(3, -1)
    if region.size == 0:
        return None
    region = region[:, :: max(1, region.shape[1] // 20000)]  # 平坦度抽樣算就夠了
    color = np.median(region, axis=1)
    dev = _dev(region, color)
    return {"t": thick, "straight": float(straight.mean()), "clean": float(clean.mean()), "flat": float(dev.mean()),
            "tight": float((dev <= TIGHT).mean()), "color": color}


def _same(a: dict[str, Any], b: dict[str, Any], tol: float) -> bool:
    return float(np.abs(a["color"] - b["color"]).max()) <= tol


def _side_rect(side: str, f: float) -> tuple[float, float, float, float]:
    return {"top": (0, 0, 1, f), "bottom": (0, 1 - f, 1, f), "left": (0, 0, f, 1), "right": (1 - f, 0, f, 1)}[side]


def _is_white_block(side: str, b: dict[str, Any], f: float, block_rects: Iterable[Iterable[float]]) -> bool:
    """白色的色條和偵測到的白色色塊重疊一半以上：是遮住別人的白色矩形，不是邊框。"""
    if b["color"].min() < 240:
        return False
    x0, y0, w0, h0 = _side_rect(side, f)
    for x, y, w, h in block_rects:
        ix = max(0.0, min(x0 + w0, x + w) - max(x0, x))
        iy = max(0.0, min(y0 + h0, y + h) - max(y0, y))
        if ix * iy >= 0.5 * w0 * h0:
            return True
    return False


def _pick_sides(bands: dict[str, dict[str, Any]], dims: dict[str, int]) -> dict[str, dict[str, Any]]:
    """同一個顏色的四邊色條裡，哪幾邊算邊框。"""
    def thick(n: str) -> bool:
        return n in bands and bands[n]["t"] >= max(2, MIN_T * dims[n])

    # 四邊同色的框（例如白邊）：厚度不限，但至少 2 px
    if len(bands) == 4 and all(b["straight"] >= 0.5 and b["t"] >= 2 and b["tight"] >= 0.6 for b in bands.values()) \
            and all(_same(bands["top"], b, 6) for b in bands.values()):
        return dict(bands)
    sides: dict[str, dict[str, Any]] = {}
    for n in SIDES:
        if not thick(n):
            continue
        b = bands[n]
        # 單獨一邊：要完全平、夠直、夠厚（場景的牆、柱子再平也有一點雜訊或漸層）
        if b["flat"] <= 0.6 and b["tight"] >= 0.95 and b["straight"] >= 0.6 and b["clean"] >= 0.6 \
                and b["t"] >= 0.015 * dims[n]:
            sides[n] = b
            continue
        for o in SIDES:
            if o == n or not thick(o):
                continue
            ob = bands[o]
            if not _same(b, ob, 4) or min(b["tight"], ob["tight"]) < 0.6:
                continue  # 成對的色條是同一個顏色
            lo, hi = sorted((b["straight"], ob["straight"]))
            if o == OPPOSITE[n] and n in ("top", "bottom"):
                # 上下：角色常疊在色條上，允許蓋住一大半；蓋得很多時兩條要差不多厚
                similar = abs(b["t"] - ob["t"]) <= 0.35 * max(b["t"], ob["t"])
                ok = hi >= 0.2 and lo >= 0.05 and (lo >= 0.15 or similar)
            elif o == OPPOSITE[n]:
                ok = hi >= 0.5 and lo >= 0.3  # 左右：很少被蓋住，兩側卻常是同色的牆或門
            else:
                ok = lo >= 0.4  # 相鄰兩邊（L 形）：兩條都要夠直
            if ok:
                sides[n] = b
                break
    return sides


def detect_frame(im: Image.Image, block_rects: Iterable[Iterable[float]] = ()) -> dict[str, Any]:
    """回傳 {"sides": {邊: 厚度（0–1 比例）}, "colors": {邊: "#rrggbb"}}，卡面外框再加上 "card": True；
    沒有邊框時 sides 是空的。block_rects：這張圖的白色色塊（blocks.py 的 rects），和它重疊的白色色條不算邊框。"""
    w, h = im.size
    if min(w, h) < 16:
        return {"sides": {}, "colors": {}}
    card = _card(im)  # 原始解析度、保留透明度
    im = im.convert("RGB")
    k = min(1.0, MAX_SIDE / max(w, h))
    if k < 1:
        im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.BOX)
    a = np.asarray(im, dtype=np.int16)
    dims = {"top": a.shape[0], "bottom": a.shape[0], "left": a.shape[1], "right": a.shape[1]}
    strips = _strips(a)
    rects = [tuple(r) for r in block_rects]
    colors: list[np.ndarray] = []
    for s in strips.values():
        for c in _edge_colors(s):
            if all(np.abs(c - o).max() > 8 for o in colors):
                colors.append(c)
    found: dict[str, dict[str, Any]] = {}
    for c in colors:  # 每個候選顏色在四邊各評估一次，成對的判斷用同一個顏色
        bands = {}
        for n in SIDES:
            b = _band(strips[n], c)
            if b and b["flat"] <= FLAT and not _is_white_block(n, b, b["t"] / dims[n], rects):
                bands[n] = b
        for n, b in _pick_sides(bands, dims).items():
            if n not in found or b["straight"] > found[n]["straight"]:
                found[n] = b
    sides = {n: round(found[n]["t"] / dims[n], 3) for n in SIDES if n in found}
    colors = {n: "#%02x%02x%02x" % tuple(int(v) for v in found[n]["color"]) for n in SIDES if n in found}
    out: dict[str, Any] = {"sides": sides, "colors": colors}
    if card:  # 色條（例如卡面兩側的色條）優先，其他邊用卡面的細線
        for n in SIDES:
            if n in card["sides"] and n not in sides:
                sides[n], colors[n] = card["sides"][n], card["colors"][n]
        out = {"sides": {n: sides[n] for n in SIDES if n in sides}, "colors": {n: colors[n] for n in SIDES if n in colors}, "card": True}
    return out


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    """沿著線的移動平均（容許金色外框慢慢變化的漸層）。x：(長度, 3)。"""
    pad = np.pad(x.astype(float), ((k, k), (0, 0)), mode="edge")
    cs = np.vstack([np.zeros((1, 3)), np.cumsum(pad, axis=0)])
    return (cs[2 * k + 1:] - cs[:-2 * k - 1]) / (2 * k + 1)


def _card_line(s: np.ndarray) -> dict[str, Any]:
    """一邊的最外幾行裡最像「卡面細線」的一行。s：(深度, 長度, 3)，第 0 行是最外側。"""
    n = s.shape[1]
    mid = slice(int(0.06 * n), int(0.94 * n))  # 兩端是圓角，不看
    k = max(4, int(0.015 * n))
    best: dict[str, Any] = {}
    for r in range(CARD_ROWS):
        line = s[r, mid]
        med = np.median(line, axis=0)
        same = float((np.abs(line - med).max(axis=1) <= 40).mean())  # 整條接近同一個顏色（容許漸層）
        smooth = float((np.abs(line - _smooth(line, k)).max(axis=1) <= 14).mean())  # 局部平滑
        inner = float((np.abs(s[r + 3, mid] - line).max(axis=1) > 30).mean())  # 和往內 3 px 的畫面逐點不同色
        score = min(same, smooth, inner)
        if not best or score > best["score"]:
            best = {"r": r, "score": score, "color": med, "ok": same >= 0.85 and smooth >= 0.85 and inner >= 0.6,
                    "near": (np.median(s[r, int(0.04 * n):int(0.08 * n)], axis=0),
                             np.median(s[r, int(0.92 * n):int(0.96 * n)], axis=0))}
    return best


def _card(im: Image.Image) -> dict[str, Any] | None:
    """卡面外框（細外框 + 圓角，或透明圓角）：回傳 {"sides", "colors"}，不是卡面時回傳 None。用原始解析度，只讀四邊。"""
    w, h = im.size
    if min(w, h) < 64:
        return None
    m = max(3, round(CARD_CORNER * min(w, h)))
    depth = max(CARD_ROWS + 3, m)
    has_alpha = "A" in im.getbands() or "transparency" in im.info
    boxes = {"top": (0, 0, w, depth), "bottom": (0, h - depth, w, h), "left": (0, 0, depth, h), "right": (w - depth, 0, w, h)}
    rgb: dict[str, np.ndarray] = {}
    alpha: dict[str, np.ndarray] = {}
    for n, box in boxes.items():
        crop = im.crop(box).convert("RGBA")
        a = np.asarray(crop, dtype=np.int16)
        if n == "bottom":
            a = a[::-1]
        elif n == "left":
            a = a.transpose(1, 0, 2)
        elif n == "right":
            a = a[:, ::-1].transpose(1, 0, 2)
        rgb[n], alpha[n] = a[..., :3], a[..., 3]
    lines = {n: _card_line(rgb[n]) for n in SIDES}
    # 角落外側的方塊（從上下兩條帶狀區域取）
    patches = {"tl": ("top", slice(0, m)), "tr": ("top", slice(w - m, w)), "bl": ("bottom", slice(0, m)), "br": ("bottom", slice(w - m, w))}
    near = {"tl": lines["top"]["near"][0], "tr": lines["top"]["near"][1], "bl": lines["bottom"]["near"][0], "br": lines["bottom"]["near"][1]}
    center_opaque = has_alpha and im.crop((w // 2, h // 2, w // 2 + 1, h // 2 + 1)).convert("RGBA").getpixel((0, 0))[3] > 200
    rounded: dict[str, bool] = {}
    clear: dict[str, bool] = {}
    for c, (n, xs) in patches.items():
        patch = rgb[n][:m, xs].reshape(-1, 3)
        pm = np.median(patch, axis=0)
        # 圓角：角落外側是一塊顏色一致、不是線的顏色的區域（影片的細線在角落只有一兩個像素不同）
        rounded[c] = bool((np.abs(patch - pm).max(axis=1) <= 20).mean() >= 0.9 and np.abs(pm - near[c]).max() > 25)
        clear[c] = bool(center_opaque and (alpha[n][:m, xs] < 128).mean() >= 0.5)
        rounded[c] = rounded[c] or clear[c]
    ok = [n for n in SIDES if lines[n]["ok"]]
    cols = [lines[n]["color"] for n in ok]
    same = bool(cols) and all(np.abs(c - cols[0]).max() <= 50 for c in cols)
    card_sides: list[str] = []
    if all(clear.values()) and has_alpha:
        a_full = np.asarray((im if im.mode == "RGBA" else im.convert("RGBA")).getchannel("A"))
        if (a_full < 128).mean() < 0.05:  # 透明的只有圓角（不是去背的圖）
            card_sides = list(SIDES)
    if not card_sides and same and len(ok) == 4 and sum(rounded.values()) >= 3:
        card_sides = list(SIDES)
    if not card_sides and same and len(ok) == 3:  # 被裁掉一邊的卡面：缺的那一邊的對邊兩個角是圓的
        missing = next(n for n in SIDES if n not in ok)
        if all(rounded[c] for c in CARD_ENDS[OPPOSITE[missing]]):
            card_sides = ok
    if not card_sides:
        return None
    dims = {"top": h, "bottom": h, "left": w, "right": w}
    return {"sides": {n: round((lines[n]["r"] + 2) / dims[n], 4) for n in card_sides},
            "colors": {n: "#%02x%02x%02x" % tuple(int(v) for v in lines[n]["color"]) for n in card_sides}}


def has_frame(frame: dict[str, Any] | None) -> bool:
    """手動標記（override）優先，否則看偵測結果。"""
    if not frame:
        return False
    if frame.get("override") is not None:
        return bool(frame["override"])
    return bool(frame.get("sides"))
