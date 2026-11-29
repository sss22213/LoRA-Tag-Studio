'use strict';

/* =====================================================================
 * LoRA Tag Studio — WebUI（純 JavaScript，無需建置）
 * 所有顯示文字都在 app/locales/<lang>.json 的 "ui" 區段。
 * ===================================================================== */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const md = (s) => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>');
const h = (html) => { const tp = document.createElement('template'); tp.innerHTML = html.trim(); return tp.content.firstElementChild; };
const debounce = (fn, ms) => { let tm; return (...a) => { clearTimeout(tm); tm = setTimeout(() => fn(...a), ms); }; };
const store = {
  get(k, d) { try { const v = localStorage.getItem('lts.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('lts.' + k, JSON.stringify(v)); } catch { /* 無痕模式 */ } },
};

/* ---------------------------------------------------------------- i18n */
const i18n = { lang: 'en', dict: {}, languages: [] };

function lookup(key) {
  return key.split('.').reduce((o, k) => (o && typeof o === 'object' ? o[k] : undefined), i18n.dict);
}
/** 純文字翻譯（未跳脫，放進 innerHTML 前請用 esc 或改用 th）。 */
function t(key, params = {}) {
  const s = lookup(key);
  if (typeof s !== 'string') return key;
  return s.replace(/\{(\w+)\}/g, (m, k) => (k in params ? String(params[k]) : m));
}
/** 含 HTML 的翻譯（鍵名以 _html 結尾）：模板可信，參數會被跳脫（raw() 包起來的除外）。 */
function th(key, params = {}) {
  const s = lookup(key);
  if (typeof s !== 'string') return esc(key);
  return s.replace(/\{(\w+)\}/g, (m, k) => (k in params ? (params[k]?.__html ?? esc(params[k])) : m));
}
const raw = (html) => ({ __html: html });

function detectLang() {
  const codes = i18n.languages.map((l) => l.code);
  const saved = store.get('lang', null);
  if (saved && codes.includes(saved)) return saved;
  for (const nav of navigator.languages || [navigator.language || 'en']) {
    const c = nav.toLowerCase();
    if (c.startsWith('zh')) {
      const want = /hant|-tw|-hk|-mo/.test(c) ? 'zh-TW' : 'zh-CN';
      if (codes.includes(want)) return want;
    }
    const hit = codes.find((x) => x.toLowerCase() === c) || codes.find((x) => x.toLowerCase().split('-')[0] === c.split('-')[0]);
    if (hit) return hit;
  }
  return 'en';
}

async function loadI18n() {
  const list = await fetch('/api/i18n').then((r) => r.json());
  i18n.languages = list.languages;
  const lang = detectLang();
  const data = await fetch(`/api/i18n/${encodeURIComponent(lang)}`).then((r) => r.json());
  i18n.lang = data.lang;
  i18n.dict = data.ui;
  document.cookie = `lts_lang=${encodeURIComponent(i18n.lang)}; path=/; SameSite=Lax; max-age=31536000`;
  document.documentElement.lang = data.meta.html_lang || i18n.lang;
  document.title = t('app.title');
  $$('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$('[data-i18n-title]').forEach((el) => { el.title = t(el.dataset.i18nTitle); });
  const sel = $('#langSel');
  sel.innerHTML = i18n.languages.map((l) => `<option value="${esc(l.code)}" ${l.code === i18n.lang ? 'selected' : ''}>${esc(l.name)}</option>`).join('');
  sel.onchange = () => { store.set('lang', sel.value); location.reload(); };
}

const RATINGS = ['general', 'sensitive', 'questionable', 'explicit'];
const STATUSES = ['pending', 'queued', 'processing', 'done', 'error'];
const ratingName = (r) => t(`rating.${r}`);
const statusName = (s) => t(`status.${s}`);

const state = {
  system: null,
  profiles: [],
  project: null,
  images: [],
  selected: new Set(),
  filter: { search: '', status: '', rating: '', blocks: false, frames: false },
  sideTab: store.get('sideTab', 'settings'),
  pollTimer: null,
  jobId: null,
};

/* ---------------------------------------------------------------- API */
// 422（FastAPI 的欄位驗證錯誤）的 detail 是清單：欄位名稱換成表單上的標籤（沒有的照原名），錯誤類型換成各語言的句子
const FIELD_LABELS = {
  steps: 'civitai.steps', epochs: 'civitai.epochs', lr: 'civitai.lr', network_dim: 'civitai.dim', network_alpha: 'civitai.alpha',
  noise_offset: 'civitai.noise_offset', keep_tokens: 'civitai.keep_tokens', min_snr_gamma: 'civitai.min_snr',
  text_encoder_lr: 'civitai.te_lr', sample_prompts: 'civitai.samples', sample_cfg: 'civitai.sample_cfg',
  sample_strength: 'civitai.sample_strength', max_side: 'train.max_side', resolutions: 'train.resolutions',
  repeats: 'export.repeats', name: 'train.name', instructions: 'refine.instructions', port: 'smb.port',
};
const VALID_TYPES = {
  missing: 'missing', greater_than_equal: 'ge', greater_than: 'gt', less_than_equal: 'le', less_than: 'lt',
  literal_error: 'choice', enum: 'choice', int_parsing: 'int', int_type: 'int', int_from_float: 'int',
  float_parsing: 'number', float_type: 'number', bool_parsing: 'bool', bool_type: 'bool',
  string_too_long: 'text_max', string_too_short: 'text_min', too_long: 'list_max', too_short: 'list_min', json_invalid: 'json',
};
/** 錯誤回應的 detail → 給使用者看的文字（一般是後端翻好的句子，422 是欄位清單）。 */
function errorText(detail) {
  if (typeof detail === 'string') return detail;
  if (!Array.isArray(detail)) return detail == null ? '' : JSON.stringify(detail);
  return detail.map((d) => {
    const name = [...(d.loc || [])].reverse().find((x) => typeof x === 'string' && !['body', 'query', 'path'].includes(x));
    const field = name ? (FIELD_LABELS[name] ? t(FIELD_LABELS[name]) : name) : t('valid.value');
    const c = d.ctx || {};
    const key = VALID_TYPES[d.type];
    if (!key) return t('valid.invalid', { field, error: d.msg || d.type || '' });
    const n = c.ge ?? c.gt ?? c.le ?? c.lt ?? c.max_length ?? c.min_length ?? '';
    const choices = String(c.expected ?? '').split(/,\s*|\s+or\s+/).join(', ');  // "'a', 'b' or 'c'" → "'a', 'b', 'c'"
    return t(`valid.${key}`, { field, n, choices });
  }).join(t('valid.sep'));
}

let keyPrompt = null;
async function api(path, { method = 'GET', body, form } = {}) {
  const opts = { method, headers: { 'X-Lang': i18n.lang } };
  if (form) opts.body = form;
  else if (body !== undefined) { opts.body = JSON.stringify(body); opts.headers['Content-Type'] = 'application/json'; }
  let res;
  try { res = await fetch('/api' + path, opts); } catch (e) {
    // 伺服器停止或網路中斷：瀏覽器只給英文的 "Failed to fetch"
    throw Object.assign(new Error(t('common.server_unreachable', { error: e.message })), { status: 0, unreachable: true });
  }
  if (res.status === 401) { await askApiKey(); return api(path, { method, body, form }); }
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); msg = errorText(j.detail) || msg; } catch { /* 非 JSON */ }
    throw Object.assign(new Error(msg), { status: res.status });
  }
  const ct = res.headers.get('content-type') || '';
  return ct.includes('json') ? res.json() : res.text();
}

function askApiKey() {
  if (keyPrompt) return keyPrompt;
  keyPrompt = new Promise((resolve) => {
    const m = modal({
      title: t('apikey.title'),
      body: `<p class="muted">${th('apikey.desc_html')}</p>
             <input type="password" id="apiKeyInput" placeholder="API_KEY" autofocus>`,
      closable: false,
      actions: [{ label: t('common.ok'), primary: true, onClick: (close) => {
        const v = $('#apiKeyInput').value.trim();
        if (!v) return;
        document.cookie = `lts_key=${encodeURIComponent(v)}; path=/; SameSite=Lax; max-age=31536000`;
        close(); keyPrompt = null; resolve();
      } }],
    });
    $('#apiKeyInput', m.el).addEventListener('keydown', (e) => { if (e.key === 'Enter') $('.modal-foot .primary', m.el).click(); });
  });
  return keyPrompt;
}

function uploadXHR(url, files, paths, onProgress) {
  return new Promise((resolve, reject) => {
    const fd = new FormData();
    files.forEach((f, i) => { fd.append('files', f, f.name); fd.append('paths', paths[i] || f.name); });
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.setRequestHeader('X-Lang', i18n.lang);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded, e.total);
    xhr.onload = async () => {
      if (xhr.status === 401) { await askApiKey(); resolve(uploadXHR(url, files, paths, onProgress)); return; }
      if (xhr.status >= 400) {
        let m = `${xhr.status} ${xhr.statusText}`;
        try { m = errorText(JSON.parse(xhr.responseText).detail) || m; } catch { /* 非 JSON */ }
        reject(Object.assign(new Error(m), { status: xhr.status })); return;
      }
      resolve(JSON.parse(xhr.responseText));
    };
    xhr.onerror = () => reject(Object.assign(new Error(t('common.server_unreachable', { error: t('common.network_error') })), { status: 0, unreachable: true }));
    xhr.send(fd);
  });
}

/* ---------------------------------------------------------------- UI helpers */
function toast(msg, type = 'info', ms = 3500) {
  const el = h(`<div class="toast ${type}">${esc(msg)}</div>`);
  $('#toasts').append(el);
  setTimeout(() => el.remove(), ms);
  return el;
}

function modal({ title, body = '', actions = [], size = '', closable = true, onClose } = {}) {
  const el = h(`<div class="modal-backdrop"><div class="modal ${size}">
      <div class="modal-head"><h3>${esc(title)}</h3>${closable ? '<button class="icon-btn" data-x>✕</button>' : ''}</div>
      <div class="modal-body"></div><div class="modal-foot"></div></div></div>`);
  const bodyEl = $('.modal-body', el);
  if (typeof body === 'string') bodyEl.innerHTML = body; else bodyEl.append(body);
  let closed = false;
  const close = () => { if (closed) return; closed = true; el.remove(); document.removeEventListener('keydown', onKey); onClose && onClose(); };
  const onKey = (e) => { if (e.key === 'Escape' && closable && el === $('#modalRoot').lastElementChild) close(); };
  document.addEventListener('keydown', onKey);
  if (closable) {
    $('[data-x]', el).onclick = close;
    el.addEventListener('mousedown', (e) => { if (e.target === el) close(); });
  }
  for (const a of actions) {
    const b = h(`<button class="btn ${a.primary ? 'primary' : ''} ${a.danger ? 'danger' : ''}">${esc(a.label)}</button>`);
    b.onclick = async () => {
      b.disabled = true;
      try { await a.onClick(close, el); } catch (e) { toast(e.message, 'err'); } finally { b.disabled = false; }
    };
    $('.modal-foot', el).append(b);
  }
  $('#modalRoot').append(el);
  setTimeout(() => { const f = $('[autofocus]', el); f && f.focus(); }, 30);
  return { el, close };
}

/** message 為純文字，會被跳脫。 */
function confirmBox(message, { ok = t('common.ok'), danger = false } = {}) {
  return new Promise((resolve) => {
    modal({
      title: t('common.confirm_title'), body: `<p>${esc(message)}</p>`, onClose: () => resolve(false),
      actions: [
        { label: t('common.cancel'), onClick: (close) => close() },
        { label: ok, primary: !danger, danger, onClick: (close) => { resolve(true); close(); } },
      ],
    });
  });
}

function promptBox(title, label, value = '', placeholder = '') {
  return new Promise((resolve) => {
    let done = false;
    const m = modal({
      title,
      body: `<div class="field"><div class="lbl">${esc(label)}</div><input type="text" id="promptInput" value="${esc(value)}" placeholder="${esc(placeholder)}" autofocus></div>`,
      onClose: () => { if (!done) resolve(null); },
      actions: [
        { label: t('common.cancel'), onClick: (close) => close() },
        { label: t('common.ok'), primary: true, onClick: (close) => { done = true; resolve($('#promptInput', m.el).value); close(); } },
      ],
    });
    $('#promptInput', m.el).addEventListener('keydown', (e) => { if (e.key === 'Enter') $('.modal-foot .primary', m.el).click(); });
  });
}

function dropdown(anchor, items) {
  document.querySelectorAll('.menu').forEach((m) => m.remove());
  const menu = h('<div class="menu"></div>');
  for (const it of items) {
    if (it === '-') { menu.append(h('<hr>')); continue; }
    if (it.info) { menu.append(h(`<div class="menu-info ${it.cls || ''}">${esc(it.info)}</div>`)); continue; }
    const b = h(`<button>${esc(it.label)}${it.help ? `<small>${esc(it.help)}</small>` : ''}</button>`);
    b.disabled = !!it.disabled;
    b.onclick = () => { menu.remove(); it.onClick(); };
    menu.append(b);
  }
  anchor.closest('.dropdown').append(menu);
  // 選單預設對齊按鈕右緣；超出畫面左右邊時（手機上按鈕在畫面中間或換行）移回畫面內，比畫面寬時縮成畫面寬
  const vw = document.documentElement.clientWidth, pad = 8;
  if (menu.offsetWidth > vw - pad * 2) { menu.style.minWidth = '0'; menu.style.width = `${vw - pad * 2}px`; }
  const r = menu.getBoundingClientRect();
  const shift = r.left < pad ? pad - r.left : r.right > vw - pad ? vw - pad - r.right : 0;
  if (shift) {
    menu.style.left = `${r.left + shift - menu.offsetParent.getBoundingClientRect().left}px`;
    menu.style.right = 'auto';
  }
  // 比畫面下緣還長的選單改成可以捲動（按鈕太靠近下緣、放不下時維持原樣，捲動頁面即可）
  const room = document.documentElement.clientHeight - r.top - pad;
  if (menu.offsetHeight > room && room >= 200) { menu.style.maxHeight = `${room}px`; menu.style.overflowY = 'auto'; }
  setTimeout(() => document.addEventListener('click', function off(e) {
    if (!menu.contains(e.target)) { menu.remove(); document.removeEventListener('click', off); }
  }), 0);
}

function copyText(text) {
  navigator.clipboard?.writeText(text).then(() => toast(t('common.copied'), 'ok', 1500), () => toast(t('common.copy_failed'), 'err'));
}

const ratingBadge = (r) => (r ? `<span class="badge r-${esc(r)}">${esc(ratingName(r))}</span>` : '');
const profileOf = (key) => state.profiles.find((p) => p.key === key) || { name: key };
const onOff = (v) => t(v ? 'common.on' : 'common.off');

/* ---------------------------------------------------------------- 系統狀態 */
async function loadSystem() {
  [state.system, state.profiles] = await Promise.all([api('/system'), api('/profiles')]);
  renderSysStatus();
}

/** 右上角的 WD14 / VLM 狀態：dot = 狀態點的 class，text = 顯示文字，help = 說明（VLM 的錯誤訊息等） */
function sysSummary() {
  const s = state.system;
  const gpu = s.wd14.available_providers.includes('CUDAExecutionProvider');
  const v = s.vlm;
  const sleeping = !!v.sleep?.sleeping;
  return [
    { dot: gpu ? 'ok' : 'warn', text: t(gpu ? 'sys.wd14_gpu' : 'sys.wd14_cpu'), help: t('sys.wd14_title') },
    { dot: sleeping ? '' : v.available ? 'ok' : v.backend === 'none' ? '' : 'err',
      text: `VLM · ${v.backend === 'none' ? t('sys.vlm_off') : (v.model || v.backend)}${sleeping ? ` · ${t('vram.sleeping_short')}` : ''}`,
      help: v.message || '' },
  ];
}

// 手機 / 平板（和 style.css 的斷點相同）：右上角只放狀態點和 ▾，狀態文字移到選單裡
const compactSys = () => window.matchMedia('(max-width: 980px)').matches;

// 狀態每 15 / 60 秒更新一次：只改有變的地方，VRAM 按鈕和它的選單不重建。
// 重建的話，剛好在按的那一下會落空，正在等 /gpu 的選單會掛在已經被換掉的按鈕上而不出現，打開的選單也會不見
let sysPills = '';
function renderSysStatus() {
  if (!state.system) return;
  const sum = sysSummary();
  const box = $('#sysStatus');
  let btn = $('#vramBtn');
  if (!btn) {
    box.innerHTML = `<span class="dropdown"><button class="pill pill-btn" id="vramBtn"><span class="sys-dots" aria-hidden="true">${
      sum.map(() => '<span class="dot"></span>').join('')}</span><span class="sys-vram"></span> ▾</button></span>`;
    sysPills = '';
    btn = $('#vramBtn');
    btn.onclick = (e) => { e.stopPropagation(); vramMenu(e.currentTarget, compactSys()); };
  }
  const pills = sum.map((x) => `<span class="pill sys-full" title="${esc(x.help)}"><span class="dot ${x.dot}"></span>${esc(x.text)}</span>`).join('');
  if (pills !== sysPills) {
    box.querySelectorAll('.sys-full').forEach((n) => n.remove());
    btn.closest('.dropdown').insertAdjacentHTML('beforebegin', pills);
    sysPills = pills;
  }
  // 按鈕裡的元素不換掉，只改狀態點的 class 和文字：按下去的瞬間狀態剛好變了，這一下也不會落空
  btn.querySelectorAll('.sys-dots .dot').forEach((d, i) => { d.className = `dot ${sum[i]?.dot || ''}`.trim(); });
  btn.querySelector('.sys-vram').textContent = t('vram.button');
  btn.title = t('vram.button_help');
}

/* ---------------------------------------------------------------- VRAM：WD14 釋放 / 載入、JoyCaption 休眠 / 喚醒 */
const gb = (mb) => (mb / 1024).toFixed(1);

async function vramMenu(anchor, withStatus = false) {
  if (anchor.classList.contains('loading')) return;  // 還在讀取：連按不重複送
  anchor.classList.add('loading');  // 讀取中的游標，按下去馬上看得到有反應
  let g;
  try { g = await api('/gpu'); } catch (e) { toast(e.message, 'err'); return; } finally { anchor.classList.remove('loading'); }
  if (!anchor.isConnected) anchor = $('#vramBtn');  // 讀取時標題列被重畫過（例如切換語言）
  if (!anchor) return;
  const items = [];
  if (withStatus && state.system) {  // 精簡版：右上角看不到的 WD14 / VLM 狀態放在選單最上面
    for (const x of sysSummary()) {
      items.push({ info: x.text, cls: x.dot });
      if (x.dot === 'err' && x.help) items.push({ info: x.help });  // VLM 連不上的原因
    }
    items.push('-');
  }
  if (g.memory) items.push({ info: t('vram.memory', { used: gb(g.memory.used_mb), total: gb(g.memory.total_mb) }) });
  const wd = g.wd14.loaded;
  const device = wd.some((m) => m.providers.includes('CUDAExecutionProvider')) ? 'GPU' : 'CPU';
  items.push(wd.length
    ? { info: t('vram.wd14_loaded', { models: wd.map((m) => m.repo_id.split('/').pop()).join(', '), device }), cls: 'ok' }
    : { info: t('vram.wd14_unloaded') });
  items.push(wd.length
    ? { label: t('vram.wd14_release'), help: t(g.busy ? 'vram.busy' : 'vram.wd14_release_help'), disabled: g.busy,
      onClick: () => vramAction('release_wd14') }
    : { label: t('vram.wd14_load'), help: t('vram.wd14_load_help'),
      onClick: () => vramAction('load_wd14', { model: state.project?.settings?.wd14_model || null }) });
  const w2x = g.waifu2x.loaded;
  const w2xDevice = w2x.some((m) => m.providers.includes('CUDAExecutionProvider')) ? 'GPU' : 'CPU';
  items.push(w2x.length ? { info: t('vram.w2x_loaded', { n: w2x.length, device: w2xDevice }), cls: 'ok' } : { info: t('vram.w2x_unloaded') });
  if (w2x.length) items.push({ label: t('vram.w2x_release'), help: t(g.busy ? 'vram.busy' : 'vram.w2x_release_help'), disabled: g.busy,
    onClick: () => vramAction('release_waifu2x') });
  const ccip = g.ccip.loaded;
  const ccipDevice = ccip.some((m) => m.providers.includes('CUDAExecutionProvider')) ? 'GPU' : 'CPU';
  items.push(ccip.length ? { info: t('vram.ccip_loaded', { n: ccip.length, device: ccipDevice }), cls: 'ok' } : { info: t('vram.ccip_unloaded') });
  if (ccip.length) items.push({ label: t('vram.ccip_release'), help: t(g.busy ? 'vram.busy' : 'vram.ccip_release_help'), disabled: g.busy,
    onClick: () => vramAction('release_ccip') });
  if (g.forge?.configured) {  // Forge 是別的服務：訓練前不會自動卸載，要用時在這裡手動按
    items.push('-');
    items.push(g.forge.available ? { label: t('vram.forge_unload'), help: t('vram.forge_unload_help'), onClick: () => vramAction('unload_forge') }
      : { info: t('vram.forge_offline'), cls: 'warn' });
  }
  items.push('-');
  const v = g.vlm;
  if (v.backend !== 'openai') items.push({ info: t('vram.vlm_not_local') });
  else if (v.online === false) items.push({ info: t('vram.vlm_offline'), cls: 'warn' });
  else if (!v.supported) items.push({ info: t('vram.vlm_unsupported'), cls: 'warn' });
  else if (v.sleeping) {
    const lv = v.slept_level === 2 ? '_2' : ''; // 依當初的休眠等級說明
    items.push({ info: t(`vram.vlm_sleeping${lv}`, { model: v.model }) });
    items.push({ label: t('vram.vlm_wake'), help: t(`vram.vlm_wake_help${lv}`), onClick: () => vramAction('wake_vlm') });
  } else {
    items.push({ info: t('vram.vlm_awake', { model: v.model }), cls: 'ok' });
    items.push({ label: t('vram.vlm_sleep'), help: t(g.busy ? 'vram.busy' : `vram.vlm_sleep_help${v.sleep_level === 2 ? '_2' : ''}`), disabled: g.busy,
      onClick: () => vramAction('sleep_vlm') });
  }
  // 休眠方式：1 = 權重留在系統記憶體（喚醒快）；2 = 連系統記憶體一起釋放（喚醒要重新讀模型）
  if (v.backend === 'openai' && v.supported) {
    const other = v.sleep_level === 2 ? 1 : 2;
    items.push({ info: t('vram.vlm_level', { level: t(`vram.vlm_level_${v.sleep_level}`) }) });
    items.push({ label: t(`vram.vlm_level_use_${other}`), help: t(`vram.vlm_level_use_${other}_help`), onClick: () => vramSetLevel(other, v) });
  }
  items.push('-');
  items.push({ info: t('vram.auto_note') });
  dropdown(anchor, items);
}

async function vramSetLevel(level, v) {
  try {
    await api('/gpu', { method: 'PATCH', body: { vlm_sleep_level: level } });
  } catch (e) { toast(e.message, 'err'); return; }
  // 已經在休眠的不變：醒來時依當初的等級喚醒
  const later = v.sleeping && (v.slept_level || 1) !== level;
  // 第 1 級休眠時 vLLM 配置的系統記憶體（pinned memory）不會還回去，要重啟容器
  toast(`${t('vram.vlm_level_saved', { level: t(`vram.vlm_level_${level}`) })}${later ? ` ${t('vram.vlm_level_next')}` : ''}${level === 2 ? ` ${t('vram.vlm_level_restart')}` : ''}`, 'ok', 10000);
}

async function vramAction(action, body = {}) {
  const busy = toast(t(`vram.doing_${action}`), 'info', 600000);
  try {
    const g = await api(`/gpu/${action}`, { method: 'POST', body });
    busy.remove();
    toast(`${t(`vram.done_${action}`)}${g.memory ? ` ${t('vram.memory_now', { used: gb(g.memory.used_mb), total: gb(g.memory.total_mb) })}` : ''}`, 'ok', 6000);
  } catch (e) {
    busy.remove();
    toast(e.message, 'err', 10000);
  }
  api('/system').then((s) => { state.system = s; renderSysStatus(); }).catch(() => {});
}

/* ---------------------------------------------------------------- Router */
async function route() {
  stopPolling();
  clearTimeout(state.civitaiTimer);
  $('#modalRoot').innerHTML = '';
  const parts = (location.hash || '#/').slice(2).split('/');
  const nav = parts[0] === 'p' ? 'projects' : parts[0] || 'projects';
  clearTimeout(fd.timer);
  $$('.nav a').forEach((a) => a.classList.toggle('active', a.dataset.nav === nav));
  try {
    if (parts[0] === 'p' && parts[1]) {
      await renderProject(parts[1]);
      if (parts[2] === 'civitai') {  // 從首頁的訓練進度點進來
        history.replaceState(null, '', `#/p/${parts[1]}`);
        civitaiDialog({ focusRuns: true });
      }
      return;
    }
    if (parts[0] === 'finder') return parts[1] ? await renderFinder(parts[1]) : await renderFinderList();
    if (parts[0] === 'train') return parts[1] ? await renderTrain(parts[1]) : await renderTrainList();
    if (parts[0] === 'guide') return await renderGuide(parts[1]);
    if (parts[0] === 'api') return renderApi();
    return await renderProjects();
  } catch (e) {
    $('#view').innerHTML = `<section class="page"><div class="alert err">${esc(e.message)}</div></section>`;
  }
}

/* ================================================================ 專案列表 */
async function renderProjects() {
  const view = $('#view');
  view.innerHTML = `<section class="page">
    <div class="page-head"><h1>${esc(t('projects.title'))}</h1><span class="spacer"></span><button class="btn primary" id="newProj">${esc(t('projects.new'))}</button></div>
    <div id="cvActive"></div>
    <div id="projWrap"><div class="empty">${esc(t('common.loading'))}</div></div></section>`;
  $('#newProj').onclick = newProjectDialog;
  renderActiveTrainings();
  const list = await api('/projects');
  const wrap = $('#projWrap');
  const steps = [1, 2, 3, 4].map((n) => `<div class="step"><span class="n">${n}</span><b>${esc(t(`projects.step${n}_title`))}</b><small>${esc(t(`projects.step${n}_desc`))}</small></div>`).join('');
  const hero = `<div class="hero"><h2>${esc(t('projects.hero_title'))}</h2><p class="muted">${esc(t('projects.hero_desc'))}</p><div class="steps">${steps}</div></div>`;
  if (!list.length) {
    wrap.innerHTML = `${hero}<div class="empty">${esc(t('projects.empty'))}</div>`;
    return;
  }
  wrap.innerHTML = (list.length < 3 ? hero : '') + '<div class="proj-grid"></div>';
  const grid = $('.proj-grid', wrap);
  for (const p of list) {
    const pct = p.image_count ? Math.round((p.done_count / p.image_count) * 100) : 0;
    grid.append(h(`<a class="proj-card" href="#/p/${p.id}" data-pid="${p.id}">
      <div class="cover" ${p.cover_id ? `style="background-image:url('/api/images/${p.cover_id}/thumb')"` : ''}>${p.cover_id ? '' : '◇'}</div>
      <div class="meta">
        <h3>${esc(p.name)}</h3>
        <div class="sub">${esc(p.profile_name)}</div>
        <div class="row" style="font-size:12.5px">
          ${p.settings.trigger ? `<span class="badge accent">${esc(p.settings.trigger)}</span>` : ''}
          <span class="badge cv-badge" hidden></span>
          <span class="muted grow" style="text-align:right">${esc(t('projects.tagged_count', { done: p.done_count, total: p.image_count }))}</span>
        </div>
        <div class="progress"><i style="width:${pct}%"></i></div>
      </div></a>`));
  }
  markProjectCards();
}

/* 首頁：所有專案中正在 Civitai 訓練的任務（與最近 24 小時內結束的） */
function activeRunHTML(run) {
  const st = civitaiRunStatus(run);
  const cls = st === 'succeeded' ? 'ok' : ['failed', 'expired', 'canceled'].includes(st) ? 'err' : 'warn';
  const done = st === 'succeeded' ? t('civitai.finished_ok') : st === 'failed' ? t('civitai.finished_fail')
    : civitaiCanceling(run) ? civitaiCancelNote(run) : '';
  return `<a class="cv-run cv-active-item" href="#/p/${esc(run.project_id)}/civitai">
    <div class="cv-run-head"><span class="badge"><span class="dot ${cls}"></span>${esc(civitaiRunLabel(run))}</span>
      <b>${esc(run.project_name)}</b>
      <span class="muted">${esc(civitaiTypeOf(run.ecosystem)?.label || run.ecosystem)} · ${esc(t('civitai.images', { n: run.image_count }))}
      · ${esc(new Date(run.created_at * 1000).toLocaleString(i18n.lang))}</span></div>
    ${done ? `<div class="muted" style="margin-top:6px;font-size:13px">${esc(done)}</div>` : civitaiProgressHTML(run)}
  </a>`;
}

function markProjectCards() {
  $$('.proj-card[data-pid]').forEach((card) => {
    const run = (state.activeRuns || []).find((r) => r.project_id === card.dataset.pid && CIVITAI_ACTIVE.includes(civitaiRunStatus(r)));
    const badge = $('.cv-badge', card);
    const pct = run?.summary?.progress?.percent;
    badge.hidden = !run;
    badge.textContent = !run ? '' : `☁ ${civitaiCanceling(run) ? t('civitai.st_canceling')
      : pct != null ? t('civitai.badge_pct', { pct: Math.floor(pct) }) : t('civitai.badge_active')}`;
  });
}

async function renderActiveTrainings() {
  clearTimeout(state.civitaiTimer);
  let runs;
  try { runs = await api('/civitai/active'); } catch { return; }
  const box = $('#cvActive');
  if (!box) return;  // 已離開首頁
  state.activeRuns = runs;
  box.innerHTML = runs.length ? `<div class="cv-active"><h2>☁ ${esc(t('civitai.active_title'))}</h2>${runs.map(activeRunHTML).join('')}</div>` : '';
  markProjectCards();
  if (runs.some((r) => CIVITAI_ACTIVE.includes(civitaiRunStatus(r)))) state.civitaiTimer = setTimeout(renderActiveTrainings, 15000);
}

/* 專案頁：Civitai 按鈕上顯示這個專案的訓練進度 */
async function updateCivitaiButton() {
  clearTimeout(state.civitaiTimer);
  const pid = state.project?.id;
  if (!$('#btnCivitai') || !pid) return;
  let runs;
  try { runs = await api('/civitai/active'); } catch { return; }
  const btn = $('#btnCivitai');
  if (!btn || state.project?.id !== pid) return;
  const run = runs.find((r) => r.project_id === pid && CIVITAI_ACTIVE.includes(civitaiRunStatus(r)));
  const pct = run?.summary?.progress?.percent;
  btn.innerHTML = `☁ ${esc(t('ws.civitai'))}${run ? ` <span class="badge accent">${esc(civitaiCanceling(run) ? t('civitai.st_canceling')
    : pct != null ? t('civitai.badge_pct', { pct: Math.floor(pct) }) : t('civitai.badge_active'))}</span>` : ''}`;
  if (run && !$('#cvRuns')) state.civitaiTimer = setTimeout(updateCivitaiButton, 30000);
}

function profileSelectHTML(id, selected) {
  const families = [...new Set(state.profiles.map((p) => p.family))];
  return `<select id="${id}">${families.map((fam) => `<optgroup label="${esc(t(`family.${fam}`))}">${
    state.profiles.filter((p) => p.family === fam).map((p) => `<option value="${p.key}" ${p.key === selected ? 'selected' : ''}>${esc(p.name)}</option>`).join('')
  }</optgroup>`).join('')}</select>`;
}

function newProjectDialog() {
  const lt = state.system.lora_types;
  const body = h(`<div>
    <div class="field"><div class="lbl">${esc(t('newproj.name'))}</div><input type="text" id="npName" placeholder="${esc(t('newproj.name_ph'))}" autofocus></div>
    <div class="field"><div class="lbl">${esc(t('newproj.base_model'))}</div>${profileSelectHTML('npProfile', 'illustrious')}<div class="help" id="npProfileHelp"></div></div>
    <div class="field"><div class="lbl">${esc(t('newproj.lora_type'))}</div><div class="choice-grid">
      ${Object.entries(lt).map(([k, v], i) => `<label class="choice"><input type="radio" name="npType" value="${k}" ${i === 0 ? 'checked' : ''}><b>${esc(v.name)}</b><small class="muted">${esc(v.desc)}</small></label>`).join('')}
    </div></div>
    <div class="row">
      <div class="field grow"><div class="lbl">${esc(t('newproj.trigger'))}</div><input type="text" id="npTrigger" placeholder="${esc(t('newproj.trigger_ph'))}"></div>
      <div class="field grow"><div class="lbl">${esc(t('newproj.class_word'))}</div><input type="text" id="npClass" placeholder="1girl / woman / style"></div>
    </div></div>`);
  const upd = () => { const p = profileOf($('#npProfile', body).value); $('#npProfileHelp', body).textContent = t('newproj.profile_hint', { summary: p.summary, base: p.civitai_base }); };
  $('#npProfile', body).onchange = upd; upd();
  modal({
    title: t('newproj.title'), body, size: 'mid',
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('common.create'), primary: true, onClick: async (close) => {
        const p = await api('/projects', { method: 'POST', body: {
          name: $('#npName', body).value, profile: $('#npProfile', body).value,
          lora_type: $('input[name=npType]:checked', body).value,
          trigger: $('#npTrigger', body).value, class_word: $('#npClass', body).value,
        } });
        close(); location.hash = `#/p/${p.id}`;
      } },
    ],
  });
}

/* ================================================================ 專案工作區 */
async function renderProject(pid) {
  const [project, images] = await Promise.all([api(`/projects/${pid}`), api(`/projects/${pid}/images`)]);
  state.project = project;
  state.images = images;
  state.selected.clear();
  const view = $('#view');
  view.innerHTML = `<section class="workspace">
    <div class="ws-head">
      <a href="#/" class="btn ghost" title="${esc(t('ws.back'))}">←</a>
      <div class="ws-title"><h1 id="projName" title="${esc(t('ws.rename_hint'))}"></h1><div class="badges" id="projBadges"></div></div>
      <div class="ws-actions">
        <button class="btn" id="btnFiles">${esc(t('ws.upload_images'))}</button>
        <button class="btn" id="btnFolder">${esc(t('ws.upload_folder'))}</button>
        <div class="dropdown"><button class="btn" id="btnMoreImport">${esc(t('ws.more_import'))} ▾</button></div>
        <div class="dropdown split"><button class="btn primary" id="btnTag">▶ ${esc(t('ws.tag_remaining'))}</button><button class="btn primary" id="btnTagMenu">▾</button></div>
        <div class="dropdown"><button class="btn" id="btnAi" title="${esc(t('ai.button_help'))}">✦ ${esc(t('ai.button'))} ▾</button></div>
        <button class="btn" id="btnExport">⬇ ${esc(t('ws.export'))}</button>
        <button class="btn" id="btnCivitai">☁ ${esc(t('ws.civitai'))}</button>
        <button class="btn" id="btnLocalTrain">⚙ ${esc(t('ws.local_train'))}</button>
        <div class="dropdown"><button class="icon-btn" id="btnProjMenu" title="${esc(t('ws.project_menu'))}">⋯</button></div>
      </div>
    </div>
    <div class="jobbar hidden" id="jobBar"></div>
    <div class="ws-body">
      <aside class="side">
        <div class="tabs">
          <button data-tab="settings">${esc(t('ws.tab_settings'))}</button><button data-tab="stats">${esc(t('ws.tab_stats'))}</button><button data-tab="guide">${esc(t('ws.tab_guide'))}</button>
        </div>
        <div class="tab-body" id="sideBody"></div>
      </aside>
      <div class="main" id="mainArea">
        <div class="toolbar">
          <label class="check" title="${esc(t('ws.select_all'))}"><input type="checkbox" id="selAll"></label>
          <input type="search" id="fSearch" placeholder="${esc(t('ws.search_ph'))}" title="${esc(t('ws.search_help'))}">
          <select id="fStatus"><option value="">${esc(t('ws.all_status'))}</option>${STATUSES.map((k) => `<option value="${k}">${esc(statusName(k))}</option>`).join('')}</select>
          <select id="fRating"><option value="">${esc(t('ws.all_ratings'))}</option>${RATINGS.map((k) => `<option value="${k}">${esc(ratingName(k))}</option>`).join('')}<option value="none">${esc(t('rating.none'))}</option></select>
          <div class="dropdown"><button class="btn sm" id="btnFrames" title="${esc(t('frames.button_help'))}"></button></div>
          <button class="btn sm" id="btnUpscale" title="${esc(t('upscale.button_help'))}"></button>
          <label class="check" title="${esc(t('ws.blur_help'))}"><input type="checkbox" id="fBlur"> ${esc(t('ws.blur'))}</label>
          <input type="range" id="fSize" min="130" max="340" step="10" style="width:100px" title="${esc(t('ws.thumb_size'))}">
          <span class="count" id="galCount"></span>
        </div>
        <div class="bulkbar hidden" id="bulkBar"></div>
        <div class="gallery" id="gallery"></div>
      </div>
    </div></section>`;

  renderProjectHead();
  const f = state.filter;
  f.search = ''; f.status = ''; f.rating = ''; f.blocks = false; f.frames = false;
  $('#fSearch').oninput = debounce((e) => { f.search = e.target.value; renderGallery(); }, 200);
  $('#fStatus').onchange = (e) => { f.status = e.target.value; renderGallery(); };
  $('#fRating').onchange = (e) => { f.rating = e.target.value; renderGallery(); };
  $('#btnFrames').onclick = (e) => framesMenu(e.currentTarget);
  $('#btnUpscale').onclick = () => upscaleDialog();
  $('#fBlur').checked = store.get('blur', true);
  $('#fBlur').onchange = (e) => { store.set('blur', e.target.checked); $('#gallery').classList.toggle('blur-nsfw', e.target.checked); };
  $('#gallery').classList.toggle('blur-nsfw', $('#fBlur').checked);
  $('#fSize').value = store.get('cardSize', 190);
  const setSize = (v) => { document.documentElement.style.setProperty('--card-size', v + 'px'); store.set('cardSize', +v); };
  setSize($('#fSize').value);
  $('#fSize').oninput = (e) => setSize(e.target.value);
  $('#selAll').onchange = (e) => {
    const ids = filteredImages().map((i) => i.id);
    if (e.target.checked) ids.forEach((id) => state.selected.add(id)); else state.selected.clear();
    renderGallery();
  };

  $('#btnFiles').onclick = () => $('#fileInput').click();
  $('#btnFolder').onclick = () => $('#folderInput').click();
  $('#fileInput').onchange = (e) => { uploadFiles([...e.target.files].map((x) => [x, x.name])); e.target.value = ''; };
  $('#folderInput').onchange = (e) => { uploadFiles([...e.target.files].map((x) => [x, x.webkitRelativePath || x.name])); e.target.value = ''; };
  $('#btnMoreImport').onclick = (e) => dropdown(e.currentTarget, [
    { label: t('menu.import_zip'), help: t('menu.import_zip_help'), onClick: () => $('#fileInput').click() },
    { label: t('menu.import_server'), help: t('menu.import_server_help'), onClick: serverImportDialog },
    { label: t('menu.import_url'), help: t('menu.import_url_help'), onClick: urlImportDialog },
    { label: t('smb.menu'), help: t('smb.menu_help_project'), onClick: () => smbDialog({ kind: 'project', projectId: state.project.id }) },
  ]);
  $('#btnTag').onclick = () => startTagging({ only_untagged: true });
  $('#btnTagMenu').onclick = (e) => dropdown(e.currentTarget, [
    { label: t('menu.tag_remaining'), help: t('menu.tag_remaining_help'), onClick: () => startTagging({ only_untagged: true }) },
    { label: t('menu.tag_selected'), help: t('menu.tag_selected_help'), onClick: () => tagSelected() },
    { label: t('menu.retag_all'), help: t('menu.retag_all_help'), onClick: async () => { if (await confirmBox(t('menu.retag_all_confirm'))) startTagging({}); } },
  ]);
  $('#btnExport').onclick = exportDialog;
  $('#btnCivitai').onclick = () => civitaiDialog();
  $('#btnLocalTrain').onclick = () => localTrainDialog().catch((e) => toast(e.message, 'err', 8000));
  updateCivitaiButton();
  $('#btnAi').onclick = (e) => {
    const sel = state.selected.size ? [...state.selected] : null;
    dropdown(e.currentTarget, [
      { label: t('ai.menu'), help: t('ai.menu_help'), onClick: () => aiTagDialog(sel) },
      { label: t('refine.menu'), help: t('refine.menu_help'), onClick: () => refineDialog(sel) },
      { label: t('refine.undo_all'), help: t('refine.undo_help'), onClick: () => undoRefine(sel) },
    ]);
  };
  $('#btnProjMenu').onclick = (e) => dropdown(e.currentTarget, [
    { label: t('menu.rename'), onClick: renameProject },
    { label: t('menu.copy_api'), help: t('menu.copy_api_help'), onClick: () => copyText(`curl ${location.origin}/api/projects/${state.project.id}/captions`) },
    '-',
    { label: t('menu.delete_project'), help: t('menu.delete_project_help'), onClick: deleteProject },
  ]);
  $('#projName').onclick = renameProject;

  setupDrop($('#mainArea'));
  $$('.tabs button').forEach((b) => { b.onclick = () => { state.sideTab = b.dataset.tab; store.set('sideTab', b.dataset.tab); renderSide(); }; });
  renderSide();
  renderGallery();
  if (project.active_job) watchJob(project.active_job.id);
  autoScanFrames(pid);
}

function renderProjectHead() {
  const p = state.project;
  const s = p.settings;
  $('#projName').textContent = p.name;
  $('#projBadges').innerHTML = `
    <span class="badge accent" title="${esc(p.profile_name)}">${esc(p.profile_name)}</span>
    <span class="badge">${esc(state.system.lora_types[s.lora_type]?.name || s.lora_type)}</span>
    <span class="badge">${esc(state.system.caption_modes[s.caption_mode] || s.caption_mode)}</span>
    ${s.trigger ? `<span class="badge">${esc(t('ws.trigger_badge', { trigger: s.trigger }))}</span>` : `<span class="badge r-questionable">${esc(t('ws.no_trigger'))}</span>`}`;
  const applied = (state.images || []).filter((i) => i.block_tag_applied).length;
  if (applied) {
    $('#projBadges').insertAdjacentHTML('beforeend', `<span class="badge ok" title="${esc(t('blocks.status_on', { n: applied, tag: s.block_tag }))}">${
      esc(t('blocks.head_badge', { tag: s.block_tag, n: applied }))}</span>`);
  }
  const cropped = (state.images || []).filter((i) => i.frame_cropped).length;
  if (cropped) {
    $('#projBadges').insertAdjacentHTML('beforeend', `<span class="badge ok" title="${esc(t('frames.status_crop', { n: cropped }))}">${
      esc(t('frames.head_crop', { n: cropped }))}</span>`);
  }
  const framed = (state.images || []).filter((i) => i.frame_tag_applied).length;
  if (framed) {
    $('#projBadges').insertAdjacentHTML('beforeend', `<span class="badge ok" title="${esc(t('frames.status_on', { n: framed, tag: s.frame_tag }))}">${
      esc(t('frames.head_badge', { tag: s.frame_tag, n: framed }))}</span>`);
  }
}

async function renameProject() {
  const name = await promptBox(t('project.rename_title'), t('project.rename_label'), state.project.name);
  if (name === null || !name.trim()) return;
  state.project = await api(`/projects/${state.project.id}`, { method: 'PATCH', body: { name } });
  renderProjectHead();
}

async function deleteProject() {
  if (!await confirmBox(t('project.delete_confirm', { name: state.project.name }), { ok: t('common.delete'), danger: true })) return;
  await api(`/projects/${state.project.id}`, { method: 'DELETE' });
  toast(t('project.deleted'), 'ok');
  location.hash = '#/';
}

async function reloadImages() {
  state.images = await api(`/projects/${state.project.id}/images`);
  const ids = new Set(state.images.map((i) => i.id));
  [...state.selected].forEach((id) => ids.has(id) || state.selected.delete(id));
  renderGallery();
  if (state.sideTab === 'stats') renderSide();
}

/* ---------------------------------------------------------------- 圖庫 */
function filteredImages() {
  const { search, status, rating, blocks, frames } = state.filter;
  const pats = search.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
  const hit = (pat, text) => {
    if (!pat.includes('*')) return text.includes(pat);
    const re = new RegExp('^' + pat.split('*').map((x) => x.replace(/[.+?^${}()|[\]\\]/g, '\\$&')).join('.*') + '$');
    return re.test(text);
  };
  return state.images.filter((i) => {
    if (status && i.status !== status) return false;
    if (rating && (rating === 'none' ? i.rating : i.rating !== rating)) return false;
    if (blocks && !i.has_blocks) return false;
    if (frames && !i.has_frame) return false;
    return pats.every((p) => i.tags.some((tg) => hit(p, tg.toLowerCase())) || hit(p, (i.nl_caption || '').toLowerCase()) || hit(p, i.original_name.toLowerCase()));
  });
}

const cardCache = new Map();
function cardFor(img) {
  const sig = [img.thumb_url, img.status, img.caption, img.rating, img.flag, img.error, img.has_blocks, img.block_tag_applied,
    img.has_frame, img.frame_tag_applied, img.frame_cropped,
    img.upscale?.at, img.refined?.at, state.selected.has(img.id)].join('|');
  const cached = cardCache.get(img.id);
  if (cached && cached.sig === sig) return cached.el;
  const el = h(`<div class="card ${state.selected.has(img.id) ? 'selected' : ''}" data-id="${img.id}" data-rating="${esc(img.rating || '')}">
      <div class="thumb"><img loading="lazy" src="${img.thumb_url}" alt=""></div>
      <div class="sel"><input type="checkbox" ${state.selected.has(img.id) ? 'checked' : ''}></div>
      <div class="tl">${img.has_blocks ? `<span class="badge blk ${img.block_tag_applied ? 'ok' : ''}" title="${esc(img.block_tag_applied
    ? t('blocks.card_applied', { tag: state.project.settings.block_tag }) : t('blocks.card_title'))}">▭${img.block_tag_applied ? '✓' : ''}</span>` : ''}${img.has_frame
    ? `<span class="badge blk ${img.frame_tag_applied || img.frame_cropped ? 'ok' : ''}" title="${esc(img.frame_cropped
      ? `${frameNote(img)}\n${cropNote(img)}` : img.frame_tag_applied
        ? t('frames.card_applied', { tag: state.project.settings.frame_tag }) : frameNote(img))}">▣${img.frame_cropped ? '✂' : img.frame_tag_applied ? '✓' : ''}</span>` : ''}${img.upscale
    ? `<span class="badge up" title="${esc(upscaledNote(img))}">${upscaledBadge(img)}</span>` : ''}${img.refined
    ? `<span class="badge ai" title="${esc(t(img.refined.kind === 'tag' ? 'ai.card' : 'refine.card', { engine: t(`settings.vlm_engine_${img.refined.engine}`), changes: img.refined.changes || '' }))}">✦</span>` : ''}${img.rating && img.rating !== 'general' ? ratingBadge(img.rating) : ''}<span class="st ${img.status}" title="${esc(statusName(img.status))}${img.error ? ': ' + esc(img.error) : ''}"></span></div>
      ${img.flag ? `<div class="flag" title="${esc(img.flag)}">⚠ ${esc(t('gallery.will_exclude'))}</div>` : ''}
      <div class="cap" title="${esc(img.caption)}">${img.caption ? esc(img.caption) : `<i>${esc(img.original_name)}</i>`}</div>
    </div>`);
  $('.sel', el).onclick = (e) => { e.stopPropagation(); toggleSelect(img.id); };
  el.onclick = (e) => {
    if (e.shiftKey || e.ctrlKey || e.metaKey || state.selected.size) { toggleSelect(img.id); return; }
    openEditor(img.id);
  };
  cardCache.set(img.id, { sig, el });
  return el;
}

function toggleSelect(id) {
  if (state.selected.has(id)) state.selected.delete(id); else state.selected.add(id);
  renderGallery();
}

function renderGallery() {
  const gal = $('#gallery');
  if (!gal) return;
  const list = filteredImages();
  if (!state.images.length) {
    gal.innerHTML = `<div class="upload-empty">
      <h2>${esc(t('gallery.empty_title'))}</h2>
      <p>${esc(t('gallery.empty_desc'))}</p>
      <div class="row"><button class="btn primary" id="emptyFiles">${esc(t('gallery.choose_images'))}</button><button class="btn" id="emptyFolder">${esc(t('gallery.choose_folder'))}</button><button class="btn" id="emptyServer">${esc(t('gallery.server_folder'))}</button><button class="btn" id="emptySmb" title="${esc(t('smb.menu_help_project'))}">${esc(t('gallery.smb'))}</button></div></div>`;
    $('#emptyFiles').onclick = () => $('#fileInput').click();
    $('#emptyFolder').onclick = () => $('#folderInput').click();
    $('#emptyServer').onclick = serverImportDialog;
    $('#emptySmb').onclick = () => smbDialog({ kind: 'project', projectId: state.project.id });
  } else {
    gal.replaceChildren(...list.map(cardFor));
    if (!list.length) gal.append(h(`<div class="upload-empty">${esc(t('gallery.no_match'))}</div>`));
  }
  gal.classList.toggle('selecting', state.selected.size > 0);
  const done = state.images.filter((i) => i.status === 'done').length;
  const flagged = state.images.filter((i) => i.flag).length;
  $('#galCount').textContent = t('gallery.count', { shown: list.length, total: state.images.length, done })
    + (flagged ? t('gallery.count_flagged', { n: flagged }) : '');
  $('#selAll').checked = list.length > 0 && list.every((i) => state.selected.has(i.id));
  renderBulkBar();
  renderFramesButton();
  renderUpscaleButton();
}

function renderBulkBar() {
  const bar = $('#bulkBar');
  const n = state.selected.size;
  bar.classList.toggle('hidden', n === 0);
  if (!n) return;
  bar.innerHTML = `<b>${esc(t('bulk.selected', { n }))}</b>
    <button class="btn sm" data-a="add">＋ ${esc(t('bulk.add'))}</button>
    <button class="btn sm" data-a="remove">－ ${esc(t('bulk.remove'))}</button>
    <button class="btn sm" data-a="replace">⇄ ${esc(t('bulk.replace'))}</button>
    <button class="btn sm" data-a="tag">▶ ${esc(t('bulk.retag'))}</button>
    <button class="btn sm" data-a="aitag" title="${esc(t('ai.menu_help'))}">✦ ${esc(t('ai.bulk'))}</button>
    <button class="btn sm" data-a="refine" title="${esc(t('refine.menu_help'))}">✦ ${esc(t('refine.bulk'))}</button>
    ${[...state.selected].some((id) => state.images.find((i) => i.id === id)?.refined) ? `<button class="btn sm" data-a="unrefine">↺ ${esc(t('refine.undo'))}</button>` : ''}
    <button class="btn sm" data-a="upscale">⤢ ${esc(t('upscale.bulk'))}</button>
    ${[...state.selected].some((id) => state.images.find((i) => i.id === id)?.upscale) ? `<button class="btn sm" data-a="restore">↺ ${esc(t('upscale.restore'))}</button>` : ''}
    <button class="btn sm danger" data-a="delete">${esc(t('common.delete'))}</button>
    <span class="grow"></span><button class="btn sm ghost" data-a="clear">${esc(t('bulk.clear'))}</button>`;
  const ids = () => [...state.selected];
  const pid = state.project.id;
  bar.onclick = async (e) => {
    const a = e.target.closest('button')?.dataset.a;
    if (!a) return;
    try {
      if (a === 'clear') { state.selected.clear(); renderGallery(); }
      if (a === 'add') {
        const v = await promptBox(t('bulk.add_title'), t('bulk.add_label'), '', 'smile, outdoors');
        if (v) { const r = await api(`/projects/${pid}/bulk`, { method: 'POST', body: { action: 'add', ids: ids(), tags: v } }); toast(t('bulk.updated', { n: r.changed }), 'ok'); reloadImages(); }
      }
      if (a === 'remove') {
        const v = await promptBox(t('bulk.remove_title'), t('bulk.remove_label'), '', 'watermark, *hair');
        if (v) { const r = await api(`/projects/${pid}/bulk`, { method: 'POST', body: { action: 'remove', ids: ids(), tags: v } }); toast(t('bulk.updated', { n: r.changed }), 'ok'); reloadImages(); }
      }
      if (a === 'replace') replaceDialog('', ids());
      if (a === 'tag') tagSelected();
      if (a === 'aitag') aiTagDialog(ids());
      if (a === 'refine') refineDialog(ids());
      if (a === 'unrefine') undoRefine(ids());
      if (a === 'upscale') upscaleDialog(ids());
      if (a === 'restore') restoreUpscaled(ids().filter((id) => state.images.find((i) => i.id === id)?.upscale));
      if (a === 'delete') {
        if (await confirmBox(t('bulk.delete_confirm', { n }), { ok: t('common.delete'), danger: true })) {
          await api(`/projects/${pid}/images/delete`, { method: 'POST', body: { ids: ids() } });
          state.selected.clear(); toast(t('bulk.deleted'), 'ok'); reloadImages();
        }
      }
    } catch (err) { toast(err.message, 'err'); }
  };
}

/* ---------------------------------------------------------------- waifu2x 放大 / 降噪 */
// 短邊太小的圖在訓練時會被一般演算法放大而變糊，JPEG 的壓縮雜訊也會被學進去；先用 waifu2x 放大或只降噪（原圖備份，可還原）
const upMinSide = () => store.get('upscaleMinSide', state.system.upscale?.default_min_side || 1024);
const shortSide = (img) => { const o = img.upscale?.original || img; return Math.min(o.width || 0, o.height || 0); };
const upscaleCandidates = (min) => state.images.filter((i) => !i.upscale && shortSide(i) < min);
const denoiseCandidates = () => state.images.filter((i) => !i.upscale && i.lossy);  // JPEG / 有損 WebP
const upscaledNote = (img) => (img.upscale.scale === 1
  ? t('upscale.card_title_denoise', { noise: img.upscale.noise })
  : t('upscale.card_title', { scale: img.upscale.scale, w: img.upscale.original.width, h: img.upscale.original.height }));
const upscaledBadge = (img) => (img.upscale.scale === 1 ? `✧ ${esc(t('upscale.badge_denoise'))}` : `⤢${img.upscale.scale}x`);

function renderUpscaleButton() {
  const btn = $('#btnUpscale');
  if (!btn) return;
  const n = upscaleCandidates(upMinSide()).length;
  const done = state.images.filter((i) => i.upscale).length;
  btn.innerHTML = `⤢ ${esc(t('upscale.button'))}${n ? ` <span class="badge" title="${esc(t('upscale.button_badge', { n, min: upMinSide() }))}">${n}</span>` : ''}${done
    ? ` <span class="badge ok" title="${esc(t('upscale.upscaled_n', { n: done }))}">✓ ${done}</span>` : ''}`;
}

function upscaleDialog(ids = null) {
  const up = state.system.upscale;
  const picked = ids ? state.images.filter((i) => ids.includes(i.id)) : [];
  const opt = (v, label) => `<option value="${v}">${esc(label)}</option>`;
  const minInput = `<input type="number" id="upMin" min="64" max="8192" step="64" value="${upMinSide()}" style="width:90px">`;
  const startMode = store.get('upscaleMode', 'upscale');
  const body = h(`<div class="upscale">
      <div class="up-mode">${['upscale', 'denoise'].map((m) => `<label class="check"><input type="radio" name="upMode" value="${m}" ${m === startMode ? 'checked' : ''}> ${esc(t(`upscale.mode_${m}`))}</label>`).join('')}</div>
      <p class="muted" id="upIntro"></p>
      ${picked.length ? `<label class="check"><input type="radio" name="upSrc" value="sel" checked> ${esc(t('upscale.src_selected', { n: picked.length }))}</label>` : ''}
      <label class="check"><input type="radio" name="upSrc" value="auto" ${picked.length ? '' : 'checked'}>
        <span id="upSrcLow">${esc(t('upscale.src_low', { input: '%INPUT%' })).replace('%INPUT%', minInput)}</span><span id="upSrcLossy">${esc(t('upscale.src_lossy'))}</span></label>
      <label class="check" id="upSrcAllWrap"><input type="radio" name="upSrc" value="all"> ${esc(t('upscale.src_all'))}</label>
      <div class="up-list" id="upList"></div>
      <div class="up-opts">
        <div class="field"><div class="lbl">${esc(t('upscale.style'))}</div><select id="upStyle">${up.styles.map((v) => opt(v, t(`upscale.style_${v}`))).join('')}</select></div>
        <div class="field"><div class="lbl">${esc(t('upscale.noise'))}</div><select id="upNoise"></select><div class="help" id="upNoiseHelp"></div></div>
        <div class="field" id="upScaleField"><div class="lbl">${esc(t('upscale.scale'))}</div><select id="upScale">${up.scales.filter((v) => v !== '1').map((v) => opt(v, t(`upscale.scale_${v}`))).join('')}</select>
          <div class="help" id="upScaleHelp"></div></div>
      </div>
      <div class="help">${esc(t('upscale.note'))}</div>
      <div id="upDone"></div>
    </div>`);
  let targets = [];
  const denoise = () => $('input[name=upMode]:checked', body).value === 'denoise';
  const plan = (img) => {
    const o = img.upscale?.original || img;
    if (denoise()) return `${o.width}×${o.height}`;
    const sc = $('#upScale', body).value;
    const f = sc === 'auto' ? (shortSide(img) * 2 >= +$('#upMin', body).value ? 2 : 4) : +sc;
    return `${o.width}×${o.height} → ${o.width * f}×${o.height * f}`;
  };
  // 只降噪沒有「不降噪」；自動只處理 JPEG / 有損 WebP，所以選取的圖預設用 1 級
  const setNoiseOptions = () => {
    const den = denoise();
    const values = den ? up.noises.filter((v) => !['auto', 'none'].includes(v)) : up.noises;
    $('#upNoise', body).innerHTML = values.map((v) => opt(v, t(`upscale.noise_${v}`))).join('');
    $('#upNoise', body).value = den ? '1' : 'auto';
    $('#upNoiseHelp', body).textContent = t(den ? 'upscale.noise_help_denoise' : 'upscale.noise_help');
  };
  const draw = () => {
    const den = denoise();
    const min = parseInt($('#upMin', body).value, 10) || 1024;
    // 「全部（含 PNG）」只用在降噪：PNG 存檔不會產生壓縮雜訊，但內容可能帶著影片 / JPEG 轉存的雜訊
    $('#upSrcAllWrap', body).hidden = !den;
    if (!den && $('input[name=upSrc][value=all]', body).checked) $('input[name=upSrc][value=auto]', body).checked = true;
    const src = $('input[name=upSrc]:checked', body).value;
    targets = src === 'sel' ? picked : src === 'all' ? state.images.filter((i) => !i.upscale)
      : den ? denoiseCandidates() : upscaleCandidates(min);
    $('#upIntro', body).textContent = t(den ? 'upscale.intro_denoise' : 'upscale.intro');
    $('#upSrcLow', body).hidden = den;
    $('#upSrcLossy', body).hidden = !den;
    $('#upScaleField', body).hidden = den;
    const small = up.too_small;
    $('#upList', body).innerHTML = targets.length ? `<div class="muted">${esc(t('upscale.count', { n: targets.length }))}</div><div class="up-grid">${targets.slice(0, 300).map((i) => `
      <div class="up-item" title="${esc(i.original_name)}"><img loading="lazy" src="${i.thumb_url}" alt="">
        <div>${esc(plan(i))}</div>${!den && shortSide(i) < small ? `<span class="badge warn" title="${esc(t('upscale.too_small_help', { n: small }))}">${esc(t('upscale.too_small'))}</span>`
          : i.upscale ? `<span class="badge up">${esc(t('upscale.again'))}</span>` : ''}</div>`).join('')}</div>`
      : `<div class="muted">${esc(t(den ? 'upscale.none_match_denoise' : 'upscale.none_match'))}</div>`;
    startBtn.textContent = t(den ? 'upscale.start_denoise' : 'upscale.start', { n: targets.length });
    startBtn.disabled = !targets.length;
    $('#upScaleHelp', body).textContent = t('upscale.scale_help', { min });
  };
  const done = state.images.filter((i) => i.upscale);
  if (done.length && !ids) {
    $('#upDone', body).innerHTML = `<div class="row" style="margin-top:12px"><span>${esc(t('upscale.upscaled_n', { n: done.length }))}</span>
      <button class="btn sm" id="upRestoreAll">↺ ${esc(t('upscale.restore_all'))}</button></div>`;
  }
  const m = modal({
    title: t('upscale.title'), body, size: 'mid',
    actions: [
      { label: t('common.cancel'), onClick: (close) => close() },
      { label: t('upscale.start', { n: 0 }), primary: true, onClick: async (close) => {
        const den = denoise();
        const noise = $('#upNoise', body).value, scale = den ? '1' : $('#upScale', body).value;
        const min = parseInt($('#upMin', body).value, 10) || 1024;
        store.set('upscaleMode', den ? 'denoise' : 'upscale');
        if (!den) store.set('upscaleMinSide', min);
        const job = await api(`/projects/${state.project.id}/upscale`, { method: 'POST', body: {
          ids: targets.map((i) => i.id), min_side: min, style: $('#upStyle', body).value, noise, scale } });
        close();
        if (!job.total) { toast(job.message || t('job.nothing'), 'warn'); return; }
        toast(t(den ? 'upscale.started_denoise' : 'upscale.started', { n: job.total }), 'ok');
        watchJob(job.id);
      } },
    ],
  });
  const startBtn = $('.modal-foot .primary', m.el);
  $('#upMin', body).oninput = debounce(draw, 250);
  $('#upMin', body).onfocus = () => { $('input[name=upSrc][value=auto]', body).checked = true; draw(); };
  $$('input[name=upSrc]', body).forEach((r) => { r.onchange = draw; });
  $$('input[name=upMode]', body).forEach((r) => { r.onchange = () => { setNoiseOptions(); draw(); }; });
  $('#upScale', body).onchange = draw;
  const restoreAll = $('#upRestoreAll', body);
  if (restoreAll) restoreAll.onclick = async () => { if (await restoreUpscaled(done.map((i) => i.id))) m.close(); };
  setNoiseOptions();
  draw();
}

async function restoreUpscaled(ids) {
  if (!ids.length || !await confirmBox(t('upscale.restore_confirm', { n: ids.length }))) return false;
  try {
    const r = await api(`/projects/${state.project.id}/upscale/restore`, { method: 'POST', body: { ids } });
    toast(t('upscale.restored', { n: r.restored }) + (r.skipped.length ? ` · ${r.skipped[0].file}: ${r.skipped[0].reason}` : ''), r.skipped.length ? 'warn' : 'ok', 6000);
    await reloadImages(); refreshEditor();
    return true;
  } catch (e) { toast(e.message, 'err'); return false; }
}

/* ---------------------------------------------------------------- 白色色塊 */
// 遮擋用的白色色塊（例如蓋掉其他人）沒寫進 caption 會被 LoRA 學進去；開啟關鍵字後，有色塊的圖片 caption 最後會加上它。
// 和邊框共用工具列的「▣ 邊框 / 色塊」選單（framesMenu）
async function setBlockTagAuto(on) {
  const s = state.project.settings;
  state.project = await api(`/projects/${state.project.id}`, { method: 'PATCH', body: { settings: { block_tag_auto: on } } });
  renderProjectHead(); renderSide(); await reloadImages();
  const n = state.images.filter((i) => i.has_blocks).length;
  toast(on ? t('blocks.auto_on_done', { n, tag: s.block_tag }) : t('blocks.auto_off_done', { tag: s.block_tag }), 'ok', 9000);
}

/** 新匯入的圖片裡有白色色塊 / 邊框、但還沒開啟關鍵字時提醒。 */
function blockHint(ids) {
  if (!ids?.length) return;
  const s = state.project.settings;
  const set = new Set(ids);
  const added = state.images.filter((i) => set.has(i.id));
  const nb = s.block_tag_auto ? 0 : added.filter((i) => i.has_blocks).length;
  const nf = s.frame_tag_auto || s.frame_crop ? 0 : added.filter((i) => i.has_frame).length;
  if (nb) toast(t('blocks.import_hint', { n: nb }), 'warn', 9000);
  if (nf) toast(t('frames.import_hint', { n: nf }), 'warn', 9000);
}

/* ---------------------------------------------------------------- 邊框 */
// 畫面周圍的邊框（上下 / 左右黑邊、任何顏色的色條、卡面外框）會被 LoRA 學進去：
// 「裁掉邊框」在匯出 / 訓練時裁掉（原圖不動）；關鍵字加在 caption 最後（大部分圖片都有邊框時效果有限）
const FRAME_SIDES = ['top', 'bottom', 'left', 'right'];

/** 可以裁掉邊框的圖：有邊框、而且偵測到邊框的位置（只手動標記的不行）。 */
const canCropFrame = (img) => img.has_frame && Object.keys(img.frame?.sides || {}).length > 0;

/** 匯出 / 訓練時會裁掉多少：「裁掉邊框：上 2% · 左 12%」。 */
function cropNote(img) {
  const cr = img.frame?.crop;
  if (!cr) return t('frames.crop_pending');
  const pct = (v) => (v < 0.01 ? '<1%' : `${Math.round(v * 100)}%`);
  return t('frames.card_cropped', { sides: FRAME_SIDES.filter((n) => cr[n]).map((n) => `${t(`frames.side_${n}`)} ${pct(cr[n])}`).join(' · ') });
}

/** 卡片 / 編輯器上說明偵測到哪幾邊（卡面外框是很細的線，不列厚度）。 */
function frameNote(img) {
  const fr = img.frame || {};
  const pct = (v) => (v < 0.01 ? '<1%' : `${Math.round(v * 100)}%`);
  const sides = FRAME_SIDES.filter((n) => fr.sides?.[n] != null && !(fr.card && fr.sides[n] < 0.01));
  const parts = [...(fr.card ? [t('frames.card_kind')] : []), ...sides.map((n) => `${t(`frames.side_${n}`)} ${pct(fr.sides[n])}`)];
  return parts.length ? t('frames.card_title', { sides: parts.join(' · ') }) : t('frames.card_manual');
}

// 打開專案時，還沒偵測過邊框的圖片（這個功能加入前匯入的）和舊版的偵測結果在背景偵測，不用手動按
const frameScanning = new Set();
async function autoScanFrames(pid) {
  const n = state.images.filter((i) => i.frame == null || i.frame_stale).length;
  if (!n || frameScanning.has(pid)) return;
  frameScanning.add(pid);
  const busy = toast(t('frames.auto_scanning', { n }), 'info', 600000);
  try {
    const r = await api(`/projects/${pid}/frames/scan`, { method: 'POST', body: {} });
    if (state.project?.id !== pid || !$('#gallery')) return;  // 已經切到別的畫面
    await reloadImages();
    refreshEditor();
    const s = state.project.settings;
    if (r.with_frame && !s.frame_tag_auto && !s.frame_crop) toast(t('frames.auto_scan_done', { n: r.with_frame }), 'warn', 9000);
  } catch (e) { toast(e.message, 'err'); } finally { busy.remove(); frameScanning.delete(pid); }
}

/** 工具列「▣ 邊框 / 色塊」：邊框和白色色塊共用一個按鈕和選單（偵測、關鍵字各自分開）。 */
function renderFramesButton() {
  const btn = $('#btnFrames');
  if (!btn) return;
  const s = state.project.settings;
  const any = state.images.filter((i) => i.has_frame || i.has_blocks).length;
  const cropped = state.images.filter((i) => i.frame_cropped).length;
  const applied = state.images.filter((i) => i.frame_tag_applied || i.block_tag_applied).length;
  const fApplied = state.images.filter((i) => i.frame_tag_applied).length;
  const bApplied = state.images.filter((i) => i.block_tag_applied).length;
  btn.classList.toggle('active', !!(state.filter.frames || state.filter.blocks));
  btn.title = [cropped ? t('frames.status_crop', { n: cropped }) : '', fApplied ? t('frames.status_on', { n: fApplied, tag: s.frame_tag }) : '',
    bApplied ? t('blocks.status_on', { n: bApplied, tag: s.block_tag }) : ''].filter(Boolean).join('\n') || t('frames.button_help');
  btn.innerHTML = `▣ ${esc(t('frames.button'))}${cropped ? ` <span class="badge ok">✂ ${esc(t('frames.button_crop', { n: cropped }))}</span>` : ''}${
    applied ? ` <span class="badge ok">✓ ${esc(t('frames.button_on', { n: applied }))}</span>` : ''}${!cropped && !applied && any ? ` <span class="badge">${any}</span>` : ''} ▾`;
  renderProjectHead();
}

/** 偵測邊框和白色色塊：先白色色塊（貼邊的白色色塊不算邊框，邊框偵測要用到它），再邊框。 */
async function scanMarks(force) {
  const busy = toast(t('frames.scanning'), 'info', 600000);
  try {
    const b = await api(`/projects/${state.project.id}/blocks/scan`, { method: 'POST', body: { force } });
    const f = await api(`/projects/${state.project.id}/frames/scan`, { method: 'POST', body: { force } });
    toast(t('frames.scan_done', { scanned: Math.max(b.scanned, f.scanned), f: f.with_frame, b: b.with_blocks }), 'ok', 6000);
    await reloadImages();
  } catch (e) { toast(e.message, 'err'); } finally { busy.remove(); }
}

async function setFrameTagAuto(on) {
  const s = state.project.settings;
  state.project = await api(`/projects/${state.project.id}`, { method: 'PATCH', body: { settings: { frame_tag_auto: on } } });
  renderProjectHead(); renderSide(); await reloadImages();
  const n = state.images.filter((i) => i.frame_tag_applied).length;
  toast(on ? t('frames.auto_on_done', { n, tag: s.frame_tag }) : t('frames.auto_off_done', { tag: s.frame_tag }), 'ok', 9000);
}

async function setFrameCrop(on) {
  state.project = await api(`/projects/${state.project.id}`, { method: 'PATCH', body: { settings: { frame_crop: on } } });
  renderProjectHead(); renderSide(); await reloadImages();
  refreshEditor();
  const n = state.images.filter((i) => i.frame_cropped).length;
  toast(on ? t('frames.crop_on_done', { n }) : t('frames.crop_off_done'), 'ok', 9000);
}

function framesMenu(anchor) {
  const s = state.project.settings;
  const withFrame = state.images.filter((i) => i.has_frame);
  const withBlocks = state.images.filter((i) => i.has_blocks);
  const n = withFrame.length, nb = withBlocks.length;
  const unscanned = state.images.filter((i) => i.frame == null || i.frame_stale || i.blocks == null).length;
  const tag = s.frame_tag, btag = s.block_tag;
  const applied = state.images.filter((i) => i.frame_tag_applied).length;
  const bApplied = state.images.filter((i) => i.block_tag_applied).length;
  const cropped = state.images.filter((i) => i.frame_cropped).length;
  const croppable = withFrame.filter(canCropFrame).length;
  const keywordable = s.frame_crop ? n - croppable : n;  // 裁掉邊框時，只有裁不掉的圖會加邊框關鍵字
  const status = [
    ...(cropped ? [{ info: t('frames.status_crop', { n: cropped }), cls: 'ok' }] : []),
    ...(s.frame_crop && n > croppable ? [{ info: t('frames.crop_manual', { n: n - croppable }), cls: 'warn' }] : []),
    ...(applied ? [{ info: t('frames.status_on', { n: applied, tag }), cls: 'ok' }] : []),
    ...(n && !cropped && !applied ? [{ info: t('frames.status_off', { n }), cls: 'warn' }] : []),
    ...(bApplied ? [{ info: t('blocks.status_on', { n: bApplied, tag: btag }), cls: 'ok' }]
      : nb ? [{ info: t('blocks.status_off', { n: nb }), cls: 'warn' }] : []),
  ];
  // 選取 / 刪除的對象：正在只顯示某一種時是那一種，否則是有邊框或色塊的圖
  const kind = state.filter.frames ? 'frames' : state.filter.blocks ? 'blocks' : 'any';
  const targets = kind === 'frames' ? withFrame : kind === 'blocks' ? withBlocks : state.images.filter((i) => i.has_frame || i.has_blocks);
  const nt = targets.length;
  const filtered = state.filter.frames || state.filter.blocks;
  dropdown(anchor, [
    ...(status.length ? [...status, '-'] : []),
    unscanned ? { label: t('frames.scan_n', { n: unscanned }), help: t('frames.scan_help'), onClick: () => scanMarks(false) }
      : { label: t('frames.rescan'), help: t('frames.rescan_help'), onClick: () => scanMarks(true) },
    '-',
    { label: s.frame_crop ? t('frames.crop_off') : t('frames.crop_on', { n: croppable }),
      help: s.frame_crop ? t('frames.crop_off_help') : t('frames.crop_on_help'), disabled: !s.frame_crop && !croppable,
      onClick: () => setFrameCrop(!s.frame_crop).catch((e) => toast(e.message, 'err')) },
    { label: t('frames.review', { n: croppable }), help: t('frames.review_help'), disabled: !croppable, onClick: cropReview },
    { label: s.frame_tag_auto ? t('frames.auto_off', { tag }) : t('frames.auto_on', { tag, n: keywordable }),
      help: s.frame_tag_auto ? t('frames.auto_off_help') : s.frame_crop ? t('frames.auto_on_crop_help') : t('frames.auto_on_help', { tag }),
      disabled: !s.frame_tag_auto && !keywordable,
      onClick: () => setFrameTagAuto(!s.frame_tag_auto).catch((e) => toast(e.message, 'err')) },
    { label: s.block_tag_auto ? t('blocks.auto_off', { tag: btag }) : t('blocks.auto_on', { tag: btag, n: nb }),
      help: s.block_tag_auto ? t('blocks.auto_off_help') : t('blocks.auto_on_help', { tag: btag }),
      onClick: () => setBlockTagAuto(!s.block_tag_auto).catch((e) => toast(e.message, 'err')) },
    '-',
    ...(filtered
      ? [{ label: t('frames.show_all'), onClick: () => { state.filter.frames = state.filter.blocks = false; renderGallery(); } }]
      : [{ label: t('frames.show_only', { n }), disabled: !n, onClick: () => { state.filter.frames = true; state.filter.blocks = false; renderGallery(); } },
        { label: t('blocks.show_only', { n: nb }), disabled: !nb, onClick: () => { state.filter.blocks = true; state.filter.frames = false; renderGallery(); } }]),
    { label: kind === 'any' ? t('frames.select_any', { n: nt }) : t(`${kind}.select_all`, { n: nt }), help: t('frames.select_help'), disabled: !nt,
      onClick: () => { state.selected = new Set(targets.map((i) => i.id)); renderGallery(); } },
    { label: kind === 'any' ? t('frames.delete_any', { n: nt }) : t(`${kind}.delete_all`, { n: nt }), disabled: !nt, onClick: async () => {
      if (!await confirmBox(t('bulk.delete_confirm', { n: nt }), { ok: t('common.delete'), danger: true })) return;
      try {
        await api(`/projects/${state.project.id}/images/delete`, { method: 'POST', body: { ids: targets.map((i) => i.id) } });
        state.selected.clear(); state.filter.frames = state.filter.blocks = false;
        toast(t('bulk.deleted'), 'ok'); reloadImages();
      } catch (e) { toast(e.message, 'err'); }
    } },
  ]);
}

/** 審查裁掉邊框後的圖：格狀列出匯出 / 訓練時實際用的圖，點一張打開編輯器（顯示裁切後，可切回原圖）。 */
function cropReview() {
  const body = h('<div class="crop-review"><p class="muted" id="crHint"></p><div class="crop-grid" id="crGrid"></div></div>');
  const m = modal({ title: t('frames.review_title_n', { n: state.images.filter(canCropFrame).length }), body, size: 'wide' });
  const draw = () => {
    const list = state.images.filter(canCropFrame);
    $('.modal-head h3', m.el).textContent = t('frames.review_title_n', { n: list.length });
    $('#crHint', body).textContent = t('frames.review_hint') + (state.project.settings.frame_crop ? '' : ` ${t('frames.review_off')}`);
    $('#crGrid', body).innerHTML = list.map((i) => `<button class="crop-tile" data-id="${i.id}" title="${esc(`${i.original_name}\n${cropNote(i)}`)}">
        <span class="crop-pic"><img loading="lazy" src="${i.cropped_url}&size=360" alt=""></span>
        <span class="crop-name">${esc(i.original_name)}</span>
        <small>${i.width}×${i.height} → ${i.cropped_size ? i.cropped_size.join('×') : '…'}</small></button>`).join('')
      || `<p class="muted">${esc(t('frames.review_empty'))}</p>`;
  };
  draw();
  $('#crGrid', body).onclick = (e) => {
    const tile = e.target.closest('.crop-tile');
    if (!tile) return;
    openEditor(tile.dataset.id, { ids: state.images.filter(canCropFrame).map((i) => i.id), cropped: true,
      onClose: () => { if (m.el.isConnected) draw(); } });
  };
}

/* ---------------------------------------------------------------- 上傳 / 匯入 */
function setupDrop(area, onFiles = uploadFiles) {
  let depth = 0, overlay = null;
  const show = (on) => {
    if (on && !overlay) { overlay = h(`<div class="dropzone">${esc(t('upload.drop'))}</div>`); area.append(overlay); }
    if (!on && overlay) { overlay.remove(); overlay = null; }
  };
  area.addEventListener('dragenter', (e) => { if ([...e.dataTransfer.types].includes('Files')) { depth++; show(true); e.preventDefault(); } });
  area.addEventListener('dragleave', () => { depth = Math.max(0, depth - 1); if (!depth) show(false); });
  area.addEventListener('dragover', (e) => { if ([...e.dataTransfer.types].includes('Files')) e.preventDefault(); });
  area.addEventListener('drop', async (e) => {
    e.preventDefault(); depth = 0; show(false);
    const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
    const files = [];
    const walk = async (entry, prefix) => {
      if (entry.isFile) {
        const f = await new Promise((res, rej) => entry.file(res, rej));
        files.push([f, prefix + f.name]);
      } else if (entry.isDirectory) {
        const reader = entry.createReader();
        let batch;
        do {
          batch = await new Promise((res, rej) => reader.readEntries(res, rej));
          for (const ch of batch) await walk(ch, prefix + entry.name + '/');
        } while (batch.length);
      }
    };
    if (entries.length) { for (const en of entries) await walk(en, ''); } else { [...e.dataTransfer.files].forEach((f) => files.push([f, f.name])); }
    onFiles(files);
  });
}

function importToast(r) {
  const msg = t('upload.added', { n: r.added }) + (r.skipped.length ? t('upload.skipped', { n: r.skipped.length, reason: r.skipped[0].reason }) : '');
  toast(msg, r.added ? 'ok' : 'warn', 6000);
}

async function uploadFiles(pairs) {
  const ok = /\.(png|jpe?g|jfif|webp|bmp|gif|tiff?|avif|txt|caption|zip)$/i;
  pairs = pairs.filter(([, p]) => ok.test(p) && !p.split('/').some((seg) => seg.startsWith('.')));
  if (!pairs.length) { toast(t('upload.none'), 'warn'); return; }
  // 同名的圖片與 .txt 要放在同一批，依路徑排序後分批
  pairs.sort((a, b) => a[1].localeCompare(b[1]));
  const batches = [];
  let cur = [], size = 0;
  for (const pair of pairs) {
    const stem = pair[1].replace(/\.[^.]+$/, '');
    const prevStem = cur.length ? cur[cur.length - 1][1].replace(/\.[^.]+$/, '') : null;
    if (cur.length && (cur.length >= 40 || size > 80e6) && stem !== prevStem) { batches.push(cur); cur = []; size = 0; }
    cur.push(pair); size += pair[0].size;
  }
  if (cur.length) batches.push(cur);
  const total = pairs.reduce((s, p) => s + p[0].size, 0) || 1;
  let sent = 0;
  const result = { added: 0, skipped: [], added_ids: [] };
  const bar = $('#jobBar');
  bar.classList.remove('hidden');
  const draw = (loaded) => {
    const pct = Math.round(((sent + loaded) / total) * 100);
    bar.innerHTML = `<span>${esc(t('upload.progress', { pct }))}</span><div class="progress"><i style="width:${pct}%"></i></div>`;
  };
  draw(0);
  try {
    for (const b of batches) {
      const r = await uploadXHR(`/api/projects/${state.project.id}/upload`, b.map((x) => x[0]), b.map((x) => x[1]), draw);
      sent += b.reduce((s, p) => s + p[0].size, 0);
      result.added += r.added; result.skipped.push(...r.skipped); result.added_ids.push(...(r.added_ids || []));
      draw(0);
    }
    importToast(result);
  } catch (e) {
    toast(t('upload.failed', { error: e.message }), 'err');
  } finally {
    if (!state.jobId) bar.classList.add('hidden');
    await reloadImages();
    if (result.added && !state.project.settings.trigger) toast(t('upload.no_trigger'), 'warn');
    blockHint(result.added_ids);
  }
}

async function serverImportDialog(target = null) {
  // target：{ importFn(path, recursive), after(result) }；沒給就匯入目前的專案
  const dirs = await api('/import-dirs');
  const body = dirs.length
    ? `<p class="muted">${th('server_import.desc_html')}</p>
       <table><tr><th>${esc(t('server_import.folder'))}</th><th>${esc(t('server_import.images'))}</th><th></th></tr>${dirs.map((d) => `<tr><td class="mono">/${esc(d.path)}</td><td>${d.images}</td>
       <td style="text-align:right"><button class="btn sm" data-path="${esc(d.path)}">${esc(t('common.import'))}</button></td></tr>`).join('')}</table>
       <label class="check" style="margin-top:10px"><input type="checkbox" id="impRec" checked> ${esc(t('server_import.recursive'))}</label>`
    : `<div class="alert warn">${th('server_import.none_html')}</div>`;
  const m = modal({ title: t('server_import.title'), body, size: 'mid' });
  $$('[data-path]', m.el).forEach((b) => {
    b.onclick = async () => {
      b.disabled = true; b.textContent = t('server_import.importing');
      try {
        const recursive = $('#impRec', m.el).checked;
        if (target) { const r = await target.importFn(b.dataset.path, recursive); m.close(); target.after(r); return; }
        const r = await api(`/projects/${state.project.id}/import-server`, { method: 'POST', body: { path: b.dataset.path, recursive } });
        importToast(r); m.close(); reloadImages().then(() => blockHint(r.added_ids));
      } catch (e) { toast(e.message, 'err'); b.disabled = false; b.textContent = t('common.import'); }
    };
  });
}

function urlImportDialog() {
  modal({
    title: t('url_import.title'), size: 'mid',
    body: '<textarea id="urlList" rows="8" placeholder="https://example.com/a.png&#10;https://example.com/b.jpg" autofocus></textarea>',
    actions: [{ label: t('common.cancel'), onClick: (c) => c() }, { label: t('common.import'), primary: true, onClick: async (close, el) => {
      const urls = $('#urlList', el).value.split(/\s+/).filter(Boolean);
      if (!urls.length) return;
      const r = await api(`/projects/${state.project.id}/import-urls`, { method: 'POST', body: { urls } });
      importToast(r); close(); reloadImages().then(() => blockHint(r.added_ids));
    } }],
  });
}

/* ---------------------------------------------------------------- SMB 伺服器（NAS / Windows 分享資料夾） */
// target：{ kind: 'project', projectId } 下載到專案；{ kind: 'finder', sessionId, role } 角色篩選只記路徑
// 像檔案瀏覽器：點資料夾打開，勾選資料夾或圖片（可以跨資料夾、跨連線），一次匯入；沒勾選就匯入目前的資料夾
const fmtSize = (n) => (n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

async function smbDialog(target) {
  let conns = await api('/smb');
  let cur = conns[0]?.id || null, path = '', editing = null, listing = null, anchor = -1, recursive = true, showPicked = false;
  const picked = new Map(); // `${連線}\n${路徑}` → { conn_id, path, dir }
  const key = (cid, p) => `${cid}\n${p}`;
  const body = h(`<div class="smb">
      <div class="row smb-conn"><select id="smbSel"></select>
        <button class="btn sm" id="smbEdit">${esc(t('smb.edit'))}</button>
        <button class="btn sm ghost" id="smbDel">${esc(t('common.delete'))}</button></div>
      <div id="smbForm" class="smb-form" hidden>
        <div class="smb-grid">
          <div class="field"><div class="lbl">${esc(t('smb.host'))}</div><input type="text" id="smbHost" placeholder="192.168.1.20 / nas.local / \\\\nas\\share"></div>
          <div class="field"><div class="lbl">${esc(t('smb.share'))}</div><input type="text" id="smbShare" placeholder="photos"></div>
          <div class="field"><div class="lbl">${esc(t('smb.username'))}</div><input type="text" id="smbUser" autocomplete="off"></div>
          <div class="field"><div class="lbl">${esc(t('smb.password'))}</div><input type="password" id="smbPass" autocomplete="new-password"></div>
          <div class="field"><div class="lbl">${esc(t('smb.domain'))}</div><input type="text" id="smbDomain" placeholder="${esc(t('smb.optional'))}"></div>
          <div class="field"><div class="lbl">${esc(t('smb.port'))}</div><input type="number" id="smbPort" value="445" min="1" max="65535"></div>
          <div class="field smb-wide"><div class="lbl">${esc(t('smb.name'))}</div><input type="text" id="smbName" placeholder="${esc(t('smb.name_ph'))}"></div>
        </div>
        <div class="help">${esc(t('smb.password_help'))}</div>
        <div class="row" style="margin-top:8px"><button class="btn sm" id="smbTest">${esc(t('smb.test'))}</button>
          <button class="btn sm primary" id="smbSave">${esc(t('smb.save'))}</button>
          <button class="btn sm ghost" id="smbCancel">${esc(t('common.cancel'))}</button><span class="muted" id="smbMsg"></span></div>
      </div>
      <div id="smbBrowse" class="smb-browse"></div>
      <div id="smbPicked" class="smb-picked"></div>
      <div class="help">${esc(t('smb.browse_help'))} ${esc(t(target.kind === 'finder' ? 'smb.finder_help' : 'smb.project_help'))}</div>
    </div>`);
  const m = modal({
    title: t('smb.title'), body, size: 'browser',
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('smb.import'), primary: true, onClick: async (close) => {
        if (editing || (!picked.size && !listing)) return;
        const items = picked.size ? [...picked.values()] : [{ conn_id: cur, path, dir: true }];
        const job = await api('/smb/import', { method: 'POST', body: {
          items, recursive, target: target.kind,
          project_id: target.projectId, session_id: target.sessionId, role: target.role || 'pool' } });
        close();
        toast(t('smb.started'), 'ok');
        if (target.kind === 'finder') finderWatch(job.id); else watchJob(job.id);
      } },
    ],
  });
  const importBtn = $('.modal-foot .primary', m.el);
  const msg = (text, cls = '') => { $('#smbMsg', body).textContent = text; $('#smbMsg', body).className = cls; };
  const connName = (cid) => conns.find((c) => c.id === cid)?.name || cid;
  const items = () => (listing ? [...listing.dirs.map((name) => ({ dir: true, name })), ...listing.images.map((f) => ({ dir: false, ...f }))] : []);
  const full = (name) => (path ? `${path}/${name}` : name);
  const thumbsOn = () => store.get('smbThumbs', true);

  const drawSel = () => {
    $('#smbSel', body).innerHTML = conns.map((c) => `<option value="${c.id}">${esc(c.name)}（\\\\${esc(c.host)}\\${esc(c.share)}）</option>`).join('')
      + `<option value="__new">＋ ${esc(t('smb.add'))}</option>`;
    $('#smbSel', body).value = cur || '__new';
    $('#smbEdit', body).hidden = !cur; $('#smbDel', body).hidden = !cur;
  };
  const showForm = (c) => {
    editing = c ? c.id : 'new';
    $('#smbForm', body).hidden = false; $('#smbBrowse', body).hidden = true; $('#smbPicked', body).hidden = true; importBtn.disabled = true;
    $('#smbHost', body).value = c?.host || ''; $('#smbShare', body).value = c?.share || '';
    $('#smbUser', body).value = c?.username || ''; $('#smbPass', body).value = '';
    $('#smbPass', body).placeholder = c?.has_password ? t('smb.password_keep') : '';
    $('#smbDomain', body).value = c?.domain || ''; $('#smbPort', body).value = c?.port || 445; $('#smbName', body).value = c?.name || '';
    msg('');
    setTimeout(() => $('#smbHost', body).focus(), 30);
  };
  const hideForm = () => { editing = null; $('#smbForm', body).hidden = true; $('#smbBrowse', body).hidden = false; $('#smbPicked', body).hidden = false; };
  const formData = () => ({
    host: $('#smbHost', body).value, share: $('#smbShare', body).value, username: $('#smbUser', body).value,
    password: $('#smbPass', body).value, domain: $('#smbDomain', body).value, port: +$('#smbPort', body).value || 445, name: $('#smbName', body).value,
  });
  const dropPicked = (cid) => { for (const [k, v] of picked) if (v.conn_id === cid) picked.delete(k); };

  // ---- 勾選
  const setPick = (i, on) => {
    const it = items()[i], p = full(it.name), k = key(cur, p);
    if (on) picked.set(k, { conn_id: cur, path: p, dir: it.dir }); else picked.delete(k);
  };
  const refreshTiles = () => {
    const list = items();
    let n = 0;
    $$('.smb-item', body).forEach((el) => {
      const on = picked.has(key(cur, full(list[+el.dataset.i].name)));
      n += on;
      el.classList.toggle('on', on); $('input', el).checked = on;
    });
    const all = $('#smbAll', body);
    if (all) { all.checked = list.length > 0 && n === list.length; all.indeterminate = n > 0 && n < list.length; }
    updateFoot();
  };
  const updateFoot = () => {
    const vals = [...picked.values()], dirs = vals.filter((v) => v.dir).length;
    const box = $('#smbPicked', body);
    const many = new Set(vals.map((v) => v.conn_id)).size > 1;
    const shown = vals.slice(0, 300);
    box.innerHTML = `<div class="row">
        <span>${esc(vals.length ? t('smb.picked', { dirs, images: vals.length - dirs }) : t('smb.picked_none'))}</span>
        ${vals.length ? `<button class="btn sm ghost" id="smbShow">${esc(t('smb.show_picked'))} ${showPicked ? '▴' : '▾'}</button>
          <button class="btn sm ghost" id="smbClear">${esc(t('smb.clear'))}</button>` : ''}
        <span class="spacer"></span>
        <label class="check"><input type="checkbox" id="smbRec" ${recursive ? 'checked' : ''}> ${esc(t('smb.recursive'))}</label></div>
      <div class="smb-chips" ${showPicked && vals.length ? '' : 'hidden'}>${shown.map((v) => `<span class="smb-chip" title="${esc(connName(v.conn_id))}: ${esc(v.path || '/')}">
          ${v.dir ? '📁' : '🖼'} ${many ? `<b>${esc(connName(v.conn_id))}</b> ` : ''}${esc(v.path || '/')}<button data-unpick="${esc(key(v.conn_id, v.path))}" title="${esc(t('common.delete'))}">✕</button></span>`).join('')}
        ${vals.length > shown.length ? `<span class="muted">${esc(t('smb.more_picked', { n: vals.length - shown.length }))}</span>` : ''}</div>`;
    $('#smbRec', box).onchange = (e) => { recursive = e.target.checked; };
    if ($('#smbShow', box)) $('#smbShow', box).onclick = () => { showPicked = !showPicked; updateFoot(); };
    if ($('#smbClear', box)) $('#smbClear', box).onclick = () => { picked.clear(); refreshTiles(); };
    $$('[data-unpick]', box).forEach((b) => { b.onclick = () => { picked.delete(b.dataset.unpick); refreshTiles(); }; });
    if (editing) return;
    if (picked.size) {
      importBtn.textContent = t('smb.import_picked', { n: picked.size });
      importBtn.disabled = false;
    } else {
      const parts = path ? path.split('/') : [];
      importBtn.textContent = listing ? t('smb.import_here', { name: parts[parts.length - 1] || listing.share }) : t('smb.import');
      importBtn.disabled = !listing || (!listing.images.length && !listing.dirs.length);
    }
  };

  // ---- 瀏覽
  const tile = (it, i) => {
    const p = full(it.name), on = picked.has(key(cur, p));
    const check = `<input type="checkbox" ${on ? 'checked' : ''} aria-label="${esc(t('smb.pick'))}">`;
    if (it.dir) {
      return `<div class="smb-item dir ${on ? 'on' : ''}" data-i="${i}" title="${esc(it.name)}">${check}
        <div class="smb-ico">📁</div><div class="smb-name">${esc(it.name)}</div></div>`;
    }
    const src = `/api/smb/${encodeURIComponent(cur)}/thumb?path=${encodeURIComponent(p)}&v=${it.size}-${it.mtime}`;
    return `<div class="smb-item img ${on ? 'on' : ''}" data-i="${i}" title="${esc(it.name)} · ${fmtSize(it.size)}">${check}
        <button class="smb-zoom" data-zoom title="${esc(t('smb.preview'))}">⤢</button>
        ${thumbsOn() ? `<img loading="lazy" src="${src}" alt="">` : '<div class="smb-ico">🖼</div>'}
        <div class="smb-name">${esc(it.name)}</div></div>`;
  };
  const drawBrowse = () => {
    const box = $('#smbBrowse', body), r = listing, conn = conns.find((c) => c.id === cur);
    const parts = path ? path.split('/') : [], list = items(), root = `\\\\${conn.host}\\${r.share}`;
    box.innerHTML = `<div class="smb-path">
        <button class="btn sm ghost" data-go="" title="${esc(root)}">${esc(root)}</button>${parts.map((seg, i) => `<span class="muted">›</span><button class="btn sm ghost" data-go="${esc(parts.slice(0, i + 1).join('/'))}">${esc(seg)}</button>`).join('')}
        <span class="spacer"></span>${parts.length ? `<button class="btn sm" data-go="${esc(parts.slice(0, -1).join('/'))}">↑ ${esc(t('smb.up'))}</button>` : ''}</div>
      <div class="row smb-tools">
        <label class="check"><input type="checkbox" id="smbAll" ${list.length ? '' : 'disabled'}> ${esc(t('smb.select_all'))}</label>
        <span class="muted">${esc(t('smb.counts', { dirs: r.dirs.length, images: r.images.length }))}${r.others ? ` · ${esc(t('smb.others', { n: r.others }))}` : ''}</span>
        <span class="spacer"></span>
        <label class="check"><input type="checkbox" id="smbThumbs" ${thumbsOn() ? 'checked' : ''}> ${esc(t('smb.thumbs'))}</label></div>
      <div class="smb-list ${thumbsOn() ? '' : 'no-thumbs'}">${list.map(tile).join('') || `<div class="muted smb-empty">${esc(t('smb.empty'))}</div>`}</div>`;
    $$('[data-go]', box).forEach((b) => { b.onclick = () => browse(b.dataset.go); });
    $('#smbAll', box).onchange = (e) => { list.forEach((_, i) => setPick(i, e.target.checked)); refreshTiles(); };
    $('#smbThumbs', box).onchange = (e) => { store.set('smbThumbs', e.target.checked); drawBrowse(); };
    $('.smb-list', box).onclick = (e) => {
      const el = e.target.closest('.smb-item');
      if (!el) return;
      const i = +el.dataset.i, it = list[i];
      if (e.target.closest('[data-zoom]')) { preview(i); return; }
      const onBox = e.target.matches('input[type=checkbox]');
      if (it.dir && !onBox) { browse(full(it.name)); return; } // 點資料夾 = 打開，勾選框 = 選取
      const on = onBox ? e.target.checked : !picked.has(key(cur, full(it.name)));
      if (e.shiftKey && anchor >= 0) { // Shift：連續選取
        for (let j = Math.min(anchor, i); j <= Math.max(anchor, i); j++) setPick(j, on);
      } else setPick(i, on);
      anchor = i;
      refreshTiles();
    };
    refreshTiles();
  };
  const browse = async (p) => {
    const box = $('#smbBrowse', body), cid = cur;
    listing = null; anchor = -1;
    if (!cid) { box.innerHTML = ''; updateFoot(); return; }
    box.innerHTML = `<div class="muted">${esc(t('common.loading'))}</div>`;
    updateFoot();
    try {
      const r = await api(`/smb/${cid}/browse?path=${encodeURIComponent(p)}`);
      if (cid !== cur) return; // 讀取中切換了連線
      listing = r; path = r.path;
      drawBrowse();
    } catch (e) {
      if (cid === cur) { box.innerHTML = `<div class="alert err">${esc(e.message)}</div>`; updateFoot(); }
    }
  };

  // ---- 預覽：← → 切換，空白鍵勾選
  const preview = (start) => {
    const list = items(), imgs = list.map((it, j) => j).filter((j) => !list[j].dir);
    let pos = imgs.indexOf(start);
    const pb = h(`<div class="smb-preview"><div class="smb-pv-img"><img alt=""></div>
        <div class="row"><button class="btn sm" data-prev>‹</button><span class="muted" data-name></span><span class="spacer"></span>
          <label class="check"><input type="checkbox" data-pick> ${esc(t('smb.pick'))}</label><button class="btn sm" data-next>›</button></div></div>`);
    const keys = (e) => {
      if ($('#modalRoot').lastElementChild !== pm.el || e.target.matches('input, textarea')) return;
      if (e.key === 'ArrowLeft') go(-1);
      else if (e.key === 'ArrowRight') go(1);
      else if (e.key === ' ') { e.preventDefault(); const cb = $('[data-pick]', pb); cb.checked = !cb.checked; pick(cb.checked); }
    };
    const pm = modal({ title: '', body: pb, size: 'wide', onClose: () => { document.removeEventListener('keydown', keys); refreshTiles(); } });
    const show = () => {
      const it = list[imgs[pos]], p = full(it.name);
      $('img', pb).src = `/api/smb/${encodeURIComponent(cur)}/file?path=${encodeURIComponent(p)}`;
      $('[data-name]', pb).textContent = `${pos + 1} / ${imgs.length} · ${fmtSize(it.size)}`;
      $('[data-pick]', pb).checked = picked.has(key(cur, p));
      $('.modal-head h3', pm.el).textContent = it.name;
    };
    const go = (d) => { pos = (pos + d + imgs.length) % imgs.length; show(); };
    const pick = (on) => { setPick(imgs[pos], on); anchor = imgs[pos]; };
    $('[data-prev]', pb).onclick = () => go(-1);
    $('[data-next]', pb).onclick = () => go(1);
    $('[data-pick]', pb).onchange = (e) => pick(e.target.checked);
    document.addEventListener('keydown', keys);
    show();
  };

  // ---- 連線
  $('#smbSel', body).onchange = (e) => {
    if (e.target.value === '__new') { showForm(null); return; }
    cur = e.target.value; path = ''; hideForm(); drawSel(); browse('');
  };
  $('#smbEdit', body).onclick = () => showForm(conns.find((c) => c.id === cur));
  $('#smbDel', body).onclick = async () => {
    const c = conns.find((x) => x.id === cur);
    if (!await confirmBox(t(c.finder_refs ? 'smb.delete_confirm_refs' : 'smb.delete_confirm', { name: c.name, n: c.finder_refs }), { ok: t('common.delete'), danger: true })) return;
    await api(`/smb/${cur}`, { method: 'DELETE' });
    dropPicked(cur);
    conns = conns.filter((x) => x.id !== cur); cur = conns[0]?.id || null; drawSel();
    if (cur) browse(''); else showForm(null);
  };
  $('#smbTest', body).onclick = async () => {
    msg(t('smb.testing'));
    try {
      await api('/smb/test', { method: 'POST', body: { ...formData(), id: editing !== 'new' ? editing : null } });
      msg(t('smb.test_ok'), 'ok-text');
    } catch (e) { msg(e.message, 'err-text'); }
  };
  $('#smbSave', body).onclick = async () => {
    msg(t('smb.testing'));
    try {
      const old = conns.find((x) => x.id === editing);
      const c = editing === 'new'
        ? await api('/smb', { method: 'POST', body: formData() })
        : await api(`/smb/${editing}`, { method: 'PATCH', body: formData() });
      if (old && (old.host !== c.host || old.share !== c.share)) dropPicked(c.id); // 換了主機或分享，舊的勾選就不對了
      conns = await api('/smb'); cur = c.id; path = '';
      hideForm(); drawSel(); browse('');
    } catch (e) { msg(e.message, 'err-text'); }
  };
  $('#smbCancel', body).onclick = () => { if (cur) { hideForm(); drawSel(); browse(path); } };
  // 讀不到的縮圖（壞檔、權限）換成圖示
  $('#smbBrowse', body).addEventListener('error', (e) => { if (e.target.tagName === 'IMG') e.target.replaceWith(h('<div class="smb-ico">🖼</div>')); }, true);
  drawSel();
  if (cur) browse(''); else showForm(null);
}

/* ---------------------------------------------------------------- 標註工作 */
async function startTagging(body) {
  try {
    const job = await api(`/projects/${state.project.id}/tag`, { method: 'POST', body });
    if (!job.total) { toast(job.message || t('job.nothing'), 'warn'); return; }
    toast(t('job.started', { n: job.total }), 'ok');
    watchJob(job.id);
  } catch (e) { toast(e.message, 'err', 8000); }
}

async function tagSelected() {
  const ids = [...state.selected];
  if (!ids.length) { toast(t('job.select_first'), 'warn'); return; }
  if (await confirmBox(t('job.retag_selected_confirm', { n: ids.length }))) startTagging({ ids });
}

function stopPolling() { clearTimeout(state.pollTimer); state.pollTimer = null; state.jobId = null; }

function watchJob(jobId) {
  stopPolling();
  state.jobId = jobId;
  let lastDone = -1, ticks = 0;
  const tick = async () => {
    if (state.jobId !== jobId) return;
    let job;
    try { job = await api(`/jobs/${jobId}`); } catch { state.pollTimer = setTimeout(tick, 3000); return; }
    const bar = $('#jobBar');
    if (!bar) return;
    const pct = job.total ? (job.done / job.total) * 100 : 0;
    const finished = ['done', 'cancelled', 'error'].includes(job.status);
    bar.classList.remove('hidden');
    bar.innerHTML = `<span>${esc(job.message || '')} ${job.done}/${job.total}${job.failed ? esc(t('job.failed_suffix', { n: job.failed })) : ''}</span>
      <div class="progress"><i style="width:${pct}%"></i></div><button class="btn sm" id="cancelJob">${esc(t('common.cancel'))}</button>`;
    $('#cancelJob').onclick = () => api(`/jobs/${jobId}/cancel`, { method: 'POST' }).catch((e) => toast(e.message, 'err'));
    ticks++;
    if (job.done !== lastDone && (ticks % 2 === 0 || finished)) { lastDone = job.done; await reloadImages(); refreshEditor(); }
    if (finished) {
      state.jobId = null;
      bar.classList.add('hidden');
      await reloadImages(); refreshEditor();
      const type = job.status === 'done' && !job.failed ? 'ok' : job.status === 'error' ? 'err' : 'warn';
      toast(job.message + (job.errors?.length ? `: ${job.errors[0].error}` : ''), type, 7000);
      if (state.sideTab === 'stats') renderSide();
      return;
    }
    state.pollTimer = setTimeout(tick, 1200);
  };
  tick();
}

/* ---------------------------------------------------------------- 側欄 */
function renderSide() {
  $$('.tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === state.sideTab));
  const body = $('#sideBody');
  if (!body) return;
  if (state.sideTab === 'stats') return renderStats(body);
  if (state.sideTab === 'guide') return renderSideGuide(body);
  return renderSettings(body);
}

const SETTINGS_SECTIONS = () => {
  const sys = state.system;
  const shortModel = sys.wd14.default_model.split('/').pop();
  const vlmStatus = sys.vlm.backend === 'none' ? t('settings.vlm_server_off') : `${sys.vlm.model || sys.vlm.backend} (${sys.vlm.message})`;
  return [
    { id: 'basic', open: true, fields: [
      { key: 'profile', type: 'profile' },
      { key: 'lora_type', type: 'select', options: Object.entries(sys.lora_types).map(([k, v]) => [k, v.name]) },
      { key: 'trigger', type: 'text', placeholder: 'mychar' },
      { key: 'class_word', type: 'text', placeholder: '1girl / woman / style' },
      { key: 'caption_mode', type: 'select', options: Object.entries(sys.caption_modes) },
    ] },
    { id: 'wd14', open: true, fields: [
      { key: 'use_wd14', type: 'check' },
      { key: 'wd14_model', type: 'select', options: [['', t('settings.wd14_default', { model: shortModel })], ...Object.entries(sys.wd14.models)] },
      { key: 'general_threshold', type: 'range', min: 0.1, max: 0.9, step: 0.01 },
      { key: 'character_threshold', type: 'range', min: 0.3, max: 1, step: 0.01 },
      { key: 'max_tags', type: 'number', min: 0 },
      { key: 'include_character_tags', type: 'check' },
      { key: 'vlm_tags', type: 'select', options: [
        ['off', t('settings.vlm_tags_off')], ['extra', t('settings.vlm_tags_extra')],
        ['merge', t('settings.vlm_tags_merge')], ['only', t('settings.vlm_tags_only')],
      ] },
      { key: 'vlm_artist_tags', type: 'check' },
    ] },
    { id: 'vlm', fields: [
      { key: 'vlm_engine', type: 'select', options: ['server', 'claude', 'codex'].map((k) => [k, vlmEngineLabel(k)]) },
      { key: 'vlm_cli_model', type: 'cli_model' },
      { key: 'use_vlm', type: 'check', helpParams: { status: vlmStatus } },
      { key: 'vlm_detail', type: 'select', options: ['short', 'medium', 'detailed'].map((k) => [k, t(`settings.detail_${k}`)]) },
      { key: 'vlm_nsfw', type: 'check' },
      { key: 'nl_position', type: 'select', options: [['before_tags', t('settings.nl_before')], ['after_tags', t('settings.nl_after')]] },
      { key: 'vlm_extra_prompt', type: 'textarea', placeholder: 'e.g. Always mention the camera angle.' },
    ] },
    { id: 'format', fields: [
      { key: 'prefix_tags', type: 'text', placeholder: 'source_anime' },
      { key: 'append_tags', type: 'text' },
      { key: 'block_tag_auto', type: 'check' },
      { key: 'block_tag', type: 'text', placeholder: 'white rectangle' },
      { key: 'frame_crop', type: 'check' },
      { key: 'frame_tag_auto', type: 'check' },
      { key: 'frame_tag', type: 'text', placeholder: 'border' },
      { key: 'include_rating', type: 'check' },
      { key: 'add_quality_tags', type: 'check' },
      { key: 'quality_tags', type: 'text' },
      { key: 'underscore_to_space', type: 'check' },
      { key: 'escape_parentheses', type: 'check' },
    ] },
    { id: 'prune', open: true, fields: [
      { key: 'prune_groups', type: 'multi', options: Object.entries(sys.prune_groups) },
      { key: 'blacklist', type: 'textarea', placeholder: 'watermark, *username, simple background' },
    ] },
  ];
};

function fieldHTML(f, s) {
  const v = s[f.key];
  const label = esc(t(`settings.f.${f.key}`));
  const helpText = lookup(`settings.h.${f.key}`) ? t(`settings.h.${f.key}`, f.helpParams || {}) : '';
  const help = helpText ? `<div class="help">${esc(helpText)}</div>` : '';
  switch (f.type) {
    case 'profile':
      return `<div class="field"><div class="lbl">${label}</div>${profileSelectHTML('s_' + f.key, v)}<div class="help">${esc(profileOf(v).summary || '')}</div></div>`;
    case 'select':
      return `<div class="field"><div class="lbl">${label}</div><select id="s_${f.key}">${f.options.map(([k, l]) => `<option value="${esc(k)}" ${k === v ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select>${help}</div>`;
    case 'text':
      return `<div class="field"><div class="lbl">${label}</div><input type="text" id="s_${f.key}" value="${esc(v)}" placeholder="${esc(f.placeholder || '')}">${help}</div>`;
    case 'textarea':
      return `<div class="field"><div class="lbl">${label}</div><textarea id="s_${f.key}" rows="2" placeholder="${esc(f.placeholder || '')}">${esc(v)}</textarea>${help}</div>`;
    case 'number':
      return `<div class="field"><div class="lbl">${label}</div><input type="number" id="s_${f.key}" value="${esc(v)}" min="${f.min ?? ''}">${help}</div>`;
    case 'range':
      return `<div class="field"><div class="lbl">${label}<b id="s_${f.key}_v">${Number(v).toFixed(2)}</b></div><input type="range" id="s_${f.key}" value="${v}" min="${f.min}" max="${f.max}" step="${f.step}">${help}</div>`;
    case 'check':
      return `<div class="field"><label class="check"><input type="checkbox" id="s_${f.key}" ${v ? 'checked' : ''}> ${label}</label>${help}</div>`;
    case 'cli_model': // Claude / Codex 的模型，跟著引擎切換
      return `<div class="field" id="f_${f.key}" ${s.vlm_engine === 'server' ? 'hidden' : ''}><div class="lbl">${label}</div><select id="s_${f.key}">${cliModelOptions(s.vlm_engine, v)}</select>${help}</div>`;
    case 'multi':
      return `<div class="field"><div class="lbl">${label}</div>${f.options.map(([k, l]) => `<label class="check"><input type="checkbox" data-multi="${f.key}" value="${k}" ${v.includes(k) ? 'checked' : ''}> ${esc(l)}</label>`).join('')}${help}</div>`;
    default: return '';
  }
}

function readSettings(body) {
  const out = {};
  for (const sec of SETTINGS_SECTIONS()) {
    for (const f of sec.fields) {
      if (f.type === 'multi') { out[f.key] = $$(`[data-multi="${f.key}"]:checked`, body).map((c) => c.value); continue; }
      const el = $(`#s_${f.key}`, body);
      if (!el) continue;
      if (f.type === 'check') out[f.key] = el.checked;
      else if (f.type === 'range') out[f.key] = parseFloat(el.value);
      else if (f.type === 'number') out[f.key] = parseInt(el.value || '0', 10);
      else out[f.key] = el.value;
    }
  }
  return out;
}

// 與後端 pipeline.config_problem 相同的規則：設定組合不會產生內容時擋下，其他可疑組合提醒
function settingsWarnings(s) {
  if (s.caption_mode === 'trigger_only') return [];
  const vlmUsed = s.use_vlm && ['natural', 'hybrid'].includes(s.caption_mode);
  const vlmTags = s.vlm_tags && s.vlm_tags !== 'off';
  if (!s.use_wd14 && !vlmUsed && !vlmTags) return [['err', t('settings.warn_nothing')]];
  const out = [];
  const engine = s.vlm_engine || 'server';
  if ((vlmUsed || vlmTags) && engine === 'server' && state.system.vlm.backend === 'none') out.push(['warn', t('settings.vlm_server_off')]);
  if (engine !== 'server') {
    const st = state.system.cli?.[engine];
    if (st && !st.available) out.push(['warn', t(`settings.cli_${st.reason}`, { engine: vlmEngineLabel(engine) })]);
    if ((vlmUsed || vlmTags) && s.vlm_nsfw) out.push(['info', t('settings.cli_nsfw')]);
  }
  if (s.use_vlm && !vlmUsed) out.push(['warn', t('settings.warn_vlm_ignored')]);
  // 自然語句模式卻沒開 VLM：不會產生句子，沒有句子的圖片 caption 會退回成標籤（build_caption 的 nl or body）
  if (s.caption_mode === 'natural' && !s.use_vlm) out.push(['warn', t('settings.warn_natural_no_vlm')]);
  if (s.include_rating && !s.use_wd14) out.push(['warn', t('settings.warn_rating_needs_wd14')]);
  if (s.caption_mode === 'natural' && vlmUsed && (s.use_wd14 || vlmTags)) out.push(['info', t('settings.warn_natural_tags_unused')]);
  return out;
}

function renderSettings(body) {
  const s = state.project.settings;
  const lt = state.system.lora_types[s.lora_type];
  body.innerHTML = '<div id="setWarn"></div>' + SETTINGS_SECTIONS().map((sec) => `<details class="section" ${sec.open ? 'open' : ''}><summary>${esc(t(`settings.sec.${sec.id}`))}</summary><div class="inner">
      ${sec.fields.map((f) => fieldHTML(f, s)).join('')}
      ${sec.id === 'basic' && lt ? `<ul class="tips">${lt.tips.map((x) => `<li>${md(x)}</li>`).join('')}</ul>` : ''}
    </div></details>`).join('') + `
    <div class="sticky-save"><button class="btn primary grow" id="saveSettings">${esc(t('settings.save'))}</button><button class="btn" id="applyMenuBtn" title="${esc(t('settings.apply_title'))}">${esc(t('settings.apply_existing'))} ▾</button></div>`;
  $$('input[type=range]', body).forEach((r) => { r.oninput = () => { $(`#${r.id}_v`, body).textContent = Number(r.value).toFixed(2); }; });
  const showWarnings = () => {
    $('#setWarn', body).innerHTML = settingsWarnings(readSettings(body)).map(([k, m]) => `<div class="alert ${k}">${esc(m)}</div>`).join('');
  };
  showWarnings();
  // 換引擎時更新模型清單（伺服器 VLM 沒有可選的模型）
  $('#s_vlm_engine', body).onchange = (e) => {
    $('#f_vlm_cli_model', body).hidden = e.target.value === 'server';
    $('#s_vlm_cli_model', body).innerHTML = cliModelOptions(e.target.value, '');
  };
  let dirty = false;
  body.oninput = () => { dirty = true; $('#saveSettings', body).textContent = t('settings.save') + ' •'; showWarnings(); };

  $('#s_profile', body).onchange = async (e) => {
    const p = profileOf(e.target.value);
    if (await confirmBox(t('settings.switch_profile_confirm', { name: p.name }))) {
      state.project = await api(`/projects/${state.project.id}`, { method: 'PATCH', body: { settings: { profile: p.key }, reset_to_profile: true } });
      toast(t('settings.profile_applied'), 'ok'); renderProjectHead(); renderSide(); reloadImages();
    } else { e.target.value = s.profile; }
  };
  $('#s_lora_type', body).onchange = async (e) => {
    const tp = state.system.lora_types[e.target.value];
    const groups = tp.prune_groups.map((g) => state.system.prune_groups[g]).join(', ') || t('settings.none');
    if (await confirmBox(t('settings.lora_type_confirm', { name: tp.name, groups }), { ok: t('settings.apply') })) {
      $$('[data-multi=prune_groups]', body).forEach((c) => { c.checked = tp.prune_groups.includes(c.value); });
    }
    dirty = true;
  };

  const save = async () => {
    state.project = await api(`/projects/${state.project.id}`, { method: 'PATCH', body: { settings: readSettings(body) } });
    dirty = false;
    renderProjectHead(); renderSide(); await reloadImages();
    toast(t('settings.saved'), 'ok', 5000);
  };
  $('#saveSettings', body).onclick = () => save().catch((e) => toast(e.message, 'err'));
  $('#applyMenuBtn', body).onclick = (e) => {
    e.currentTarget.parentElement.classList.add('dropdown');
    dropdown(e.currentTarget, [
      { label: t('settings.reapply'), help: t('settings.reapply_help'), onClick: () => applyBulk('reapply', dirty ? save : null) },
      { label: t('settings.filter'), help: t('settings.filter_help'), onClick: () => applyBulk('filter', dirty ? save : null) },
      { label: t('settings.clear_nl'), onClick: () => applyBulk('clear_nl', null) },
    ]);
  };
}

function vlmEngineLabel(k) {
  if (k === 'server') return t('settings.vlm_engine_server', { model: state.system.vlm.model || state.system.vlm.backend });
  const st = state.system.cli?.[k];
  return t(`settings.vlm_engine_${k}`) + (st && !st.available ? ` — ${t(`settings.cli_${st.reason}_short`)}` : '');
}

function cliModelOptions(engine, value) {
  const models = state.system.cli?.[engine]?.models || [];
  const def = models[0]?.name || '';
  return [['', t('settings.cli_model_default', { model: def })], ...models.map((m) => [m.name, m.label === m.name ? m.name : `${m.name} · ${m.label}`])]
    .map(([k, l]) => `<option value="${esc(k)}" ${k === (value || '') ? 'selected' : ''}>${esc(l)}</option>`).join('');
}

// Claude / Codex 的引擎和模型選擇（AI 標註、AI 修正共用）
function cliPicker() {
  const cli = state.system.cli || {}, s = state.project.settings;
  const first = ['claude', 'codex'].find((e) => cli[e]?.available) || 'claude';
  let engine = ['claude', 'codex'].includes(s.vlm_engine) && cli[s.vlm_engine]?.available ? s.vlm_engine : first;
  const html = `<div class="field"><div class="lbl">${esc(t('refine.engine'))}</div><div class="seg">${['claude', 'codex'].map((e) => `<button class="btn sm" data-e="${e}" ${cli[e]?.available ? '' : 'disabled'} title="${esc(cli[e]?.available ? '' : t(`settings.cli_${cli[e]?.reason || 'not_installed'}`, { engine: vlmEngineLabel(e) }))}">${esc(t(`settings.vlm_engine_${e}`))}</button>`).join('')}</div></div>
      <div class="field"><div class="lbl">${esc(t('settings.f.vlm_cli_model'))}</div><select id="rfModel"></select></div>
      ${!cli.claude?.available && !cli.codex?.available ? `<div class="alert warn">${esc(t('refine.none_available'))}</div>` : ''}`;
  const bind = (body) => {
    const draw = () => {
      $$('[data-e]', body).forEach((b) => b.classList.toggle('active', b.dataset.e === engine));
      $('#rfModel', body).innerHTML = cliModelOptions(engine, engine === s.vlm_engine ? s.vlm_cli_model : '');
    };
    $$('[data-e]', body).forEach((b) => { b.onclick = () => { engine = b.dataset.e; draw(); }; });
    draw();
  };
  return { html, bind, engine: () => engine, ready: () => !!cli[engine]?.available };
}

// 直接用已登入的 Claude / Codex CLI 標註（背景工作）；ids = null 時可以選未完成或全部
async function aiTagDialog(ids = null) {
  const s = state.project.settings;
  const scopeOf = (scope) => (ids ? state.images.filter((i) => ids.includes(i.id))
    : scope === 'pending' ? state.images.filter((i) => ['pending', 'error'].includes(i.status)) : state.images);
  if (!state.images.length) { toast(t('ai.nothing'), 'warn'); return; }
  const nlUsed = ['natural', 'hybrid'].includes(s.caption_mode);
  const contents = nlUsed ? ['both', 'tags', 'caption'] : ['tags'];
  const content0 = s.caption_mode === 'natural' ? 'caption' : nlUsed ? 'both' : 'tags';
  const pending = scopeOf('pending').length;
  const picker = cliPicker();
  const body = h(`<div class="refine">
      <p>${esc(t('ai.intro'))}</p>
      ${picker.html}
      <div class="field"><div class="lbl">${esc(t('ai.content'))}</div><select id="aiContent">${contents.map((k) => `<option value="${k}" ${k === content0 ? 'selected' : ''}>${esc(t(`ai.content_${k}`))}</option>`).join('')}</select>
        ${nlUsed ? '' : `<div class="help">${esc(t('ai.no_nl'))}</div>`}</div>
      <div class="field" id="aiSourceBox"><div class="lbl">${esc(t('ai.tag_source'))}</div><select id="aiSource">${['only', 'merge'].map((k) => `<option value="${k}" ${k === (s.vlm_tags === 'merge' ? 'merge' : 'only') ? 'selected' : ''}>${esc(t(`ai.tag_${k}`))}</option>`).join('')}</select></div>
      ${ids ? '' : `<div class="field"><div class="lbl">${esc(t('ai.scope'))}</div><select id="aiScope">
        <option value="pending" ${pending ? 'selected' : ''} ${pending ? '' : 'disabled'}>${esc(t('ai.scope_pending', { n: pending }))}</option>
        <option value="all" ${pending ? '' : 'selected'}>${esc(t('ai.scope_all', { n: state.images.length }))}</option></select></div>`}
      <div class="alert info" id="aiInfo"></div></div>`);
  const m = modal({
    title: t('ai.title'), body,
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('ai.start', { n: 0 }), primary: true, onClick: async (close) => {
        if (!picker.ready()) return;
        const scope = ids ? null : $('#aiScope', body).value;
        const job = await api(`/projects/${state.project.id}/ai-tag`, { method: 'POST', body: {
          engine: picker.engine(), model: $('#rfModel', body).value, content: $('#aiContent', body).value,
          tag_mode: $('#aiSource', body).value, ids, only_untagged: scope === 'pending' } });
        close();
        state.project = await api(`/projects/${state.project.id}`); // 選擇存進了專案設定
        renderSide();
        toast(t('ai.started', { n: job.total }), 'ok');
        watchJob(job.id);
      } },
    ],
  });
  const btn = $('.modal-foot .primary', m.el);
  const draw = () => {
    const content = $('#aiContent', body).value;
    $('#aiSourceBox', body).hidden = content === 'caption';
    const list = scopeOf(ids ? null : $('#aiScope', body).value);
    const replaced = list.filter((i) => (content !== 'caption' && i.tags.length) || (content !== 'tags' && i.nl_caption)).length;
    btn.textContent = t('ai.start', { n: list.length }); btn.disabled = !list.length;
    $('#aiInfo', body).textContent = [replaced ? t('ai.replaced', { n: replaced }) : '', t('ai.saved'), t('ai.cost')].filter(Boolean).join(' ');
  };
  picker.bind(body);
  $('#aiContent', body).onchange = draw;
  if (!ids) $('#aiScope', body).onchange = draw;
  draw();
}

// 用已登入的 Claude / Codex CLI 看圖修正標註（背景工作）；ids = null 時處理所有標註完成的圖片
async function refineDialog(ids = null) {
  const pool = state.images.filter((i) => i.status === 'done' && (i.tags.length || i.nl_caption));
  const n = ids ? pool.filter((i) => ids.includes(i.id)).length : pool.length;
  if (!n) { toast(t('refine.nothing'), 'warn'); return; }
  const hasNl = pool.some((i) => i.nl_caption);
  const picker = cliPicker();
  const body = h(`<div class="refine">
      <p>${esc(t('refine.intro'))}</p>
      ${picker.html}
      <div class="field"><div class="lbl">${esc(t('refine.target'))}</div><select id="rfTarget">${['both', 'tags', 'caption'].map((k) => `<option value="${k}" ${!hasNl && k === 'tags' ? 'selected' : ''}>${esc(t(`refine.target_${k}`))}</option>`).join('')}</select></div>
      <div class="field"><div class="lbl">${esc(t('refine.instructions'))}</div><textarea id="rfIns" rows="2" placeholder="${esc(t('refine.instructions_ph'))}"></textarea></div>
      <div class="alert info">${esc(t(ids ? 'refine.scope_selected' : 'refine.scope_all', { n }))} ${esc(t('refine.cost'))}</div></div>`);
  picker.bind(body);
  modal({
    title: t('refine.title'), body,
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('refine.start', { n }), primary: true, onClick: async (close) => {
        if (!picker.ready()) return;
        const job = await api(`/projects/${state.project.id}/refine`, { method: 'POST', body: {
          engine: picker.engine(), model: $('#rfModel', body).value, target: $('#rfTarget', body).value, instructions: $('#rfIns', body).value, ids } });
        close();
        toast(t('refine.started', { n: job.total }), 'ok');
        watchJob(job.id);
      } },
    ],
  });
}

async function undoRefine(ids) {
  const n = (ids ? state.images.filter((i) => ids.includes(i.id)) : state.images).filter((i) => i.refined).length;
  if (!n) { toast(t('refine.undo_nothing'), 'warn'); return; }
  if (!await confirmBox(t('refine.undo_confirm', { n }))) return;
  try {
    const r = await api(`/projects/${state.project.id}/bulk`, { method: 'POST', body: { action: 'undo_refine', ids } });
    toast(t('refine.undone', { n: r.changed }), 'ok');
    reloadImages(); refreshEditor();
  } catch (e) { toast(e.message, 'err'); }
}

async function applyBulk(action, saveFirst) {
  try {
    if (saveFirst) await saveFirst();
    if (action !== 'filter' && !await confirmBox(t(action === 'reapply' ? 'settings.reapply_confirm' : 'settings.clear_nl_confirm'))) return;
    const r = await api(`/projects/${state.project.id}/bulk`, { method: 'POST', body: { action } });
    toast(t('bulk.updated', { n: r.changed }), 'ok');
    reloadImages();
  } catch (e) { toast(e.message, 'err'); }
}

async function renderStats(body) {
  body.innerHTML = `<div class="muted">${esc(t('common.loading'))}</div>`;
  const st = await api(`/projects/${state.project.id}/stats`);
  const max = st.tags[0]?.count || 1;
  body.innerHTML = `
    <div class="stat-top">${Object.entries(st.ratings).map(([k, v]) => k === 'unknown' ? `<span class="badge">${esc(t('rating.none'))} ${v}</span>` : `<span class="badge r-${k}">${esc(ratingName(k))} ${v}</span>`).join('')}</div>
    <div class="row" style="margin-bottom:8px"><input type="search" id="statFilter" placeholder="${esc(t('stats.filter_ph', { n: st.unique_tags }))}"></div>
    <div class="muted" style="font-size:12px;margin-bottom:6px">${esc(t('stats.help'))}</div>
    <div id="statList"></div>`;
  const list = $('#statList', body);
  const draw = (q) => {
    const rows = st.tags.filter((x) => !q || x.tag.toLowerCase().includes(q)).slice(0, 400);
    list.innerHTML = rows.map((x) => `<div class="stat-row" data-tag="${esc(x.tag)}">
      <span class="t" title="${esc(x.tag)}">${esc(x.tag)}</span><span class="bar"><i style="width:${(x.count / max) * 100}%"></i></span>
      <span class="c">${x.count}</span>
      <span class="a"><button class="icon-btn" data-a="rm" title="${esc(t('stats.remove_all'))}">🗑</button><button class="icon-btn" data-a="rep" title="${esc(t('stats.replace'))}">✎</button><button class="icon-btn" data-a="bl" title="${esc(t('stats.blacklist'))}">⛔</button></span></div>`).join('')
      || `<div class="muted">${esc(t('stats.no_tags'))}</div>`;
  };
  draw('');
  $('#statFilter', body).oninput = (e) => draw(e.target.value.toLowerCase());
  list.onclick = async (e) => {
    const row = e.target.closest('.stat-row');
    if (!row) return;
    const tag = row.dataset.tag;
    const a = e.target.closest('button')?.dataset.a;
    const pid = state.project.id;
    try {
      if (!a) { $('#fSearch').value = tag; state.filter.search = tag; renderGallery(); return; }
      if (a === 'rm' && await confirmBox(t('stats.remove_confirm', { tag }))) {
        const r = await api(`/projects/${pid}/bulk`, { method: 'POST', body: { action: 'remove', tags: [tag] } });
        toast(t('stats.removed', { n: r.changed }), 'ok'); reloadImages();
      }
      if (a === 'rep') replaceDialog(tag, null);
      if (a === 'bl') {
        const bl = [state.project.settings.blacklist, tag].filter(Boolean).join(', ');
        state.project = await api(`/projects/${pid}`, { method: 'PATCH', body: { settings: { blacklist: bl } } });
        await api(`/projects/${pid}/bulk`, { method: 'POST', body: { action: 'remove', tags: [tag] } });
        toast(t('stats.blacklisted', { tag }), 'ok'); reloadImages();
      }
    } catch (err) { toast(err.message, 'err'); }
  };
}

function replaceDialog(find, ids) {
  modal({
    title: t('replace.title'), size: 'mid',
    body: `<div class="row"><div class="field grow"><div class="lbl">${esc(t('replace.find'))}</div><input type="text" id="rpFind" value="${esc(find)}" ${find ? '' : 'autofocus'}></div>
           <div class="field grow"><div class="lbl">${esc(t('replace.with'))}</div><input type="text" id="rpRepl" ${find ? 'autofocus' : ''}></div></div>
           <p class="muted">${esc(ids ? t('replace.scope_selected', { n: ids.length }) : t('replace.scope_all'))}</p>`,
    actions: [{ label: t('common.cancel'), onClick: (c) => c() }, { label: t('replace.action'), primary: true, onClick: async (close, el) => {
      const r = await api(`/projects/${state.project.id}/bulk`, { method: 'POST', body: { action: 'replace', ids, find: $('#rpFind', el).value, replace: $('#rpRepl', el).value } });
      toast(t('bulk.updated', { n: r.changed }), 'ok'); close(); reloadImages();
    } }],
  });
}

async function renderSideGuide(body) {
  const p = await api(`/profiles/${state.project.settings.profile}`);
  body.innerHTML = guideHTML(p, true);
  bindCopy(body);
}

function bindCopy(root) {
  $$('[data-copy]', root).forEach((b) => { b.onclick = () => copyText(b.parentElement.querySelector('code').innerText); });
}

/* ---------------------------------------------------------------- 單張編輯器 */
let editor = null;
let edCroppedView = false;  // 編輯器顯示裁掉邊框後的圖（同一次編輯換圖時保留）

/** opts.ids：只在這些圖之間切換；opts.cropped：先顯示裁掉邊框後的圖（審查裁切結果用）；opts.onClose：關閉後呼叫。 */
function openEditor(id, opts = {}) {
  const list = opts.ids ? state.images.filter((i) => opts.ids.includes(i.id)) : filteredImages();
  let idx = list.findIndex((i) => i.id === id);
  if (idx < 0) return;
  edCroppedView = !!opts.cropped;
  const body = h(`<div class="editor">
      <div class="ed-img"><img id="edImg" alt=""><div class="ed-crop" id="edCrop" hidden><div></div></div><button class="btn sm ed-view" id="edView" hidden></button></div>
      <div class="ed-panel">
        <div class="ed-meta" id="edMeta"></div>
        <div id="edAlerts"></div>
        <div><div class="field" style="margin:0"><div class="lbl">${esc(t('editor.tags'))} <small>${esc(t('editor.tags_help'))}</small></div></div>
          <div class="chips" id="edChips"></div></div>
        <div class="field" style="margin:0"><div class="lbl">${esc(t('editor.nl'))} <small>${esc(t('editor.nl_help'))}</small></div><textarea id="edNl" rows="4" placeholder="${esc(t('editor.nl_ph'))}"></textarea></div>
        <div class="field" style="margin:0"><div class="lbl">${esc(t('editor.final'))}<span class="tok" id="edTok"></span></div><div class="preview" id="edPreview"></div></div>
        <div class="row" style="flex-wrap:wrap">
          <button class="btn" id="edRetag">▶ ${esc(t('editor.retag'))}</button>
          <button class="btn" id="edCopy">${esc(t('editor.copy'))}</button>
          <button class="btn" id="edUpscale">⤢ ${esc(t('upscale.upscale_one'))}</button>
          <button class="btn" id="edRestore" hidden>↺ ${esc(t('upscale.restore'))}</button>
          <button class="btn danger" id="edDelete">${esc(t('editor.delete'))}</button>
          <span class="grow"></span>
          <button class="btn" id="edPrev" title="←">‹ ${esc(t('editor.prev'))}</button><button class="btn" id="edNext" title="→">${esc(t('editor.next'))} ›</button>
        </div>
        <div class="muted" style="font-size:12px">${esc(t('editor.autosave'))}</div>
      </div></div>`);
  const m = modal({ title: t('editor.title_simple'), body, size: 'wide', onClose: () => { document.removeEventListener('keydown', keys); resize.disconnect(); editor = null; opts.onClose?.(); } });
  const title = $('.modal-head h3', m.el);
  let tags = [], cur = null;
  const tagSuggest = h('<datalist id="tagSuggest"></datalist>');
  body.append(tagSuggest);
  api(`/projects/${state.project.id}/stats`).then((st) => { tagSuggest.innerHTML = st.tags.slice(0, 2000).map((x) => `<option value="${esc(x.tag)}">`).join(''); }).catch(() => {});

  const persist = async (fields) => {
    try {
      const updated = await api(`/projects/${state.project.id}/images/${cur.id}`, { method: 'PATCH', body: fields });
      const i = state.images.findIndex((x) => x.id === updated.id);
      if (i >= 0) state.images[i] = updated;
      cur = updated;
      showPreview();
      renderGallery();
    } catch (e) { toast(t('editor.save_failed', { error: e.message }), 'err'); }
  };
  const saveTags = debounce(() => persist({ tags }), 350);
  const saveNl = debounce(() => persist({ nl_caption: $('#edNl', body).value }), 700);

  function showPreview() {
    $('#edPreview', body).textContent = cur.caption || t('editor.empty');
    const limit = profileOf(state.project.settings.profile).token_limit || 75;
    const over = cur.token_estimate > limit;
    $('#edTok', body).className = 'tok' + (over ? ' over' : '');
    $('#edTok', body).textContent = t('editor.tokens', { n: cur.token_estimate }) + (over && limit === 75 ? t('editor.tokens_over') : '');
    const alerts = [];
    if (cur.flag) alerts.push(`<div class="alert err">⚠ ${esc(cur.flag)}</div>`);
    if (cur.error) alerts.push(`<div class="alert warn">${esc(cur.error)}</div>`);
    $('#edAlerts', body).innerHTML = alerts.join('');
    const manual = cur.blocks?.override != null;
    const frameManual = cur.frame?.override != null;
    const cs = cur.cropped_size && (cur.frame_cropped || edCroppedView) ? cur.cropped_size : null;
    $('#edMeta', body).innerHTML = `<b style="color:var(--text)">${esc(cur.original_name)}</b> · ${cur.width}×${cur.height}${cs
      ? ` <span class="badge" title="${esc(cropNote(cur))}">✂ ${esc(t('frames.cropped_size', { w: cs[0], h: cs[1] }))}</span>` : ''}${cur.upscale
      ? ` <span class="badge up" title="${esc(upscaledNote(cur))}">${cur.upscale.scale === 1
        ? `✧ ${esc(t('upscale.editor_info_denoise', { noise: cur.upscale.noise }))}`
        : `⤢ ${esc(t('upscale.editor_info', { scale: cur.upscale.scale, w: cur.upscale.original.width, h: cur.upscale.original.height }))}`}</span>` : ''} ${ratingBadge(cur.rating)}
      <span class="badge"><span class="st ${cur.status}" style="width:8px;height:8px;border:0;border-radius:50%;display:inline-block"></span>${esc(statusName(cur.status))}</span>
      <button class="btn sm ${cur.has_blocks ? 'active' : ''}" id="edBlocks" title="${esc(t('blocks.ed_help'))}">▭ ${esc(t(cur.has_blocks ? 'blocks.ed_has' : 'blocks.ed_none'))}${manual ? ` · ${esc(t('blocks.ed_manual'))}` : ''}</button>
      ${manual ? `<button class="btn sm ghost" id="edBlocksReset" title="${esc(t('blocks.ed_reset'))}">↺</button>` : ''}
      <button class="btn sm ${cur.has_frame ? 'active' : ''}" id="edFrame" title="${esc((cur.has_frame ? frameNote(cur) + '\n' : '') + (cur.frame_cropped ? cropNote(cur) + '\n' : '') + t('frames.ed_help'))}">▣ ${esc(t(cur.has_frame ? 'frames.ed_has' : cur.frame == null ? 'frames.ed_unscanned' : 'frames.ed_none'))}${frameManual ? ` · ${esc(t('blocks.ed_manual'))}` : ''}${cur.frame_cropped ? ` · ✂ ${esc(t('frames.ed_cropped'))}` : ''}</button>
      ${frameManual ? `<button class="btn sm ghost" id="edFrameReset" title="${esc(t('frames.ed_reset'))}">↺</button>` : ''}`;
    $('#edBlocks', body).onclick = () => persist({ has_blocks: !cur.has_blocks });
    $('#edFrame', body).onclick = () => persist({ has_frame: !cur.has_frame });
    if (frameManual) $('#edFrameReset', body).onclick = () => persist({ clear_frame_override: true });
    $('#edRestore', body).hidden = !cur.upscale;
    if (manual) $('#edBlocksReset', body).onclick = () => persist({ clear_blocks_override: true });
    setImg();
    placeCrop();
  }

  // 原圖 / 裁掉邊框後（cropped_url = 匯出、訓練時實際用的圖）
  function setImg() {
    const el = $('#edImg', body), view = $('#edView', body);
    const src = edCroppedView && cur.cropped_url ? cur.cropped_url : cur.image_url;
    if (el.getAttribute('src') !== src) el.src = src;
    view.hidden = !cur.cropped_url;
    view.classList.toggle('active', edCroppedView);
    view.textContent = edCroppedView ? `↩ ${t('frames.view_original')}` : `✂ ${t('frames.view_cropped')}`;
    view.title = t(edCroppedView ? 'frames.view_original_help' : 'frames.view_cropped_help');
  }
  $('#edView', body).onclick = () => { edCroppedView = !edCroppedView; showPreview(); };

  // 匯出 / 訓練時會裁掉的部分調暗，虛線框是留下來的範圍（圖片用 object-fit: contain 置中，依實際顯示的位置計算）
  function placeCrop() {
    const img = $('#edImg', body), box = $('#edCrop', body);
    const cr = cur?.frame_cropped && cur.frame?.crop;
    if (!cr || !img.naturalWidth || img.getAttribute('src') !== cur.image_url) { box.hidden = true; return; }
    const W = img.clientWidth, H = img.clientHeight;
    const k = Math.min(W / img.naturalWidth, H / img.naturalHeight);
    const cw = img.naturalWidth * k, ch = img.naturalHeight * k;
    Object.assign(box.style, { left: `${img.offsetLeft + (W - cw) / 2}px`, top: `${img.offsetTop + (H - ch) / 2}px`, width: `${cw}px`, height: `${ch}px` });
    Object.assign(box.firstElementChild.style, { left: `${(cr.left || 0) * cw}px`, top: `${(cr.top || 0) * ch}px`,
      right: `${(cr.right || 0) * cw}px`, bottom: `${(cr.bottom || 0) * ch}px` });
    box.title = cropNote(cur);
    box.hidden = false;
  }
  $('#edImg', body).onload = placeCrop;
  const resize = new ResizeObserver(() => placeCrop());
  resize.observe($('.ed-img', body));

  function drawChips() {
    const wrap = $('#edChips', body);
    wrap.innerHTML = '';
    let dragFrom = -1;
    tags.forEach((tg, i) => {
      const c = h(`<span class="chip" draggable="true">${esc(tg)}<button title="${esc(t('editor.remove_tag'))}">×</button></span>`);
      $('button', c).onclick = () => { tags.splice(i, 1); drawChips(); saveTags(); };
      c.ondragstart = (e) => { dragFrom = i; c.classList.add('dragging'); e.dataTransfer.effectAllowed = 'move'; };
      c.ondragend = () => c.classList.remove('dragging');
      c.ondragover = (e) => { e.preventDefault(); c.classList.add('over'); };
      c.ondragleave = () => c.classList.remove('over');
      c.ondrop = (e) => {
        e.preventDefault(); c.classList.remove('over');
        if (dragFrom < 0 || dragFrom === i) return;
        const [moved] = tags.splice(dragFrom, 1);
        tags.splice(i, 0, moved); drawChips(); saveTags();
      };
      c.ondblclick = async () => {
        const v = await promptBox(t('editor.edit_tag_title'), t('editor.edit_tag_label'), tg);
        if (v !== null && v.trim()) { tags[i] = v.trim(); drawChips(); saveTags(); }
      };
      wrap.append(c);
    });
    const input = h(`<input class="chip-input" list="tagSuggest" placeholder="${esc(t('editor.add_ph'))}">`);
    input.onkeydown = (e) => {
      if ((e.key === 'Enter' || e.key === ',') && input.value.trim()) {
        e.preventDefault();
        const add = input.value.split(',').map((x) => x.trim()).filter(Boolean).filter((x) => !tags.some((tg) => tg.toLowerCase() === x.toLowerCase()));
        tags.push(...add); drawChips(); saveTags();
        $('.chip-input', body).focus();
      } else if (e.key === 'Backspace' && !input.value && tags.length) {
        tags.pop(); drawChips(); saveTags(); $('.chip-input', body).focus();
      }
    };
    wrap.append(input);
    wrap.onclick = (e) => { if (e.target === wrap) input.focus(); };
  }

  function load(i) {
    idx = i;
    cur = list[idx] && state.images.find((x) => x.id === list[idx].id);
    if (!cur) { m.close(); return; }
    tags = [...cur.tags];
    $('#edNl', body).value = cur.nl_caption || '';
    title.textContent = t('editor.title', { i: idx + 1, n: list.length });
    drawChips(); showPreview();
    $('#edPrev', body).disabled = idx === 0;
    $('#edNext', body).disabled = idx === list.length - 1;
  }

  $('#edNl', body).oninput = saveNl;
  $('#edPrev', body).onclick = () => idx > 0 && load(idx - 1);
  $('#edNext', body).onclick = () => idx < list.length - 1 && load(idx + 1);
  $('#edCopy', body).onclick = () => copyText(cur.caption);
  $('#edUpscale', body).onclick = () => upscaleDialog([cur.id]);
  $('#edRestore', body).onclick = () => restoreUpscaled([cur.id]);
  $('#edDelete', body).onclick = async () => {
    if (!await confirmBox(t('editor.delete_confirm'), { ok: t('common.delete'), danger: true })) return;
    await api(`/projects/${state.project.id}/images/delete`, { method: 'POST', body: { ids: [cur.id] } });
    list.splice(idx, 1);
    state.images = state.images.filter((x) => x.id !== cur.id);
    renderGallery();
    if (!list.length) m.close(); else load(Math.min(idx, list.length - 1));
  };
  $('#edRetag', body).onclick = async () => {
    if (!await confirmBox(t('editor.retag_confirm'))) return;
    startTagging({ ids: [cur.id] });
  };
  const keys = (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
    if ($('#modalRoot').lastElementChild !== m.el) return;
    if (e.key === 'ArrowLeft') $('#edPrev', body).click();
    if (e.key === 'ArrowRight') $('#edNext', body).click();
    if ((e.key === 'c' || e.key === 'C') && !e.ctrlKey && !e.metaKey && !$('#edView', body).hidden) $('#edView', body).click();
  };
  document.addEventListener('keydown', keys);
  editor = {
    refresh: () => {
      const fresh = state.images.find((x) => x.id === cur?.id);
      if (fresh && (fresh.caption !== cur.caption || fresh.status !== cur.status || fresh.error !== cur.error
        || fresh.image_url !== cur.image_url || fresh.frame_cropped !== cur.frame_cropped
        || JSON.stringify(fresh.frame) !== JSON.stringify(cur.frame))) {
        cur = fresh; tags = [...cur.tags]; $('#edNl', body).value = cur.nl_caption || ''; drawChips(); showPreview();
      }
    },
  };
  load(idx);
}

function refreshEditor() {
  if (editor && !['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) editor.refresh();
}

/* ---------------------------------------------------------------- 匯出 */
async function exportDialog() {
  const s = state.project.settings;
  const prof = await api(`/profiles/${s.profile}`);
  const imgs = state.images;
  const pending = imgs.filter((i) => i.status !== 'done').length;
  const flagged = imgs.filter((i) => i.flag).length;
  const sample = imgs.find((i) => i.caption && !i.flag);
  const hints = state.project.training_hints;
  const body = h(`<div>
    <div class="field"><div class="lbl">${esc(t('export.format'))}</div><div class="choice-grid">
      <label class="choice"><input type="radio" name="exFmt" value="civitai" checked><b>Civitai</b><small class="muted">${esc(t('export.civitai_desc'))}</small></label>
      <label class="choice"><input type="radio" name="exFmt" value="kohya"><b>kohya_ss</b><small class="muted">img/&lt;repeats&gt;_&lt;trigger&gt; &lt;class&gt;/</small></label>
      <label class="choice"><input type="radio" name="exFmt" value="jsonl"><b>HF imagefolder</b><small class="muted">metadata.jsonl</small></label>
    </div></div>
    <div class="row">
      <div class="field grow"><div class="lbl">${esc(t('export.image_format'))}</div><select id="exImg"><option value="original">${esc(t('export.keep_format'))}</option><option value="png">PNG</option><option value="jpg">JPG (95)</option><option value="webp">WEBP (95)</option></select></div>
      <div class="field grow"><div class="lbl">${esc(t('export.max_side'))}</div><input type="number" id="exMax" value="0" min="0" step="64"></div>
    </div>
    <div class="row">
      <div class="field grow"><div class="lbl">${esc(t('export.naming'))}</div><select id="exNaming"><option value="original">${esc(t('export.naming_original'))}</option><option value="sequential">${esc(t('export.naming_seq'))}</option></select></div>
      <div class="field grow" id="exRepWrap"><div class="lbl">${esc(t('export.repeats'))}</div><input type="number" id="exRep" value="10" min="1"></div>
    </div>
    <label class="check"><input type="checkbox" id="exDone"> ${esc(t('export.only_done'))}</label>
    ${pending ? `<div class="alert warn" style="margin-top:10px">${esc(t('export.pending_warn', { n: pending }))}</div>` : ''}
    ${flagged ? `<div class="alert err" style="margin-top:10px">${esc(t('export.flagged_warn', { n: flagged }))}</div>` : ''}
    ${!s.trigger ? `<div class="alert warn" style="margin-top:10px">${esc(t('export.no_trigger'))}</div>` : ''}
    <div class="alert info" style="margin-top:12px">${th('export.hints_html', { shuffle: onOff(hints.shuffle_caption), keep: hints.keep_tokens })}</div>
    ${sample ? `<div class="field" style="margin-top:12px"><div class="lbl">${esc(t('export.sample', { file: sample.original_name }))}</div><div class="preview">${esc(sample.caption)}</div></div>` : ''}
    <div class="alert info" style="margin-top:12px">${th('export.civitai_howto_html', { base: prof.civitai_base })}</div>
    <div id="exResult"></div></div>`);
  const syncRep = () => { $('#exRepWrap', body).style.visibility = $('input[name=exFmt]:checked', body).value === 'kohya' ? 'visible' : 'hidden'; };
  $$('input[name=exFmt]', body).forEach((r) => { r.onchange = syncRep; }); syncRep();
  modal({
    title: t('export.title'), body, size: 'mid',
    actions: [{ label: t('common.close'), onClick: (c) => c() }, { label: t('export.build'), primary: true, onClick: async () => {
      const r = await api(`/projects/${state.project.id}/export`, { method: 'POST', body: {
        format: $('input[name=exFmt]:checked', body).value, image_format: $('#exImg', body).value,
        max_side: parseInt($('#exMax', body).value || '0', 10), repeats: parseInt($('#exRep', body).value || '10', 10),
        naming: $('#exNaming', body).value, only_done: $('#exDone', body).checked,
      } });
      const mb = (r.size_bytes / 1048576).toFixed(1);
      const link = `<a href="${esc(r.download_url)}">${esc(r.file)}</a>`;
      $('#exResult', body).innerHTML = `<div class="alert info" style="margin-top:10px">✅ ${th('export.created_html', { link: raw(link), mb })}${r.excluded.length ? esc(t('export.excluded', { n: r.excluded.length })) : ''}</div>`;
      const a = document.createElement('a'); a.href = r.download_url; a.download = r.file; document.body.append(a); a.click(); a.remove();
    } }],
  });
}

/* ================================================================ Civitai 雲端訓練 */
const CIVITAI_ACTIVE = ['unassigned', 'preparing', 'scheduled', 'processing'];

const civitaiTypeOf = (id) => (state.system.civitai?.types || []).find((x) => x.id === id);
const isVideoUrl = (u) => /\.(mp4|webm|mov)(\?|$)/i.test(u);

/** 依 Civitai 文件的公式估價：步數 × 每步單價 + epochs × 每個 epoch 費用，不低於預設配置價格的 80%。 */
function civitaiEstimate(tp, steps, epochs) {
  if (tp.per_step == null || !steps || !epochs) return null;
  return Math.max(Math.round(steps * tp.per_step + epochs * tp.per_epoch), Math.round(tp.default_price * 0.8));
}

function civitaiStatusName(st) {
  const names = {
    unassigned: t('civitai.st_unassigned'), preparing: t('civitai.st_preparing'), scheduled: t('civitai.st_scheduled'),
    processing: t('civitai.st_processing'), succeeded: t('civitai.st_succeeded'), failed: t('civitai.st_failed'),
    expired: t('civitai.st_expired'), canceled: t('civitai.st_canceled'),
  };
  return names[st] || st || '?';
}

function civitaiModerationName(m) {
  const names = { evaluating: t('civitai.mod_evaluating'), underReview: t('civitai.mod_underReview'),
    approved: t('civitai.mod_approved'), rejected: t('civitai.mod_rejected') };
  return names[m] || m || '–';
}

const civitaiRunStatus = (run) => (run.summary || {}).status || run.status;
// 已送出取消、但 Civitai 還沒停下訓練（取消是非同步的，要幾分鐘才會變成 canceled）
const civitaiCanceling = (run) => CIVITAI_ACTIVE.includes(civitaiRunStatus(run)) && !!(run.summary || {}).cancel_requested_at;
const civitaiRunLabel = (run) => (civitaiCanceling(run) ? t('civitai.st_canceling') : civitaiStatusName(civitaiRunStatus(run)));
const civitaiCancelNote = (run) => t('civitai.cancel_pending', { time: fmtClock(run.summary.cancel_requested_at * 1000) });

function fmtDuration(sec) {
  if (sec < 60) return t('civitai.dur_s', { s: Math.max(1, Math.round(sec)) });
  const m = Math.round(sec / 60);
  if (m < 60) return t('civitai.dur_m', { m });
  return t('civitai.dur_hm', { h: Math.floor(m / 60), m: m % 60 });
}

function fmtClock(ms) {
  const d = new Date(ms);
  const opts = { hour: '2-digit', minute: '2-digit' };
  return Math.abs(ms - Date.now()) > 12 * 3600e3 ? d.toLocaleString(i18n.lang, { month: 'numeric', day: 'numeric', ...opts })
    : d.toLocaleTimeString(i18n.lang, opts);
}

/** 訓練進度：百分比、剩餘時間、epoch / 步數（伺服器依 Civitai 的即時追蹤計算）。 */
function civitaiProgressHTML(run) {
  const pr = (run.summary || {}).progress;
  if (!CIVITAI_ACTIVE.includes(civitaiRunStatus(run)) || !pr) return '';
  const phases = { loading_base_model: t('civitai.ph_loading_base_model'), creating_session: t('civitai.ph_creating_session'),
    copying_previous_epoch: t('civitai.ph_copying_previous_epoch'), running: t('civitai.ph_running'), training: t('civitai.ph_running'),
    uploading: t('civitai.ph_uploading') };
  const parts = [];
  if (pr.stage === 'queued') {
    parts.push(pr.queue_ahead != null ? t('civitai.queue_ahead', { n: pr.queue_ahead }) : t('civitai.queue_waiting'));
    if (pr.start_at) parts.push(t('civitai.start_at', { time: fmtClock(Date.parse(pr.start_at)) }));
  } else {
    if (pr.phase) parts.push(phases[pr.phase] || pr.phase);
    if (pr.epochs_total) parts.push(t('civitai.prog_epochs', { done: pr.epochs_done, total: pr.epochs_total, left: pr.epochs_total - pr.epochs_done }));
    if (pr.step != null && pr.total_steps) parts.push(t('civitai.prog_steps', { step: pr.step, total: pr.total_steps, left: pr.total_steps - pr.step }));
    if (pr.seconds_per_step) parts.push(t('civitai.prog_speed', { sps: pr.seconds_per_step.toFixed(2) }));
    if (pr.elapsed_seconds != null) parts.push(t('civitai.prog_elapsed', { time: fmtDuration(pr.elapsed_seconds) }));
  }
  const pct = pr.percent;
  const remain = pr.remaining_seconds != null
    ? t('civitai.prog_remaining', { time: fmtDuration(pr.remaining_seconds), at: fmtClock(Date.now() + pr.remaining_seconds * 1000) }) : '';
  return `<div class="cv-prog">
    <div class="cv-prog-top"><b>${pct != null ? `${pct < 10 ? pct.toFixed(1) : Math.floor(pct)}%` : esc(t('civitai.prog_unknown'))}</b>
      <span class="muted" title="${esc(t('civitai.prog_remaining_hint'))}">${esc(remain)}</span></div>
    <div class="progress"><i style="width:${pct ?? 0}%"></i></div>
    ${parts.length ? `<div class="muted cv-prog-detail">${parts.map(esc).join(' · ')}</div>` : ''}
    ${pr.error ? `<div class="alert warn">${esc(pr.error)}</div>` : ''}
  </div>`;
}

function civitaiRunHTML(run) {
  const sm = run.summary || { epochs: [] };
  const st = sm.status || run.status;
  const cls = st === 'succeeded' ? 'ok' : ['failed', 'expired', 'canceled'].includes(st) ? 'err' : 'warn';
  const when = new Date(run.created_at * 1000).toLocaleString(i18n.lang);
  // 實際扣款看 Civitai 的交易紀錄（預扣＋結算追加−退款）；訓練中 cost 是 0，舊紀錄沒有交易紀錄就用送出時的費用
  const cost = sm.charged ?? (sm.cost || run.cost);
  const pm = sm.params;
  const paramsLine = [
    pm ? t('civitai.run_params', { steps: pm.steps ?? '–', epochs: pm.epochs ?? '–', lr: pm.lr ?? '–',
      dim: pm.networkDim ?? '–', alpha: pm.networkAlpha ?? '–', optimizer: pm.optimizerType ?? '–' }) : '',
    sm.priority ? t('civitai.run_priority', { p: t(`civitai.prio_${sm.priority}`) }) : '',
  ].filter(Boolean).join(' · ');
  // 已過期的任務在 Civitai 上已不存在，舊的下載連結也失效了
  const imported = new Map((run.a1111 || []).map((x) => [x.epoch, x]));
  const a1111On = state.system.a1111?.configured;
  const epochs = st === 'expired' ? '' : (sm.epochs || []).filter((e) => e.available && e.url).map((e) => `<div class="cv-epoch">
      <a class="btn sm" href="${esc(e.url)}" target="_blank" rel="noopener">⬇ ${esc(t('civitai.epoch', { n: e.epoch }))}</a>
      ${a1111On ? `<button class="btn sm" data-a1111="${e.epoch}" title="${esc(t('civitai.a1111_help', { folder: state.system.a1111.subfolder }))}">${imported.has(e.epoch) ? '✓' : '→'} A1111</button>` : ''}
      ${imported.has(e.epoch) ? `<span class="badge ok" title="${esc(imported.get(e.epoch).relative_path)}">${esc(t('civitai.a1111_in', { name: imported.get(e.epoch).name }))}</span>` : ''}
      ${e.samples.map((u) => `<a href="${esc(u)}" target="_blank" rel="noopener">${isVideoUrl(u)
    ? `<video src="${esc(u)}" muted loop autoplay playsinline preload="metadata"></video>`
    : `<img src="${esc(u)}" alt="" loading="lazy">`}</a>`).join('')}
    </div>`).join('');
  return `<div class="cv-run" data-wid="${esc(run.workflow_id)}">
    <div class="cv-run-head"><span class="badge"><span class="dot ${cls}"></span>${esc(civitaiRunLabel(run))}</span>
      <span class="muted">${esc(when)} · ${esc(civitaiTypeOf(run.ecosystem)?.label || run.ecosystem)} · ${esc(t('civitai.images', { n: run.image_count }))}
      ${cost != null ? ` · ${esc(t('civitai.cost', { cost }))}` : ''}${sm.refunded ? ` · ${esc(t('civitai.refunded', { n: sm.refunded }))}` : ''} · ${esc(t('civitai.moderation'))}：${esc(civitaiModerationName(sm.moderation))}</span>
      <span class="spacer"></span>
      ${sm.request ? `<button class="btn sm" data-retrain>${esc(t('civitai.retrain'))}</button>` : ''}
      ${CIVITAI_ACTIVE.includes(st) ? `<button class="btn sm danger" data-cancel>${esc(t(civitaiCanceling(run) ? 'civitai.cancel_again' : 'civitai.cancel'))}</button>` : ''}</div>
    ${civitaiCanceling(run) ? `<div class="alert info" style="margin-top:8px">${esc(civitaiCancelNote(run))}</div>` : ''}
    ${paramsLine ? `<div class="muted cv-params">${esc(paramsLine)}</div>` : ''}
    ${st === 'canceled' && !sm.refunded ? `<div class="muted cv-params">${esc(t('civitai.cancel_no_refund'))}</div>` : ''}
    ${civitaiProgressHTML(run)}
    ${run.error ? `<div class="alert warn">${esc(run.error)}</div>` : ''}
    ${epochs ? `<div class="cv-epochs">${epochs}</div>` : ''}
  </div>`;
}

/** 把一個 epoch 匯入 A1111 / Forge（Forge 自己從 Civitai 下載）。同名但內容不同時問要不要覆蓋。 */
async function civitaiToA1111(wid, epoch, btn) {
  const label = btn.textContent;
  btn.disabled = true; btn.textContent = t('civitai.a1111_importing');
  const send = (overwrite) => api(`/civitai/runs/${wid}/a1111`, { method: 'POST', body: { epoch, overwrite } });
  try {
    let r;
    try {
      r = await send(false);
    } catch (e) {
      if (e.status !== 409) throw e;
      if (!await confirmBox(`${e.message} ${t('civitai.a1111_overwrite')}`, { ok: t('civitai.a1111_overwrite_ok'), danger: true })) return false;
      r = await send(true);
    }
    toast(t(r.status === 'exists' ? 'civitai.a1111_exists' : 'civitai.a1111_done', { path: r.relative_path, prompt: r.prompt }), 'ok', 10000);
    return true;
  } catch (e) {
    toast(e.message, 'err', 10000);
    return false;
  } finally {
    btn.disabled = false; btn.textContent = label;
  }
}

async function civitaiDialog({ focusRuns = false } = {}) {
  const s = state.project.settings;
  const cv = state.system.civitai || { configured: false, types: [], profiles: {}, optimizers: [], lr_schedulers: [] };
  const profDefault = cv.profiles[s.profile] || { type: 'sdxl', model: null, negative: '' };
  const imgs = state.images;
  const pending = imgs.filter((i) => i.status !== 'done').length;
  const flagged = imgs.filter((i) => i.flag).length;
  const nsfw = imgs.some((i) => ['questionable', 'explicit'].includes(i.rating));
  const hints = state.project.training_hints;
  // data-f：該訓練類型有這個參數才顯示（各類型的參數來自 Civitai 規格，見 GET /api/civitai 的 fields）
  const df = (f) => (f ? ` data-f="${f}"` : '');
  const num = (id, label, attrs = '', f = '') => `<div class="field"${df(f)}><div class="lbl" id="${id}Lbl">${esc(label)}</div>
    <input type="number" id="${id}" ${attrs}></div>`;
  const sel = (id, label, opts, f) => `<div class="field"${df(f)}><div class="lbl">${esc(label)}</div><select id="${id}">${
    opts.map((o) => `<option value="${esc(o)}">${esc(o)}</option>`).join('')}</select></div>`;
  const chk = (id, label, f) => `<label class="check"${df(f)}><input type="checkbox" id="${id}"> ${esc(label)}</label>`;
  const sec = (label) => `<div class="cv-sec">${esc(label)}</div>`;
  const typeOptions = [['image', t('civitai.group_image')], ['video', t('civitai.group_video')]].map(([g, label]) => `<optgroup label="${esc(label)}">${
    cv.types.filter((x) => x.group === g).map((x) => `<option value="${esc(x.id)}">${esc(x.label)}${x.preview ? ` (${esc(t('civitai.preview'))})` : ''}</option>`).join('')}</optgroup>`).join('');
  const body = h(`<div>
    ${cv.configured ? '' : `<div class="alert err" style="margin-bottom:12px">${th('civitai.not_configured_html')}</div>`}
    <p class="muted" style="margin-top:0">${esc(t('civitai.intro'))}</p>
    <div class="row" style="align-items:flex-start">
      <div class="field grow"><div class="lbl">${esc(t('civitai.ecosystem'))}</div><select id="cvType">${typeOptions}</select></div>
      <div class="field" style="flex:2" data-f="base_model"><div class="lbl">${esc(t('civitai.base_model'))}</div>
        <input type="text" id="cvModel"><div class="help">${esc(t('civitai.base_model_help'))}</div></div>
    </div>
    <div id="cvTypeNotes"></div>
    ${sec(t('civitai.sec_length'))}
    <div class="cv-grid">
      ${num('cvSteps', t('civitai.steps'), 'min="1" max="10000" step="100"', 'steps')}
      ${num('cvEpochs', t('civitai.epochs'), 'min="1" max="20"', 'epochs')}
      ${num('cvBatch', '', 'min="1" max="4"', 'batch_size')}
    </div>
    <div id="cvPrice" class="alert info" style="margin:0 0 4px"></div>
    <div id="cvViews" style="margin:6px 0 4px"></div>
    ${sec(t('civitai.sec_lr'))}
    <div class="cv-grid">
      ${num('cvLr', t('civitai.lr'), 'min="0" max="1" step="any"', 'lr')}
      ${sel('cvSched', t('civitai.lr_scheduler'), cv.lr_schedulers, 'lr_scheduler')}
      ${sel('cvOpt', t('civitai.optimizer'), cv.optimizers, 'optimizer')}
      ${num('cvSnr', t('civitai.min_snr'), 'min="0" max="20"', 'min_snr_gamma')}
      ${num('cvTeLr', t('civitai.te_lr'), 'min="0" max="1" step="any"', 'text_encoder_lr')}
    </div>
    ${chk('cvTe', t('civitai.train_te'), 'train_text_encoder')}
    ${sec(t('civitai.sec_network'))}
    <div class="cv-grid">
      ${num('cvDim', t('civitai.dim'), 'min="1" max="256"', 'network_dim')}
      ${num('cvAlpha', t('civitai.alpha'), 'min="1" max="256"', 'network_alpha')}
    </div>
    ${sec(t('civitai.sec_data'))}
    <div class="cv-grid">
      ${num('cvNoise', t('civitai.noise_offset'), 'min="0" max="1" step="any"', 'noise_offset')}
      ${num('cvKeep', t('civitai.keep_tokens'), 'min="0" max="10"', 'keep_tokens')}
    </div>
    <div class="field" data-f="trigger_word"><div class="lbl">${esc(t('civitai.trigger_word'))}</div>
      <input type="text" id="cvTrigger"><div class="help">${esc(t('civitai.trigger_word_help'))}</div></div>
    ${chk('cvShuffle', t('civitai.shuffle'), 'shuffle_tokens')}
    ${chk('cvFlip', t('civitai.flip'), 'flip_augmentation')}
    ${sec(t('civitai.sec_continue'))}
    <div class="field" data-f="continue_from"><div class="lbl">${esc(t('civitai.continue_from'))}</div>
      <input type="text" id="cvContinue" placeholder="urn:air:…:lora:civitai:…"><div class="help">${esc(t('civitai.continue_from_help'))}</div></div>
    ${sec(t('civitai.sec_samples'))}
    <div class="field"><div class="lbl">${esc(t('civitai.samples'))}</div><textarea id="cvSamples" rows="3"></textarea></div>
    <div class="field" data-f="sample_negative"><div class="lbl">${esc(t('civitai.sample_negative'))}</div><textarea id="cvNeg" rows="2"></textarea></div>
    <div class="cv-grid">
      ${num('cvCfg', t('civitai.sample_cfg'), 'min="0" max="30" step="any"', 'sample_cfg')}
      ${num('cvStrength', t('civitai.sample_strength'), 'min="0" max="2" step="0.05"', 'sample_strength')}
    </div>
    <p class="muted" id="cvCfgNote" style="font-size:12px;margin:0 0 6px"></p>
    ${sec(t('civitai.sec_upload'))}
    <div class="cv-grid">${num('cvMax', t('civitai.max_side'), 'min="512" max="4096" step="64" value="2048"')}</div>
    <div class="field"><div class="lbl">${esc(t('civitai.priority'))}</div><select id="cvPriority">${(cv.priorities || []).map((p) =>
    `<option value="${esc(p)}"${p === cv.default_priority ? ' selected' : ''}>${esc(t(`civitai.priority_opt_${p}`))}</option>`).join('')}</select>
      <div class="help">${esc(t('civitai.priority_help'))}</div></div>
    <label class="check"><input type="checkbox" id="cvDone" checked> ${esc(t('civitai.only_done'))}</label>
    <label class="check"><input type="checkbox" id="cvMature" ${nsfw ? 'checked' : ''}> ${esc(t('civitai.allow_mature'))}</label>
    <label class="check"><input type="checkbox" id="cvForceUpload"> ${esc(t('civitai.force_upload'))}</label>
    <p class="muted" style="font-size:12px;margin:0 0 6px 24px">${esc(t('civitai.force_upload_help'))}</p>
    <p class="muted" style="font-size:12px;margin:8px 0 0">${esc(t('civitai.not_in_api'))}</p>
    ${pending ? `<div class="alert warn" style="margin-top:8px">${esc(t('export.pending_warn', { n: pending }))}</div>` : ''}
    ${flagged ? `<div class="alert err" style="margin-top:8px">${esc(t('export.flagged_warn', { n: flagged }))}</div>` : ''}
    ${!s.trigger ? `<div class="alert warn" style="margin-top:8px">${esc(t('export.no_trigger'))}</div>` : ''}
    <div id="cvPrep" style="margin-top:12px"></div>
    <h3 style="margin:18px 0 8px;display:flex;align-items:center;gap:8px">${esc(t('civitai.runs'))}<span class="spacer"></span>
      <button class="btn sm" id="cvRefresh">${esc(t('civitai.refresh'))}</button></h3>
    <div id="cvRuns" class="muted">${esc(t('common.loading'))}</div>
    <p class="muted" style="font-size:12px">${esc(t('civitai.link_note'))}</p>
  </div>`);

  let timer = null;
  let prepId = null;
  const stop = () => { if (timer) clearTimeout(timer); timer = null; };

  const loadRuns = async () => {
    const runs = await api(`/projects/${state.project.id}/civitai/runs`);
    const box = $('#cvRuns', body);
    box.classList.toggle('muted', !runs.length);
    box.innerHTML = runs.length ? runs.map(civitaiRunHTML).join('') : esc(t('civitai.no_runs'));
    $$('[data-cancel]', box).forEach((b) => {
      b.onclick = async () => {
        if (!await confirmBox(t('civitai.cancel_confirm'), { danger: true })) return;
        try {
          await api(`/civitai/runs/${b.closest('.cv-run').dataset.wid}/cancel`, { method: 'POST' });
          toast(t('civitai.cancel_sent'), 'ok', 8000);
        } catch (e) { toast(e.message, 'err'); }
        loadRuns();
      };
    });
    $$('[data-retrain]', box).forEach((b) => {
      const run = runs.find((r) => r.workflow_id === b.closest('.cv-run').dataset.wid);
      b.onclick = () => fillFrom(run.summary.request, new Date(run.created_at * 1000).toLocaleString(i18n.lang));
    });
    $$('[data-a1111]', box).forEach((b) => {
      b.onclick = async () => { if (await civitaiToA1111(b.closest('.cv-run').dataset.wid, +b.dataset.a1111, b)) loadRuns(); };
    });
    return runs;
  };

  const renderPrep = (p) => {
    const box = $('#cvPrep', body);
    const lines = [];
    if (p.status === 'uploading') {
      const pct = p.total ? Math.round((p.done / p.total) * 100) : 0;
      lines.push(`<div class="alert info">${esc(t('civitai.uploading', { done: p.done, total: p.total, reused: p.reused }))}<div class="progress" style="margin-top:6px"><i style="width:${pct}%"></i></div></div>`);
    } else if (p.status === 'estimating') {
      lines.push(`<div class="alert info">${esc(t('civitai.estimating'))}</div>`);
    } else if (p.status === 'error') {
      lines.push(`<div class="alert err">${esc(p.error || '')}</div>`);
    } else if (['ready', 'submitting', 'submitted'].includes(p.status)) {
      lines.push(`<div class="alert ${p.insufficient_buzz ? 'err' : 'info'}"><b>${esc(t('civitai.ready', { n: p.image_count, cost: p.cost ?? '?' }))}</b>
        ${p.cost_full ? `<div>${esc(t('civitai.cost_full', { full: p.cost_full }))}</div>` : ''}
        ${p.insufficient_buzz ? `<div>${esc(t('civitai.insufficient'))}</div>` : ''}</div>`);
    }
    if (p.excluded) lines.push(`<div class="alert warn">${esc(t('civitai.excluded', { n: p.excluded }))}</div>`);
    if (p.truncated) {
      lines.push(`<div class="alert warn">${esc(t('civitai.truncated', { n: p.truncated,
        avg: Math.max(1, Math.round((p.truncated_tags || 0) / p.truncated)) }))}</div>`);
    }
    if (p.copies?.length) {
      lines.push(`<div class="alert info">${esc(t('civitai.copies', { n: p.copies.length }))}<ul class="cv-blocked">${
        p.copies.slice(0, 20).map((d) => `<li><b>${esc(d.file)}</b> = ${esc(d.same_as)}</li>`).join('')}</ul></div>`);
    }
    if (p.duplicates?.length) {
      lines.push(`<div class="alert warn">${esc(t('civitai.duplicates', { n: p.duplicates.length }))}<ul class="cv-blocked">${
        p.duplicates.slice(0, 20).map((d) => `<li><b>${esc(d.file)}</b> = ${esc(d.same_as)}</li>`).join('')}</ul></div>`);
    }
    if (p.blocked?.length) {
      lines.push(`<div class="alert warn">${esc(t('civitai.blocked', { n: p.blocked.length }))}<ul class="cv-blocked">${
        p.blocked.slice(0, 20).map((b) => `<li><b>${esc(b.file)}</b> — ${esc(b.reason)}</li>`).join('')}</ul></div>`);
    }
    if (p.status === 'ready') {
      lines.push(`<button class="btn primary" id="cvSubmit" ${p.insufficient_buzz ? 'disabled' : ''}>☁ ${esc(t('civitai.submit', { cost: p.cost ?? '?' }))}</button>`);
    }
    box.innerHTML = lines.join('');
    const sb = $('#cvSubmit', box);
    if (sb) {
      sb.onclick = async () => {
        const msg = t('civitai.submit_confirm', { cost: p.cost ?? '?' });
        if (!await confirmBox(p.cost_full ? `${msg} ${t('civitai.cost_full', { full: p.cost_full })}` : msg)) return;
        sb.disabled = true;
        try {
          await api(`/civitai/prepare/${p.id}/submit`, { method: 'POST' });
          toast(t('civitai.submitted'), 'ok');
          box.innerHTML = '';
          prepId = null;
          await loadRuns();
          pollRuns();
        } catch (e) { toast(e.message, 'err', 8000); sb.disabled = false; }
      };
    }
  };

  const pollPrep = async () => {
    if (!prepId) return;
    try {
      const p = await api(`/civitai/prepare/${prepId}`);
      renderPrep(p);
      if (['uploading', 'estimating'].includes(p.status)) timer = setTimeout(pollPrep, 1000);
    } catch (e) { toast(e.message, 'err'); }
  };

  const pollRuns = async () => {
    stop();
    const runs = await loadRuns().catch(() => []);
    if (focusRuns) {  // 從首頁的訓練進度點進來：直接捲到訓練紀錄
      focusRuns = false;
      $('#cvRuns', body).previousElementSibling.scrollIntoView({ block: 'start' });
    }
    const active = runs.some((r) => CIVITAI_ACTIVE.includes((r.summary || {}).status || r.status));
    if (active && !prepId) timer = setTimeout(pollRuns, 15000);
  };

  $('#cvRefresh', body).onclick = () => loadRuns().catch((e) => toast(e.message, 'err'));

  const currentType = () => civitaiTypeOf($('#cvType', body).value);
  // 訓練量：每張圖大約被看到幾次（步數 × batch ÷ 張數）。太少時衣服、配件等只出現在部分圖片的細節學不完整
  const VIEWS_TARGET = 10;
  const VIEWS_LOW = 8;
  const updateViews = () => {
    const usable = imgs.filter((i) => !i.flag);
    let n = usable.filter((i) => !$('#cvDone', body).checked || i.status === 'done').length;
    // 還沒有標註完成的圖片時（剛匯入、還沒標註），先用全部圖片估算，不然這裡會整個不見
    const estimate = !n && usable.length > 0;
    if (estimate) n = usable.length;
    const steps = parseInt($('#cvSteps', body).value, 10);
    const batch = parseInt($('#cvBatch', body).value, 10) || 1;
    const box = $('#cvViews', body);
    if (!n || !steps) { box.innerHTML = ''; return; }
    const views = (steps * batch) / n;
    const suggest = Math.min(10000, Math.ceil((n * VIEWS_TARGET) / batch / 100) * 100);
    const low = views < VIEWS_LOW && suggest > steps;
    box.innerHTML = `<div class="alert ${low ? 'warn' : 'info'}">${esc(t('civitai.views', { steps, batch, n, views: views.toFixed(1) }))}
      ${estimate ? `<div class="muted" style="margin-top:4px">${esc(t('civitai.views_untagged', { n }))}</div>` : ''}
      ${low ? `<div style="margin-top:4px">${esc(t('civitai.views_low', { suggest, target: VIEWS_TARGET }))}
        <button class="btn sm" id="cvApplySuggest" style="margin-left:6px">${esc(t('civitai.apply_suggest', { steps: suggest }))}</button></div>` : ''}</div>`;
    if (low) $('#cvApplySuggest', box).onclick = () => { $('#cvSteps', body).value = suggest; updatePrice(); };
  };
  const updatePrice = () => {
    updateViews();
    const tp = currentType();
    const est = civitaiEstimate(tp, parseInt($('#cvSteps', body).value, 10), parseInt($('#cvEpochs', body).value, 10));
    $('#cvPrice', body).textContent = est == null ? t('civitai.price_unknown')
      : t('civitai.price_est', { total: est, per_step: tp.per_step, per_epoch: tp.per_epoch });
  };
  const FIELD_NAMES = { base_model: t('civitai.f_base_model'), trigger_word: t('civitai.f_trigger_word'),
    min_snr_gamma: t('civitai.f_min_snr_gamma'), train_text_encoder: t('civitai.f_train_text_encoder') };
  const setv = (id, v) => { $(id, body).value = v ?? ''; };
  const syncDisabled = () => {
    $('#cvTeLr', body).disabled = !$('#cvTe', body).checked;
    $('#cvKeep', body).disabled = !$('#cvShuffle', body).checked;
  };
  // 選了訓練類型就把該類型的數值填進欄位，並只顯示該類型有的參數（送出的就是畫面上的數字）
  const applyType = (id) => {
    const tp = civitaiTypeOf(id);
    const d = tp.defaults;
    $$('[data-f]', body).forEach((el) => { el.hidden = !tp.fields.includes(el.dataset.f); });
    setv('#cvSteps', d.steps);
    setv('#cvEpochs', d.epochs);
    setv('#cvBatch', d.batch_size);
    $('#cvBatch', body).max = tp.max_batch;
    $('#cvBatch', body).disabled = tp.max_batch === 1;
    $('#cvBatchLbl', body).textContent = tp.max_batch === 1 ? t('civitai.batch_fixed') : t('civitai.batch_size', { max: tp.max_batch });
    setv('#cvLr', d.lr);
    setv('#cvSched', d.lr_scheduler);
    setv('#cvOpt', d.optimizer);
    setv('#cvDim', d.network_dim);
    setv('#cvAlpha', d.network_alpha);
    setv('#cvNoise', d.noise_offset);
    $('#cvFlip', body).checked = d.flip_augmentation;
    if (tp.fields.includes('min_snr_gamma')) setv('#cvSnr', d.min_snr_gamma);
    if (tp.fields.includes('train_text_encoder')) { $('#cvTe', body).checked = d.train_text_encoder; setv('#cvTeLr', d.text_encoder_lr); }
    setv('#cvCfg', d.sample_cfg);
    $('#cvCfgNote', body).textContent = d.sample_cfg == null ? t('civitai.sample_cfg_unknown') : '';
    setv('#cvStrength', d.sample_strength);
    setv('#cvModel', (id === profDefault.type ? profDefault.model : tp.model) || '');
    $('#cvModel', body).placeholder = t('civitai.builtin_model', { label: tp.label });
    const notes = [];
    if (!tp.fields.includes('base_model')) notes.push(['info', t('civitai.fixed_model', { label: tp.label })]);
    if (!tp.documented) notes.push(['warn', t('civitai.undocumented')]);
    if (tp.preview) notes.push(['warn', t('civitai.preview_note')]);
    if (tp.group === 'video') notes.push(['info', t('civitai.video_note')]);
    if (tp.ecosystem === 'anima') notes.push(['info', t('civitai.anima_lr_hint')]);
    if (s.trigger && !tp.trigger_word) notes.push(['info', t('civitai.trigger_in_caption', { trigger: s.trigger })]);
    const missing = Object.keys(FIELD_NAMES).filter((f) => !tp.fields.includes(f)).map((f) => FIELD_NAMES[f]);
    $('#cvTypeNotes', body).innerHTML = notes.map(([k, m]) => `<div class="alert ${k}" style="margin-bottom:8px">${esc(m)}</div>`).join('')
      + (missing.length ? `<p class="muted" style="font-size:12px;margin:0 0 6px">${esc(t('civitai.unsupported_fields', { fields: missing.join('、') }))}</p>` : '');
    syncDisabled();
    updatePrice();
  };
  // 跟訓練類型無關、跟專案有關的欄位只在開啟時填一次（切換類型不會蓋掉使用者改過的內容）
  $('#cvShuffle', body).checked = hints.shuffle_caption;
  setv('#cvKeep', hints.keep_tokens);
  setv('#cvTrigger', s.trigger || '');
  setv('#cvNeg', [profDefault.negative, s.block_tag_auto ? s.block_tag : '', s.frame_tag_auto || s.frame_crop ? s.frame_tag : ''].filter(Boolean).join(', '));
  $('#cvTe', body).onchange = syncDisabled;
  $('#cvShuffle', body).onchange = syncDisabled;
  $('#cvType', body).value = profDefault.type;
  $('#cvType', body).onchange = (e) => applyType(e.target.value);
  $('#cvSteps', body).oninput = updatePrice;
  $('#cvEpochs', body).oninput = updatePrice;
  $('#cvBatch', body).oninput = updateViews;
  $('#cvDone', body).onchange = updateViews;
  if (cv.types.length) applyType(profDefault.type);
  // 「用相同參數重新訓練」：把那次訓練的設定填回表單。標籤用目前的；優先度不算訓練參數，維持表單的選擇。
  // 一樣要按「上傳並試算費用」、確認後才會送出
  const fillFrom = (r, when) => {
    const tp = civitaiTypeOf(r.training_type);
    if (!tp) { toast(t('civitai.retrain_unknown_type', { type: r.training_type }), 'err'); return; }
    $('#cvType', body).value = tp.id;
    applyType(tp.id);
    const put = (id, v) => { if (v != null) setv(id, v); };
    const tick = (id, v) => { if (v != null) $(id, body).checked = !!v; };
    put('#cvModel', r.base_model); put('#cvSteps', r.steps); put('#cvEpochs', r.epochs); put('#cvBatch', r.batch_size);
    put('#cvLr', r.lr); put('#cvSched', r.lr_scheduler); put('#cvOpt', r.optimizer);
    put('#cvDim', r.network_dim); put('#cvAlpha', r.network_alpha); put('#cvNoise', r.noise_offset);
    put('#cvSnr', r.min_snr_gamma); put('#cvTeLr', r.text_encoder_lr); put('#cvTrigger', r.trigger_word);
    put('#cvKeep', r.keep_tokens); put('#cvContinue', r.continue_from); put('#cvNeg', r.sample_negative);
    put('#cvCfg', r.sample_cfg); put('#cvStrength', r.sample_strength); put('#cvMax', r.max_side);
    if (r.sample_prompts) setv('#cvSamples', r.sample_prompts.join('\n'));
    tick('#cvFlip', r.flip_augmentation); tick('#cvShuffle', r.shuffle_tokens); tick('#cvTe', r.train_text_encoder);
    tick('#cvMature', r.allow_mature); tick('#cvDone', r.only_done);
    syncDisabled();
    updatePrice();
    $('#cvType', body).scrollIntoView({ block: 'center' });
    toast(t('civitai.retrain_filled', { when, button: t('civitai.prepare') }), 'ok', 8000);
  };
  const val = (id) => $(id, body).value.trim();
  const intOf = (id) => (val(id) === '' ? null : parseInt(val(id), 10));
  const floatOf = (id) => (val(id) === '' ? null : parseFloat(val(id)));
  const checked = (id) => $(id, body).checked;
  const FIELD_VALUES = {
    base_model: () => val('#cvModel'), steps: () => intOf('#cvSteps'), epochs: () => intOf('#cvEpochs'),
    batch_size: () => intOf('#cvBatch'), lr: () => floatOf('#cvLr'), lr_scheduler: () => val('#cvSched'),
    optimizer: () => val('#cvOpt'), network_dim: () => intOf('#cvDim'), network_alpha: () => intOf('#cvAlpha'),
    noise_offset: () => floatOf('#cvNoise'), flip_augmentation: () => checked('#cvFlip'),
    shuffle_tokens: () => checked('#cvShuffle'), keep_tokens: () => intOf('#cvKeep'), trigger_word: () => val('#cvTrigger'),
    min_snr_gamma: () => intOf('#cvSnr'), train_text_encoder: () => checked('#cvTe'), text_encoder_lr: () => floatOf('#cvTeLr'),
    continue_from: () => val('#cvContinue'), sample_negative: () => val('#cvNeg'), sample_cfg: () => floatOf('#cvCfg'),
    sample_strength: () => floatOf('#cvStrength'),
  };
  modal({
    title: t('civitai.title'), body, size: 'mid', onClose: () => { stop(); updateCivitaiButton(); },
    actions: [{ label: t('common.close'), onClick: (c) => c() }, {
      label: t('civitai.prepare'), primary: true, onClick: async () => {
        if (!cv.configured) { toast(t('civitai.not_configured'), 'err', 8000); return; }
        stop();
        const tp = currentType();
        const req = {
          training_type: tp.id, max_side: intOf('#cvMax') || 2048, only_done: checked('#cvDone'), allow_mature: checked('#cvMature'),
          priority: val('#cvPriority') || undefined, force_upload: checked('#cvForceUpload'),
          sample_prompts: val('#cvSamples') ? val('#cvSamples').split('\n').map((x) => x.trim()).filter(Boolean).slice(0, 5) : null,
        };
        // 只送這個類型有的參數
        for (const [f, get] of Object.entries(FIELD_VALUES)) if (tp.fields.includes(f)) req[f] = get();
        const p = await api(`/projects/${state.project.id}/civitai/prepare`, { method: 'POST', body: req });
        prepId = p.id;
        renderPrep(p);
        timer = setTimeout(pollPrep, 800);
      },
    }],
  });
  pollRuns();
}

/* ================================================================ 本機訓練（AI Toolkit） */
// 訓練專案 = 資料來源（標註專案或伺服器資料夾）+ 上次的設定 + 訓練紀錄。AI Toolkit 只在背景跑訓練，畫面都在這裡；
// 表單比照 Civitai（共用 civitai.* 的文字），標註專案的「本機訓練」也用同一個表單
const TRAIN_ACTIVE = ['preparing', 'queued', 'running', 'stopping'];
const trainModelOf = (info, id) => info.models.find((m) => m.id === id);
const trainDot = (st) => (st === 'succeeded' ? 'ok' : ['failed', 'canceled'].includes(st) ? 'err' : 'warn');
const trainStatusBadge = (st) => `<span class="badge"><span class="dot ${trainDot(st)}"></span>${esc(t(`train.st_${st}`))}</span>`;
// AI Toolkit 回報的階段（英文）→ 畫面文字；不認得的照原文顯示
const TRAIN_PHASES = [[/^Loading (model|components)/, 'ph_loading'], [/^Loading dataset/, 'ph_dataset'], [/^Training/, 'ph_training'],
  [/^Saving/, 'ph_saving'], [/^Generating images/, 'ph_sampling'], [/^Caching/, 'ph_caching'], [/^Starting/, 'ph_loading'],
  [/^Job queued/, 'st_queued'], [/^Stopping/, 'st_stopping']];
const trainPhase = (info) => { const hit = TRAIN_PHASES.find(([re]) => re.test(info || '')); return hit ? t(`train.${hit[1]}`) : info || ''; };

/** AI Toolkit 沒啟動時的說明。 */
function trainSetupHTML(info) {
  if (info.online) return '';
  return `<div class="alert err" style="margin-bottom:12px"><b>${esc(t(info.configured ? 'train.offline' : 'train.not_configured'))}</b>
    ${info.error ? `<div class="muted" style="margin-top:4px">${esc(info.error)}</div>` : ''}
    <div style="margin-top:6px">${th('train.setup_html')}</div></div>`;
}

/** GPU 用量與手動卸載 Forge（Forge 是別的服務，不會自動卸載）。 */
async function trainGpuBar(box) {
  let g;
  try { g = await api('/gpu'); } catch { box.innerHTML = ''; return; }
  const f = g.forge || {};
  const high = g.memory && g.memory.used_mb > 6144;
  box.innerHTML = `<div class="alert ${high ? 'warn' : 'info'} tr-gpu">
    <span class="grow">${g.memory ? `${esc(t('vram.memory', { used: gb(g.memory.used_mb), total: gb(g.memory.total_mb) }))} ` : ''}${esc(t(high ? 'train.gpu_high' : 'train.gpu_note'))}</span>
    ${f.configured ? `<button class="btn sm" id="trForge" ${f.available ? '' : 'disabled'} title="${esc(f.available ? t('vram.forge_unload_help') : t('vram.forge_offline'))}">${esc(t('vram.forge_unload'))}</button>` : ''}
  </div>`;
  const b = $('#trForge', box);
  if (b) b.onclick = async () => { b.disabled = true; await vramAction('unload_forge'); trainGpuBar(box); };
}

/** 訓練設定表單。回傳 { el, read, fill, setRuns }。 */
function trainForm(info, proj) {
  const ds = proj.dataset;
  const saved = proj.settings || {};
  const num = (id, label, attrs = '', f = '') => `<div class="field"${f ? ` data-f="${f}"` : ''}><div class="lbl" id="${id}Lbl">${esc(label)}</div>
    <input type="number" id="${id}" ${attrs}></div>`;
  const sel = (id, label, opts, f = '') => `<div class="field"${f ? ` data-f="${f}"` : ''}><div class="lbl">${esc(label)}</div><select id="${id}">${
    opts.map((o) => `<option value="${esc(o)}">${esc(o)}</option>`).join('')}</select></div>`;
  const chk = (id, label, f = '') => `<label class="check"${f ? ` data-f="${f}"` : ''}><input type="checkbox" id="${id}"> ${esc(label)}</label>`;
  const sec = (label) => `<div class="cv-sec">${esc(label)}</div>`;
  const el = h(`<div>
    <div class="row" style="align-items:flex-start">
      <div class="field grow"><div class="lbl">${esc(t('train.model'))}</div><select id="trModel">${info.models.map((m) =>
    `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join('')}</select></div>
      <div class="field" style="flex:2" data-f="base_model"><div class="lbl">${esc(t('train.base_file'))}</div><select id="trBase"></select>
        <div class="help">${esc(t('train.base_file_help'))}</div></div>
    </div>
    <div id="trNotes"></div>
    ${sec(t('civitai.sec_length'))}
    <div class="cv-grid">
      ${num('trSteps', t('civitai.steps'), 'min="1" max="100000" step="100"')}
      ${num('trEpochs', t('civitai.epochs'), 'min="1" max="100"')}
      ${num('trBatch', '', 'min="1" max="4"')}
    </div>
    <div id="trViews" style="margin:6px 0 4px"></div>
    ${sec(t('civitai.sec_lr'))}
    <div class="cv-grid">
      ${num('trLr', t('civitai.lr'), 'min="0" max="1" step="any"')}
      ${sel('trSched', t('civitai.lr_scheduler'), info.lr_schedulers)}
      ${sel('trOpt', t('civitai.optimizer'), info.optimizers)}
      ${num('trSnr', t('civitai.min_snr'), 'min="0" max="20"', 'min_snr_gamma')}
      ${num('trTeLr', t('civitai.te_lr'), 'min="0" max="1" step="any"', 'text_encoder_lr')}
    </div>
    ${chk('trTe', t('civitai.train_te'), 'train_text_encoder')}
    ${sec(t('civitai.sec_network'))}
    <div class="cv-grid">
      ${num('trDim', t('civitai.dim'), 'min="1" max="256"')}
      ${num('trAlpha', t('civitai.alpha'), 'min="1" max="256"')}
    </div>
    ${sec(t('civitai.sec_data'))}
    <div class="cv-grid">
      ${num('trNoise', t('civitai.noise_offset'), 'min="0" max="1" step="any"')}
      ${num('trKeep', t('civitai.keep_tokens'), 'min="0" max="10"')}
    </div>
    <div class="field"><div class="lbl">${esc(t('civitai.trigger_word'))}</div><input type="text" id="trTrigger">
      <div class="help">${esc(t('train.trigger_help'))}</div></div>
    ${chk('trShuffle', t('civitai.shuffle'))}
    ${chk('trFlip', t('civitai.flip'))}
    ${sec(t('civitai.sec_continue'))}
    <div class="field"><div class="lbl">${esc(t('civitai.continue_from'))}</div><select id="trContinue"></select></div>
    ${sec(t('civitai.sec_samples'))}
    <div class="field"><div class="lbl">${esc(t('civitai.samples'))}</div><textarea id="trSamples" rows="3"></textarea></div>
    <div class="field"><div class="lbl">${esc(t('civitai.sample_negative'))}</div><textarea id="trNeg" rows="2"></textarea></div>
    <div class="cv-grid">
      ${num('trCfg', t('civitai.sample_cfg'), 'min="0" max="30" step="any"')}
      ${num('trStrength', t('civitai.sample_strength'), 'min="0" max="2" step="0.05"')}
    </div>
    ${sec(t('train.sec_local'))}
    <div class="field"><div class="lbl">${esc(t('train.resolutions'))}</div><div class="tr-res">${info.resolutions.map((r) =>
    `<label class="check"><input type="checkbox" data-res="${r}"> ${r}</label>`).join('')}</div><div class="help">${esc(t('train.resolutions_help'))}</div></div>
    <div class="cv-grid">${num('trMax', t('train.max_side'), 'min="512" max="4096" step="64" value="2048"')}</div>
    ${chk('trCacheLat', t('train.cache_latents'))}
    ${chk('trCacheText', t('train.cache_text'))}
    ${proj.source === 'project' ? `<label class="check"><input type="checkbox" id="trDone" checked> ${esc(t('train.only_done'))}</label>` : ''}
    ${ds.pending ? `<div class="alert warn" style="margin-top:8px">${esc(t('export.pending_warn', { n: ds.pending }))}</div>` : ''}
    ${proj.source === 'project' && ds.available && !ds.trigger ? `<div class="alert warn" style="margin-top:8px">${esc(t('export.no_trigger'))}</div>` : ''}
    ${proj.source === 'folder' && ds.available && ds.captions < ds.images ? `<div class="alert warn" style="margin-top:8px">${esc(t('train.no_captions', { n: ds.images - ds.captions }))}</div>` : ''}
    <div id="trGpu" style="margin-top:12px"></div>
  </div>`);
  const setv = (id, v) => { $(id, el).value = v ?? ''; };
  const val = (id) => $(id, el).value.trim();
  const intOf = (id) => (val(id) === '' ? null : parseInt(val(id), 10));
  const floatOf = (id) => (val(id) === '' ? null : parseFloat(val(id)));
  const checked = (id) => !!$(id, el)?.checked;
  const current = () => trainModelOf(info, $('#trModel', el).value);
  const syncDisabled = () => {
    $('#trTeLr', el).disabled = !checked('#trTe');
    $('#trKeep', el).disabled = !checked('#trShuffle');
    // 文字編碼每次都會變時不能快取
    const te = current().fields.includes('train_text_encoder') && checked('#trTe');
    $('#trCacheText', el).disabled = te || checked('#trShuffle');
    if ($('#trCacheText', el).disabled) $('#trCacheText', el).checked = false;
  };
  // 每張圖大約被看到幾次（和 Civitai 表單相同的算法）
  const updateViews = () => {
    const n = $('#trDone', el) && checked('#trDone') && ds.done ? ds.done : ds.images;
    const steps = intOf('#trSteps');
    const batch = intOf('#trBatch') || 1;
    const box = $('#trViews', el);
    if (!n || !steps) { box.innerHTML = ''; return; }
    const views = (steps * batch) / n;
    const suggest = Math.ceil((n * 10) / batch / 100) * 100;
    const low = views < 8 && suggest > steps;
    box.innerHTML = `<div class="alert ${low ? 'warn' : 'info'}">${esc(t('civitai.views', { steps, batch, n, views: views.toFixed(1) }))}
      ${low ? `<div style="margin-top:4px">${esc(t('civitai.views_low', { suggest, target: 10 }))}
        <button class="btn sm" id="trApplySuggest" style="margin-left:6px">${esc(t('civitai.apply_suggest', { steps: suggest }))}</button></div>` : ''}</div>`;
    if (low) $('#trApplySuggest', box).onclick = () => { $('#trSteps', el).value = suggest; updateViews(); };
  };
  // 選了底模就填入它的預設值，並只顯示它有的參數
  const applyModel = (id) => {
    const tp = trainModelOf(info, id);
    const d = tp.defaults;
    $$('[data-f]', el).forEach((x) => { x.hidden = !tp.fields.includes(x.dataset.f); });
    setv('#trSteps', d.steps); setv('#trEpochs', d.epochs); setv('#trBatch', d.batch_size);
    $('#trBatch', el).max = tp.max_batch;
    $('#trBatchLbl', el).textContent = t('civitai.batch_size', { max: tp.max_batch });
    setv('#trLr', d.lr); setv('#trSched', d.lr_scheduler); setv('#trOpt', d.optimizer);
    setv('#trDim', d.network_dim); setv('#trAlpha', d.network_alpha); setv('#trNoise', d.noise_offset);
    $('#trFlip', el).checked = d.flip_augmentation;
    if (tp.fields.includes('min_snr_gamma')) setv('#trSnr', d.min_snr_gamma);
    if (tp.fields.includes('train_text_encoder')) { $('#trTe', el).checked = d.train_text_encoder; setv('#trTeLr', d.text_encoder_lr); }
    setv('#trCfg', d.sample_cfg); setv('#trStrength', d.sample_strength);
    $$('[data-res]', el).forEach((x) => { x.checked = d.resolutions.includes(+x.dataset.res); });
    const files = (info.base_models[tp.family] || []);
    $('#trBase', el).innerHTML = `<option value="">${esc(tp.default_file ? t('train.base_default', { name: tp.default_file }) : t('train.base_repo', { name: tp.repo || '' }))}</option>${
      files.filter((f) => f.name !== tp.default_file).map((f) => `<option value="${esc(f.name)}">${esc(f.name)}</option>`).join('')}`;
    const notes = [];
    if (!tp.available) notes.push(['err', t('train.base_needed', { name: tp.default_file })]);
    else if (tp.repo && !(tp.default_file && files.some((f) => f.name === tp.default_file))) notes.push(['info', t('train.download_note', { name: tp.repo })]);
    if (tp.family === 'anima') notes.push(['info', t('civitai.anima_lr_hint')]);
    $('#trNotes', el).innerHTML = notes.map(([k, m]) => `<div class="alert ${k}" style="margin-bottom:8px">${esc(m)}</div>`).join('');
    syncDisabled();
    updateViews();
  };
  // 跟底模無關的欄位只填一次（切換底模不會蓋掉使用者改過的內容）
  $('#trShuffle', el).checked = !!ds.hints?.shuffle_caption;
  setv('#trKeep', ds.hints?.keep_tokens ?? 0);
  setv('#trTrigger', ds.trigger || '');
  setv('#trNeg', ds.negative || '');
  $('#trCacheLat', el).checked = true;
  $('#trTe', el).onchange = syncDisabled;
  $('#trShuffle', el).onchange = syncDisabled;
  $('#trModel', el).onchange = (e) => applyModel(e.target.value);
  $('#trSteps', el).oninput = updateViews;
  $('#trBatch', el).oninput = updateViews;
  if ($('#trDone', el)) $('#trDone', el).onchange = updateViews;
  $('#trModel', el).value = saved.model && trainModelOf(info, saved.model) ? saved.model : info.models[0].id;
  applyModel($('#trModel', el).value);
  trainGpuBar($('#trGpu', el));

  const fill = (r) => {
    if (r.model && trainModelOf(info, r.model)) { $('#trModel', el).value = r.model; applyModel(r.model); }
    const put = (id, v) => { if (v != null) setv(id, v); };
    const tick = (id, v) => { if (v != null && $(id, el)) $(id, el).checked = !!v; };
    put('#trBase', r.base_model); put('#trSteps', r.steps); put('#trEpochs', r.epochs); put('#trBatch', r.batch_size);
    put('#trLr', r.lr); put('#trSched', r.lr_scheduler); put('#trOpt', r.optimizer);
    put('#trDim', r.network_dim); put('#trAlpha', r.network_alpha); put('#trNoise', r.noise_offset);
    put('#trSnr', r.min_snr_gamma); put('#trTeLr', r.text_encoder_lr); put('#trTrigger', r.trigger_word);
    put('#trKeep', r.keep_tokens); put('#trNeg', r.sample_negative); put('#trCfg', r.sample_cfg);
    put('#trStrength', r.sample_strength); put('#trMax', r.max_side);
    if (r.sample_prompts) setv('#trSamples', r.sample_prompts.join('\n'));
    if (r.resolutions) $$('[data-res]', el).forEach((x) => { x.checked = r.resolutions.includes(+x.dataset.res); });
    tick('#trFlip', r.flip_augmentation); tick('#trShuffle', r.shuffle_tokens); tick('#trTe', r.train_text_encoder);
    tick('#trCacheLat', r.cache_latents); tick('#trCacheText', r.cache_text); tick('#trDone', r.only_done);
    syncDisabled();
    updateViews();
  };
  const read = () => {
    const tp = current();
    const req = {
      model: tp.id, steps: intOf('#trSteps'), epochs: intOf('#trEpochs'), batch_size: intOf('#trBatch'), lr: floatOf('#trLr'),
      lr_scheduler: val('#trSched'), optimizer: val('#trOpt'), network_dim: intOf('#trDim'), network_alpha: intOf('#trAlpha'),
      noise_offset: floatOf('#trNoise'), flip_augmentation: checked('#trFlip'), shuffle_tokens: checked('#trShuffle'),
      keep_tokens: intOf('#trKeep'), trigger_word: val('#trTrigger'), continue_from: val('#trContinue'),
      sample_prompts: val('#trSamples') ? val('#trSamples').split('\n').map((x) => x.trim()).filter(Boolean).slice(0, 5) : null,
      sample_negative: val('#trNeg'), sample_cfg: floatOf('#trCfg'), sample_strength: floatOf('#trStrength'),
      resolutions: $$('[data-res]', el).filter((x) => x.checked).map((x) => +x.dataset.res), max_side: intOf('#trMax') || 2048,
      cache_latents: checked('#trCacheLat'), cache_text: checked('#trCacheText'), only_done: $('#trDone', el) ? checked('#trDone') : true,
    };
    if (tp.fields.includes('base_model')) req.base_model = val('#trBase');
    if (tp.fields.includes('min_snr_gamma')) req.min_snr_gamma = intOf('#trSnr');
    if (tp.fields.includes('train_text_encoder')) { req.train_text_encoder = checked('#trTe'); req.text_encoder_lr = floatOf('#trTeLr'); }
    return req;
  };
  // 接續訓練：這個訓練專案裡已經存好的 epoch
  const setRuns = (runs) => {
    const box = $('#trContinue', el);
    const keep = box.value;
    box.innerHTML = `<option value="">${esc(t('train.continue_none'))}</option>${runs.flatMap((r) => r.epochs.filter((e) => e.available).map((e) =>
      `<option value="${esc(r.id)}:${e.epoch}">${esc(new Date(r.created_at * 1000).toLocaleString(i18n.lang))} · ${esc(r.model_label)} · ${esc(t('civitai.epoch', { n: e.epoch }))}</option>`)).join('')}`;
    box.value = keep;
  };
  setRuns(proj.runs || []);
  if (saved.steps) fill(saved);
  return { el, read, fill, setRuns };
}

function trainProgressHTML(run) {
  const pr = run.progress;
  if (!pr) return '';
  const parts = [];
  if (pr.info) parts.push(trainPhase(pr.info));
  if (pr.epochs_total) parts.push(t('civitai.prog_epochs', { done: pr.epochs_done, total: pr.epochs_total, left: pr.epochs_total - pr.epochs_done }));
  if (pr.step != null && pr.total_steps) parts.push(t('civitai.prog_steps', { step: pr.step, total: pr.total_steps, left: pr.total_steps - pr.step }));
  if (pr.seconds_per_step) parts.push(t('civitai.prog_speed', { sps: pr.seconds_per_step.toFixed(2) }));
  const remain = pr.remaining_seconds != null
    ? t('civitai.prog_remaining', { time: fmtDuration(pr.remaining_seconds), at: fmtClock(Date.now() + pr.remaining_seconds * 1000) }) : '';
  return `<div class="cv-prog">
    <div class="cv-prog-top"><b>${pr.percent != null ? `${Math.floor(pr.percent)}%` : ''}</b><span class="muted">${esc(remain)}</span></div>
    <div class="progress"><i style="width:${pr.percent ?? 0}%"></i></div>
    ${parts.length ? `<div class="muted cv-prog-detail">${parts.map(esc).join(' · ')}</div>` : ''}
  </div>`;
}

function trainRunHTML(run) {
  // 已經按了停止、AI Toolkit 還沒停下來：再按一次會直接標記為停止
  const st = TRAIN_ACTIVE.includes(run.status) && run.summary?.stop_requested_at ? 'stopping' : run.status;
  const pm = run.params || {};
  const imported = new Map((run.a1111 || []).map((x) => [x.epoch, x]));
  const a1111On = state.system.a1111?.configured;
  const epochs = (run.epochs || []).map((e) => `<div class="cv-epoch">
      ${e.available ? `<a class="btn sm" href="${esc(e.url)}" download>⬇ ${esc(t('civitai.epoch', { n: e.epoch }))}</a>` : `<span class="muted">${esc(t('civitai.epoch', { n: e.epoch }))}</span>`}
      ${e.available && a1111On ? `<button class="btn sm" data-a1111="${e.epoch}" title="${esc(t('train.a1111_help', { folder: state.system.a1111.subfolder }))}">${imported.has(e.epoch) ? '✓' : '→'} A1111</button>` : ''}
      ${imported.has(e.epoch) ? `<span class="badge ok" title="${esc(imported.get(e.epoch).relative_path)}">${esc(t('civitai.a1111_in', { name: imported.get(e.epoch).name }))}</span>` : ''}
      ${e.samples.map((u) => `<a href="${esc(u)}" target="_blank" rel="noopener"><img src="${esc(u)}" alt="" loading="lazy"></a>`).join('')}
    </div>`).join('');
  return `<div class="cv-run" data-rid="${esc(run.id)}">
    <div class="cv-run-head">${trainStatusBadge(st)}
      <span class="muted">${esc(new Date(run.created_at * 1000).toLocaleString(i18n.lang))} · ${esc(run.model_label)}${run.image_count ? ` · ${esc(t('civitai.images', { n: run.image_count }))}` : ''}</span>
      <span class="spacer"></span>
      <button class="btn sm" data-retrain>${esc(t('civitai.retrain'))}</button>
      ${TRAIN_ACTIVE.includes(st) ? `<button class="btn sm danger" data-stop>${esc(t('train.stop'))}</button>` : `<button class="btn sm" data-del>${esc(t('common.delete'))}</button>`}</div>
    <div class="muted cv-params">${esc(t('civitai.run_params', { steps: pm.steps ?? '–', epochs: pm.epochs ?? '–', lr: pm.lr ?? '–', dim: pm.network_dim ?? '–', alpha: pm.network_alpha ?? '–', optimizer: pm.optimizer ?? '–' }))}</div>
    ${run.offline ? `<div class="alert warn">${esc(run.offline)}</div>` : ''}
    ${trainProgressHTML(run)}
    ${run.error ? `<div class="alert err">${esc(run.error)}</div>` : ''}
    ${run.summary?.excluded?.length ? `<div class="alert warn">${esc(t('civitai.excluded', { n: run.summary.excluded.length }))}</div>` : ''}
    ${epochs ? `<div class="cv-epochs">${epochs}</div>` : ''}
    ${run.job_id ? `<details class="tr-more" data-loss><summary>${esc(t('train.loss'))}</summary><div class="tr-chart"></div></details>
    <details class="tr-more" data-log><summary>${esc(t('train.log'))}</summary><pre class="tr-log"></pre></details>` : ''}
  </div>`;
}

/** loss 曲線：單一序列，滑鼠 / 手指移到圖上顯示該步的數值。 */
function trainLossChart(box, { steps, values }) {
  if (values.length < 2) { box.innerHTML = `<div class="muted">${esc(t('train.loss_empty'))}</div>`; return; }
  const W = Math.max(260, box.clientWidth), H = 150, L = 46, R = 12, T = 8, B = 22;
  const lo = Math.min(...values), hi = Math.max(...values);
  const pad = (hi - lo) * 0.08 || hi * 0.1 || 1;
  const y0 = Math.max(0, lo - pad), y1 = hi + pad;
  const s0 = steps[0], s1 = steps[steps.length - 1];
  const x = (s) => L + ((s - s0) / (s1 - s0 || 1)) * (W - L - R);
  const y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const line = values.map((v, i) => `${i ? 'L' : 'M'}${x(steps[i]).toFixed(1)} ${y(v).toFixed(1)}`).join('');
  const ticks = [y0, (y0 + y1) / 2, y1];
  box.innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="${esc(t('train.loss'))}">
    ${ticks.map((v) => `<line class="tr-grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="tr-tick" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(3)}</text>`).join('')}
    <text class="tr-tick" x="${L}" y="${H - 6}">${s0}</text><text class="tr-tick" x="${W - R}" y="${H - 6}" text-anchor="end">${s1}</text>
    <path class="tr-line" d="${line}"/><line class="tr-cross" y1="${T}" y2="${H - B}" style="display:none"/><circle class="tr-dot" r="4" style="display:none"/>
  </svg><div class="tr-tip" hidden></div>
  <div class="muted tr-sum">${esc(t('train.loss_summary', { first: values[0].toFixed(3), last: values[values.length - 1].toFixed(3), min: lo.toFixed(3) }))}</div>`;
  const svg = $('svg', box), cross = $('.tr-cross', box), dot = $('.tr-dot', box), tip = $('.tr-tip', box);
  const show = (on) => { cross.style.display = dot.style.display = on ? '' : 'none'; tip.hidden = !on; }; // SVG 元素沒有 hidden 屬性
  svg.onpointermove = (e) => {
    const px = e.clientX - svg.getBoundingClientRect().left;
    let i = 0;
    steps.forEach((s, k) => { if (Math.abs(x(s) - px) < Math.abs(x(steps[i]) - px)) i = k; });
    const cx = x(steps[i]), cy = y(values[i]);
    show(true);
    cross.setAttribute('x1', cx); cross.setAttribute('x2', cx);
    dot.setAttribute('cx', cx); dot.setAttribute('cy', cy);
    tip.textContent = t('train.loss_tip', { step: steps[i], loss: values[i].toFixed(4) });
    tip.style.left = `${Math.min(cx + 10, W - tip.offsetWidth - 2)}px`;
    tip.style.top = `${Math.max(0, cy - 30)}px`;
  };
  svg.onpointerleave = () => show(false);
}

/** 訓練紀錄：有變動的才重畫，展開中的 loss / 紀錄檔不會被收起來。 */
function paintTrainRuns(box, runs, { onChange, onRetrain }) {
  box.classList.toggle('muted', !runs.length);
  if (!runs.length) { box.textContent = t('train.no_runs'); return; }
  if (!$('.cv-run', box)) box.textContent = '';
  const openLoss = new Set($$('[data-loss][open]', box).map((d) => d.closest('.cv-run').dataset.rid));
  const openLog = new Set($$('[data-log][open]', box).map((d) => d.closest('.cv-run').dataset.rid));
  const ids = new Set(runs.map((r) => r.id));
  $$('.cv-run', box).forEach((n) => { if (!ids.has(n.dataset.rid)) n.remove(); });
  runs.forEach((run, i) => {
    const sig = JSON.stringify([run.status, run.progress, run.error, run.offline, run.epochs, run.a1111, run.summary?.stop_requested_at]);
    let node = $(`.cv-run[data-rid="${run.id}"]`, box);
    if (node && node.dataset.sig === sig) return;
    const fresh = h(trainRunHTML(run));
    fresh.dataset.sig = sig;
    if (node) node.replaceWith(fresh); else box.insertBefore(fresh, box.children[i] || null);
    node = fresh;
    const loss = $('[data-loss]', node), logBox = $('[data-log]', node);
    const loadLoss = () => { if (loss.open) api(`/train/runs/${run.id}/loss`).then((d) => trainLossChart($('.tr-chart', loss), d)).catch(() => {}); };
    const loadLog = () => { if (logBox.open) api(`/train/runs/${run.id}/log`).then((d) => { const p = $('.tr-log', logBox); p.textContent = d; p.scrollTop = p.scrollHeight; }).catch(() => {}); };
    if (loss) { loss.ontoggle = loadLoss; loss.open = openLoss.has(run.id); }
    if (logBox) { logBox.ontoggle = loadLog; logBox.open = openLog.has(run.id); }
    const stopBtn = $('[data-stop]', node);
    if (stopBtn) stopBtn.onclick = async () => {
      if (!await confirmBox(t('train.stop_confirm'), { danger: true })) return;
      try { await api(`/train/runs/${run.id}/stop`, { method: 'POST' }); } catch (e) { toast(e.message, 'err'); }
      onChange();
    };
    const delBtn = $('[data-del]', node);
    if (delBtn) delBtn.onclick = async () => {
      if (!await confirmBox(t('train.delete_confirm'), { danger: true })) return;
      try { await api(`/train/runs/${run.id}`, { method: 'DELETE' }); } catch (e) { toast(e.message, 'err'); }
      onChange();
    };
    $('[data-retrain]', node).onclick = () => onRetrain(run);
    $$('[data-a1111]', node).forEach((b) => { b.onclick = async () => { if (await trainToA1111(run.id, +b.dataset.a1111, b)) onChange(); }; });
  });
}

/** 把一個 epoch 傳給 A1111 / Forge。同名但內容不同時問要不要覆蓋。 */
async function trainToA1111(rid, epoch, btn) {
  const label = btn.textContent;
  btn.disabled = true; btn.textContent = t('civitai.a1111_importing');
  const send = (overwrite) => api(`/train/runs/${rid}/a1111`, { method: 'POST', body: { epoch, overwrite } });
  try {
    let r;
    try {
      r = await send(false);
    } catch (e) {
      if (e.status !== 409) throw e;
      if (!await confirmBox(`${e.message} ${t('civitai.a1111_overwrite')}`, { ok: t('civitai.a1111_overwrite_ok'), danger: true })) return false;
      r = await send(true);
    }
    toast(t(r.status === 'exists' ? 'civitai.a1111_exists' : 'civitai.a1111_done', { path: r.relative_path, prompt: r.prompt }), 'ok', 10000);
    return true;
  } catch (e) {
    toast(e.message, 'err', 10000);
    return false;
  } finally {
    btn.disabled = false; btn.textContent = label;
  }
}

async function renderTrainList() {
  const view = $('#view');
  view.innerHTML = `<section class="page">
    <div class="page-head"><h1>${esc(t('train.title'))}</h1><span class="spacer"></span><button class="btn primary" id="newTrain">＋ ${esc(t('train.new'))}</button></div>
    <p class="muted" style="margin-top:0">${esc(t('train.intro'))}</p>
    <div id="trSetup"></div><div id="trActive"></div>
    <div id="trWrap"><div class="empty">${esc(t('common.loading'))}</div></div></section>`;
  $('#newTrain').onclick = newTrainDialog;
  const [info, list] = await Promise.all([api('/aitoolkit'), api('/train/projects')]);
  $('#trSetup').innerHTML = trainSetupHTML(info);
  const wrap = $('#trWrap');
  if (!list.length) { wrap.innerHTML = `<div class="empty">${esc(t('train.empty'))}</div>`; } else {
    wrap.innerHTML = '<div class="proj-grid"></div>';
    for (const p of list) {
      const d = p.dataset, last = p.last_run;
      const src = p.source === 'folder' ? t('train.src_folder', { path: p.folder || '/' }) : d.project_name ? t('train.src_project', { name: d.project_name }) : d.error || '';
      $('.proj-grid', wrap).append(h(`<a class="proj-card" href="#/train/${p.id}">
        <div class="cover" ${d.cover_id ? `style="background-image:url('/api/images/${d.cover_id}/thumb')"` : ''}>${d.cover_id ? '' : '🧪'}</div>
        <div class="meta"><h3>${esc(p.name)}</h3><div class="sub">${esc(src)}</div>
          <div class="row" style="font-size:12.5px">${last ? trainStatusBadge(last.status) : ''}
            <span class="muted grow" style="text-align:right">${esc(t('train.card_runs', { n: p.run_count, images: d.images }))}</span></div>
          ${last?.progress?.percent != null ? `<div class="progress"><i style="width:${last.progress.percent}%"></i></div>` : ''}
        </div></a>`));
    }
  }
  const active = await api('/train/active').catch(() => []);
  if ($('#trActive')) {
    $('#trActive').innerHTML = active.length ? `<div class="cv-active"><h2>${esc(t('train.active_title'))}</h2>${active.map((r) => `<a class="cv-run cv-active-item" href="#/train/${esc(r.train_project_id)}">
      <div class="cv-run-head">${trainStatusBadge(r.status)}<b>${esc(r.project_name)}</b><span class="muted">${esc(r.model_label)}</span></div>${trainProgressHTML(r)}</a>`).join('')}</div>` : '';
    if (active.length) state.civitaiTimer = setTimeout(() => { if ($('#trWrap')) renderTrainList(); }, 8000);
  }
}

async function newTrainDialog() {
  const [info, projects, dirs] = await Promise.all([api('/aitoolkit'), api('/projects'), api('/import-dirs').catch(() => [])]);
  const folders = dirs.filter((d) => d.images > 0);
  const body = h(`<div>
    <div class="field"><div class="lbl">${esc(t('train.source'))}</div><div class="choice-grid">
      <label class="choice"><input type="radio" name="trSrc" value="project" checked> <b>${esc(t('train.source_project'))}</b><small class="muted">${esc(t('train.source_project_help'))}</small></label>
      <label class="choice"><input type="radio" name="trSrc" value="folder"> <b>${esc(t('train.source_folder'))}</b><small class="muted">${esc(t('train.source_folder_help'))}</small></label>
    </div></div>
    <div class="field" id="trSrcProject"><div class="lbl">${esc(t('train.source_project'))}</div><select id="trPid">${projects.map((p) =>
    `<option value="${esc(p.id)}">${esc(p.name)}（${esc(t('civitai.images', { n: p.image_count }))}）</option>`).join('')}</select></div>
    <div class="field" id="trSrcFolder" hidden><div class="lbl">${esc(t('train.source_folder'))}</div>${folders.length ? `<select id="trFolder">${folders.map((d) =>
    `<option value="${esc(d.path)}">${esc(d.path || '/')}（${esc(t('civitai.images', { n: d.images }))}）</option>`).join('')}</select>` : `<div class="alert warn">${esc(t('train.no_folders'))}</div>`}</div>
    <div class="field"><div class="lbl">${esc(t('train.name'))}</div><input type="text" id="trName" placeholder="${esc(t('train.name_ph'))}"></div>
    <div class="field"><div class="lbl">${esc(t('train.model'))}</div><select id="trNewModel"><option value="">${esc(t('train.model_auto'))}</option>${info.models.map((m) =>
    `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join('')}</select></div>
  </div>`);
  $$('[name=trSrc]', body).forEach((r) => {
    r.onchange = () => { $('#trSrcProject', body).hidden = r.value !== 'project'; $('#trSrcFolder', body).hidden = r.value !== 'folder'; };
  });
  modal({
    title: t('train.new'), body, size: 'mid',
    actions: [{ label: t('common.cancel'), onClick: (c) => c() }, {
      label: t('common.create'), primary: true, onClick: async (c) => {
        const source = $('[name=trSrc]:checked', body).value;
        try {
          const p = await api('/train/projects', { method: 'POST', body: { source, name: $('#trName', body).value.trim(),
            project_id: source === 'project' ? $('#trPid', body).value : null, folder: source === 'folder' ? $('#trFolder', body)?.value ?? null : null,
            model: $('#trNewModel', body).value || null } });
          c(); location.hash = `#/train/${p.id}`;
        } catch (e) { toast(e.message, 'err', 8000); }
      },
    }],
  });
}

async function renderTrain(id) {
  const view = $('#view');
  view.innerHTML = `<section class="page"><div class="empty">${esc(t('common.loading'))}</div></section>`;
  const [proj, info] = await Promise.all([api(`/train/projects/${id}`), api('/aitoolkit')]);
  const d = proj.dataset;
  const src = proj.source === 'folder' ? t('train.src_folder', { path: proj.folder || '/' }) : d.project_name ? t('train.src_project', { name: d.project_name }) : '';
  view.innerHTML = `<section class="page">
    <div class="page-head"><a href="#/train" class="btn ghost" title="${esc(t('ws.back'))}">←</a><h1 id="trTitle">${esc(proj.name)}</h1><span class="spacer"></span>
      <button class="btn" id="trRename">${esc(t('train.rename'))}</button><button class="btn danger" id="trDelete">${esc(t('common.delete'))}</button></div>
    <p class="muted" style="margin-top:0">${esc(src)}${d.available ? ` · ${esc(t('civitai.images', { n: d.images }))}` : ''}${proj.project_id ? ` · <a href="#/p/${esc(proj.project_id)}">${esc(t('train.open_project'))}</a>` : ''}</p>
    ${d.available ? '' : `<div class="alert err" style="margin-bottom:12px">${esc(d.error || '')}</div>`}
    ${trainSetupHTML(info)}
    <div class="tr-layout">
      <div class="tr-panel" id="trFormBox"><h2>${esc(t('train.settings'))}</h2></div>
      <div class="tr-panel"><h2>${esc(t('civitai.runs'))}</h2><div id="trRuns" class="muted"></div></div>
    </div></section>`;
  const form = trainForm(info, proj);
  const start = h(`<button class="btn primary" id="trStart" ${info.online && d.available ? '' : 'disabled'} style="margin-top:12px">▶ ${esc(t('train.start'))}</button>`);
  $('#trFormBox').append(form.el, start);
  const hooks = {
    onChange: () => poll(),
    onRetrain: (run) => {
      form.fill(run.params);
      $('#trModel').scrollIntoView({ block: 'center' });
      toast(t('civitai.retrain_filled', { when: new Date(run.created_at * 1000).toLocaleString(i18n.lang), button: t('train.start') }), 'ok', 8000);
    },
  };
  async function poll() {
    clearTimeout(state.civitaiTimer);
    const box = $('#trRuns');
    if (!box) return;
    let runs = [];
    try { runs = (await api(`/train/projects/${id}`)).runs; } catch { return; }
    if (!$('#trRuns')) return;
    paintTrainRuns(box, runs, hooks);
    form.setRuns(runs);
    if (runs.some((r) => TRAIN_ACTIVE.includes(r.status))) state.civitaiTimer = setTimeout(poll, 4000);
  }
  start.onclick = async () => {
    start.disabled = true;
    try {
      await api(`/train/projects/${id}/runs`, { method: 'POST', body: form.read() });
      toast(t('train.started'), 'ok');
      await poll();
      trainGpuBar($('#trGpu'));
    } catch (e) { toast(e.message, 'err', 10000); }
    start.disabled = false;
  };
  $('#trRename').onclick = async () => {
    const name = await promptBox(t('train.rename'), t('train.name'), proj.name);
    if (!name) return;
    try { await api(`/train/projects/${id}`, { method: 'PATCH', body: { name } }); proj.name = name; $('#trTitle').textContent = name; } catch (e) { toast(e.message, 'err'); }
  };
  $('#trDelete').onclick = async () => {
    if (!await confirmBox(t('train.delete_project_confirm', { name: proj.name }), { danger: true })) return;
    try { await api(`/train/projects/${id}`, { method: 'DELETE' }); location.hash = '#/train'; } catch (e) { toast(e.message, 'err', 8000); }
  };
  paintTrainRuns($('#trRuns'), proj.runs, hooks);
  if (proj.runs.some((r) => TRAIN_ACTIVE.includes(r.status))) state.civitaiTimer = setTimeout(poll, 4000);
}

/** 標註專案的「本機訓練」：用同一個表單送出，送出後到訓練頁看進度。 */
async function localTrainDialog() {
  const [made, info] = await Promise.all([api(`/projects/${state.project.id}/train-project`, { method: 'POST' }), api('/aitoolkit')]);
  const proj = await api(`/train/projects/${made.id}`);
  const form = trainForm(info, proj);
  const body = h('<div></div>');
  body.innerHTML = trainSetupHTML(info);
  body.append(form.el);
  modal({
    title: t('train.dialog_title'), body, size: 'mid',
    actions: [{ label: t('common.close'), onClick: (c) => c() }, { label: t('train.open_page'), onClick: (c) => { c(); location.hash = `#/train/${proj.id}`; } }, {
      label: `▶ ${t('train.start')}`, primary: true, onClick: async (c) => {
        if (!info.online) { toast(t('train.offline'), 'err', 8000); return; }
        try {
          await api(`/train/projects/${proj.id}/runs`, { method: 'POST', body: form.read() });
          toast(t('train.started'), 'ok');
          c(); location.hash = `#/train/${proj.id}`;
        } catch (e) { toast(e.message, 'err', 10000); }
      },
    }],
  });
}

/* ================================================================ 角色篩選（CCIP） */
// 和專案分開：參考圖（目標角色）、排除參考圖（長得像的其他角色，可不加）、要篩選的圖片 → 依相似度挑出目標角色
const FD_ROLES = ['ref', 'neg', 'pool'];
const fd = { s: null, sel: new Set(), auto: true, filter: 'match', shown: 300, timer: null, role: 'pool' };
const fdThreshold = () => (fd.s.threshold ?? fd.s.default_threshold);
const fdCcipMatch = (i) => i.scored && i.score <= fdThreshold() && (i.neg_score == null || i.score < i.neg_score);
// tag 篩選只用在 CCIP 挑出的結果上；有設定篩選時，還沒產生 tag 的圖片無法確認，先不算符合
const fdTagNorm = (s) => s.trim().toLowerCase().split(/\s+/).join('_');
// 多人圖加的 tag（people_overlap 這類）顯示成說明文字
const fdPeopleTagKey = (x) => (x.startsWith('people_') ? Object.keys(fd.s?.people_tags || {}).find((k) => fd.s.people_tags[k] === x) : null);
const fdTagShow = (s) => { const k = fdPeopleTagKey(s); return k ? t(`finder.ptag_${k}`) : s.length > 3 ? s.replace(/_/g, ' ') : s; }; // ^_^ 這類表情 tag 保留底線
const fdTagActive = () => fd.s.tag_filter.include.length + fd.s.tag_filter.exclude.length > 0;
// 多人圖：逐人比對（和 people.judge 相同）：found（最像的人在門檻內）/ no_target / ambiguous
const fdJudge = (p) => {
  const d = [...(p.d || [])].sort((a, b) => a[0] - b[0]), thr = fdThreshold();
  if (!d.length || d[0][0] > thr || (d[0][1] != null && d[0][1] <= d[0][0])) return 'no_target';
  if (d.length > 1 && d[1][0] <= thr && d[1][0] - d[0][0] < fd.s.people_ambiguous) return 'ambiguous';
  return 'found';
};
// 多人圖：目前的模式、門檻和最小短邊下的狀態（和 people.state 相同）。null = 沒開或還沒偵測；ok = 會被處理（裁切 / 白色方塊）
const fdPeopleState = (i) => {
  const mode = fd.s.people_mode, p = i.people;
  if (!mode || !p) return null;
  if (p.n < 2) return 'single';
  const found = fdJudge(p);
  if (found !== 'found') return found;
  return mode === 'crop' && p.crop === 'ok' && p.side < fd.s.people_min_side ? 'small' : p[mode];
};
const fdProcessed = (i) => fdPeopleState(i) === 'ok';
const FD_SKIPPED = ['overlap', 'small', 'no_target', 'ambiguous'];
// 找回：整張圖沒符合，但差異在門檻 + 搜尋範圍內，逐人比對時有一個人在門檻內（和 finder._recovered 相同）
const fdInRecoverRange = (i) => !!fd.s.people_mode && fd.s.people_recover != null && i.role === 'pool' && i.manual !== -1
  && i.scored && i.score <= fdThreshold() + fd.s.people_recover && !fdCcipMatch(i);
const fdRecovered = (i) => fdInRecoverRange(i) && !!i.people && fdJudge(i.people) === 'found';
const fdBestPerson = (i) => Math.min(...i.people.d.map((x) => x[0])); // 畫面裡最像的人的差異
// 多人圖還沒處理：目標圖片還沒偵測，或會被處理但還沒有這個模式處理後的 tag；找回的範圍內還沒逐人比對
// （辨識或「多人圖」裡的「開始處理」會補上）
const fdPeoplePending = (i) => !!fd.s.people_mode && i.role === 'pool' && !i.error && (fdIsTarget(i)
  ? !i.people || (fdProcessed(i) && !i.people_tags?.[fd.s.people_mode])
  : !i.people && fdInRecoverRange(i));
// tag 篩選用的 tag：處理過的多人圖用處理後的圖的 tag（裁切後就沒有 multiple girls）；
// 跳過的多人圖加上跳過原因的 tag，找回的加上 people_recovered（和 finder._filter_tags 相同）
const fdTagList = (i) => {
  const st = fdPeopleState(i);
  const tags = st === 'ok' ? i.people_tags?.[fd.s.people_mode]?.tags ?? null : i.tags;
  if (!tags) return null;
  const extra = [...(FD_SKIPPED.includes(st) ? [fd.s.people_tags[st]] : []), ...(fdRecovered(i) ? [fd.s.people_tags.recovered] : [])];
  return extra.length ? [...tags, ...extra] : tags;
};
const fdTagChar = (i) => (fdProcessed(i) ? i.people_tags?.[fd.s.people_mode]?.char ?? 0 : i.tags_char || 0);
const fdThumb = (i) => (fdProcessed(i) ? `${i.thumb_url}?people=${fd.s.people_mode}` : i.thumb_url);
const fdTagBlock = (i) => { // 被 tag 篩掉的原因（缺少的 / 不能有的 tag / 還沒有 tag），沒被篩掉回傳 null
  if (!fdTagActive()) return null;
  const tags = fdTagList(i);
  if (!tags) return { kind: 'untagged' };
  const miss = fd.s.tag_filter.include.find((x) => !tags.includes(x));
  if (miss) return { tag: miss, kind: 'missing' };
  const bad = fd.s.tag_filter.exclude.find((x) => tags.includes(x));
  return bad ? { tag: bad, kind: 'excluded' } : null;
};
// 手動判定（換門檻、改 tag 篩選或重新辨識都保留）：✕ 不是目標；✓ 是目標（只蓋過 CCIP 的判定，tag 篩選仍然套用）；
// 2 = 忽略 tag 保留（WD14 標錯時用）
const FD_KEEP = 2;
const fdIsTarget = (i) => i.manual === 1 || (i.manual !== -1 && (fdCcipMatch(i) || fdRecovered(i)));
const fdIsMatch = (i) => (i.manual === -1 ? false : i.manual === FD_KEEP ? true : fdIsTarget(i) && !fdTagBlock(i));
const fdManualKey = (m) => ({ 1: 'finder.manual_included', [-1]: 'finder.manual_excluded', [FD_KEEP]: 'finder.manual_kept' })[m];
const fdImages = (role) => fd.s.images.filter((i) => i.role === role);

async function renderFinderList() {
  const view = $('#view');
  view.innerHTML = `<section class="page">
    <div class="page-head"><h1>${esc(t('finder.title'))}</h1><span class="spacer"></span><button class="btn primary" id="fdNew">${esc(t('finder.new'))}</button></div>
    <div class="hero"><h2>${esc(t('finder.hero_title'))}</h2><p class="muted">${esc(t('finder.hero_desc'))}</p></div>
    <div id="fdList"><div class="empty">${esc(t('common.loading'))}</div></div></section>`;
  $('#fdNew').onclick = newFinderDialog;
  const list = await api('/finder');
  const wrap = $('#fdList');
  if (!list.length) { wrap.innerHTML = `<div class="empty">${esc(t('finder.empty'))}</div>`; return; }
  wrap.innerHTML = '<div class="proj-grid"></div>';
  for (const s of list) {
    $('.proj-grid', wrap).append(h(`<a class="proj-card" href="#/finder/${s.id}">
      <div class="cover" ${s.cover_id ? `style="background-image:url('/api/finder/images/${s.cover_id}/thumb')"` : ''}>${s.cover_id ? '' : '◎'}</div>
      <div class="meta"><h3>${esc(s.name)}</h3>
        <div class="sub">${esc(t(`finder.model_${s.model}`))}</div>
        <div class="row" style="font-size:12.5px"><span class="muted">${esc(t('finder.card_counts', { refs: s.ref_count, pool: s.pool_count }))}</span>
          ${s.active_job ? `<span class="badge accent">${esc(t('finder.running'))}</span>` : ''}</div></div></a>`));
  }
}

function newFinderDialog() {
  const body = h(`<div>
    <div class="field"><div class="lbl">${esc(t('finder.name'))}</div><input type="text" id="fdNameIn" placeholder="${esc(t('finder.name_ph'))}" autofocus></div>
    <div class="field"><div class="lbl">${esc(t('finder.model'))}</div><div class="fd-models">
      ${['default', 'large'].map((m, i) => `<label class="choice"><input type="radio" name="fdModelIn" value="${m}" ${i === 0 ? 'checked' : ''}><span><b>${esc(t(`finder.model_${m}`))}</b><small class="muted">${esc(t(`finder.model_${m}_desc`))}</small></span></label>`).join('')}
    </div><div class="help">${esc(t('finder.model_later'))}</div></div></div>`);
  modal({
    title: t('finder.new'), body, size: 'mid',
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('common.create'), primary: true, onClick: async (close) => {
        const s = await api('/finder', { method: 'POST', body: { name: $('#fdNameIn', body).value, model: $('input[name=fdModelIn]:checked', body).value } });
        close(); location.hash = `#/finder/${s.id}`;
      } },
    ],
  });
}

async function renderFinder(sid) {
  fd.s = await api(`/finder/${sid}`);
  fd.sel.clear(); fd.auto = true; fd.filter = 'match'; fd.shown = 300;
  const view = $('#view');
  view.innerHTML = `<section class="page finder">
    <div class="page-head"><a href="#/finder" class="btn ghost" title="${esc(t('ws.back'))}">←</a><h1 id="fdTitle" title="${esc(t('ws.rename_hint'))}"></h1>
      <span class="spacer"></span>
      <select id="fdModel">${['default', 'large'].map((m) => `<option value="${m}">${esc(t(`finder.model_${m}`))}</option>`).join('')}</select>
      <div class="dropdown"><button class="icon-btn" id="fdMenu">⋯</button></div></div>
    <p class="muted" style="margin-top:-8px">${esc(t('finder.page_desc'))}</p>
    <div class="fd-sets">${FD_ROLES.map((r) => `<div class="fd-set" data-role="${r}">
      <div class="fd-set-head"><b>${esc(t(`finder.role_${r}`))}</b><span class="badge" data-count></span><span class="spacer"></span>
        <div class="dropdown"><button class="btn sm" data-add>＋ ${esc(t('finder.add'))} ▾</button></div>
        ${r === 'pool' ? `<button class="btn sm" data-dups title="${esc(t('finder.dup_button_help'))}">${esc(t('finder.dup_button'))}</button>` : ''}
        <button class="btn sm ghost" data-clear title="${esc(t('finder.clear'))}">${esc(t('finder.clear'))}</button></div>
      <div class="help">${esc(t(`finder.role_${r}_help`))}</div>
      <div class="fd-thumbs" data-thumbs></div></div>`).join('')}</div>
    <div class="fd-run" id="fdRun"></div>
    <div id="fdResults"></div></section>`;
  $('#fdTitle').textContent = fd.s.name;
  $('#fdTitle').onclick = async () => {
    const v = await promptBox(t('menu.rename'), t('finder.name'), fd.s.name);
    if (v && v.trim()) { await api(`/finder/${sid}`, { method: 'PATCH', body: { name: v } }); fd.s.name = v.trim(); $('#fdTitle').textContent = fd.s.name; }
  };
  $('#fdModel').value = fd.s.model;
  $('#fdModel').onchange = async (e) => {
    fd.s = { ...fd.s, ...await api(`/finder/${sid}`, { method: 'PATCH', body: { model: e.target.value } }) };
    toast(t('finder.model_changed'), 'info', 6000); finderRefresh();
  };
  $('#fdMenu').onclick = (e) => dropdown(e.currentTarget, [
    { label: t('menu.rename'), onClick: () => $('#fdTitle').click() },
    { label: t('finder.dup_title'), help: t('finder.dup_button_help'), onClick: () => finderDupDialog('pool') },
    '-',
    { label: t('finder.delete'), help: t('finder.delete_help'), onClick: async () => {
      if (!await confirmBox(t('finder.delete_confirm', { name: fd.s.name }), { ok: t('common.delete'), danger: true })) return;
      await api(`/finder/${sid}`, { method: 'DELETE' }); location.hash = '#/finder';
    } },
  ]);
  $$('.fd-set', view).forEach((box) => {
    const role = box.dataset.role;
    $('[data-add]', box).onclick = (e) => dropdown(e.currentTarget, [
      { label: t('finder.src_files'), help: t('finder.src_files_help'), onClick: () => { fd.role = role; $('#fileInput').click(); } },
      { label: t('finder.src_folder'), onClick: () => { fd.role = role; $('#folderInput').click(); } },
      { label: t('finder.src_server'), help: t('finder.src_server_help'), onClick: () => serverImportDialog({
        importFn: (path, recursive) => api(`/finder/${sid}/import-server`, { method: 'POST', body: { role, path, recursive } }),
        after: finderImported }) },
      { label: t('smb.menu'), help: t('smb.menu_help_finder'), onClick: () => smbDialog({ kind: 'finder', sessionId: sid, role }) },
      { label: t('finder.src_project'), help: t('finder.src_project_help'), onClick: () => finderProjectPicker(role) },
      ...(role === 'pool' ? [{ label: t('finder.src_finder'), help: t('finder.src_finder_help'), onClick: () => finderCopyPicker() }] : []),
    ]);
    setupDrop(box, (files) => finderUpload(role, files));
    if ($('[data-dups]', box)) $('[data-dups]', box).onclick = () => finderDupDialog(role, 'all');
    $('[data-clear]', box).onclick = async () => {
      const n = fdImages(role).length;
      if (!n || !await confirmBox(t('finder.clear_confirm', { n, role: t(`finder.role_${role}`) }), { ok: t('finder.clear'), danger: true })) return;
      await api(`/finder/${sid}/clear?role=${role}`, { method: 'POST' }); await finderReload();
    };
  });
  $('#fileInput').onchange = (e) => { finderUpload(fd.role, [...e.target.files].map((x) => [x, x.name])); e.target.value = ''; };
  $('#folderInput').onchange = (e) => { finderUpload(fd.role, [...e.target.files].map((x) => [x, x.webkitRelativePath || x.name])); e.target.value = ''; };
  finderRefresh();
  if (fd.s.active_job) finderWatch(fd.s.active_job.id);
}

async function finderReload() {
  fd.s = await api(`/finder/${fd.s.id}`);
  finderRefresh();
}

function finderRefresh() {
  finderRefreshSets();
  finderRunBar();
  finderResults();
}

function finderRefreshSets() {
  for (const role of FD_ROLES) {
    const box = $(`.fd-set[data-role="${role}"]`);
    if (!box) return;
    const imgs = fdImages(role);
    $('[data-count]', box).textContent = imgs.length;
    $('[data-clear]', box).hidden = !imgs.length;
    if ($('[data-dups]', box)) $('[data-dups]', box).hidden = imgs.length < 2;
    const shown = role === 'pool' ? imgs.slice(0, 16) : imgs;
    const odd = (i) => role === 'ref' && i.scored && i.score > fdThreshold();  // 和其他參考圖不像：可能放錯圖
    $('[data-thumbs]', box).innerHTML = shown.map((i) => `<div class="fd-thumb ${odd(i) ? 'odd' : ''}" title="${esc(i.rel_path || i.original_name)}${odd(i) ? ` — ${esc(t('finder.ref_odd'))}` : ''}${i.error ? ` — ${esc(i.error)}` : ''}">
        <img loading="lazy" src="${i.thumb_url}" alt="">${role === 'pool' ? '' : `<button class="fd-x" data-del="${i.id}" title="${esc(t('common.delete'))}">✕</button>`}
        ${odd(i) ? '<span class="badge warn">?</span>' : ''}${i.error ? '<span class="badge warn">!</span>' : ''}</div>`).join('')
      + (role === 'pool' && imgs.length > shown.length ? `<div class="fd-more muted">${esc(t('finder.pool_more', { n: imgs.length - shown.length }))}</div>` : '')
      || `<div class="muted fd-empty">${esc(t(`finder.role_${role}_empty`))}</div>`;
    $$('[data-del]', box).forEach((b) => { b.onclick = async () => { await api(`/finder/${fd.s.id}/images/delete`, { method: 'POST', body: { ids: [b.dataset.del] } }); await finderReload(); }; });
  }
}

function finderRunBar(job = null) {
  const bar = $('#fdRun');
  if (!bar) return;
  const refs = fdImages('ref'), pool = fdImages('pool');
  if (job) {
    const pct = job.total ? (job.done / job.total) * 100 : 0;
    bar.innerHTML = `<div class="row"><span>${esc(job.message || '')} ${job.total ? `${job.done}/${job.total}` : ''}</span><span class="spacer"></span>
      <button class="btn sm" id="fdCancel">${esc(t('common.cancel'))}</button></div><div class="progress"><i style="width:${pct}%"></i></div>`;
    $('#fdCancel').onclick = () => api(`/jobs/${job.id}/cancel`, { method: 'POST' }).catch((e) => toast(e.message, 'err'));
    return;
  }
  const wantTags = store.get('finderTags', true);
  const untagged = wantTags ? pool.filter((i) => !i.tags && !i.error).length : 0;
  const people = pool.filter(fdPeoplePending).length; // 辨識時會順便處理
  const stale = pool.some((i) => !i.scored && !i.error) || refs.some((i) => !i.has_feature && !i.error) || untagged > 0 || people > 0;
  const ready = refs.length && pool.length;
  const scoredAny = pool.some((i) => i.scored);
  bar.innerHTML = `<div class="row"><button class="btn primary" id="fdStart" ${ready && stale ? '' : 'disabled'}>▶ ${esc(t(scoredAny ? 'finder.rerun' : 'finder.run'))}</button>
    <span class="muted">${esc(!refs.length ? t('finder.need_refs') : !pool.length ? t('finder.need_pool')
      : stale ? (scoredAny && !pool.some((i) => !i.scored && !i.error) && untagged ? t('finder.need_tags', { n: untagged })
        : scoredAny && !pool.some((i) => !i.scored && !i.error) && people ? t('finder.need_people', { n: people })
          : t(scoredAny ? 'finder.stale' : 'finder.ready', { n: pool.length })) : t('finder.up_to_date'))}</span>
    <span class="spacer"></span>
    <label class="check" title="${esc(t('finder.gen_tags_help'))}"><input type="checkbox" id="fdTags" ${wantTags ? 'checked' : ''}> ${esc(t('finder.gen_tags'))}</label>
    <label class="check" title="${esc(t('finder.free_vram_help'))}"><input type="checkbox" id="fdFreeVram" ${store.get('finderFreeVram', false) ? 'checked' : ''}> ${esc(t('finder.free_vram'))}</label>
    <div class="dropdown"><button class="btn sm" id="fdVram" title="${esc(t('vram.button_help'))}">${esc(t('vram.button'))} ▾</button></div></div>`;
  $('#fdFreeVram').onchange = (e) => store.set('finderFreeVram', e.target.checked);
  $('#fdTags').onchange = (e) => { store.set('finderTags', e.target.checked); finderRunBar(); };
  $('#fdVram').onclick = (e) => { e.stopPropagation(); vramMenu(e.currentTarget); };
  $('#fdStart').onclick = () => finderStart(wantTags);
}

async function finderStart(tags) {
  try {
    const job = await api(`/finder/${fd.s.id}/run`, { method: 'POST', body: { free_vram: store.get('finderFreeVram', false), tags } });
    finderWatch(job.id);
  } catch (e) { toast(e.message, 'err'); }
}

function finderWatch(jobId) {
  clearTimeout(fd.timer);
  const tick = async () => {
    if (!$('#fdRun')) return;
    let job;
    try { job = await api(`/jobs/${jobId}`); } catch { fd.timer = setTimeout(tick, 2000); return; }
    if (['done', 'cancelled', 'error'].includes(job.status)) {
      await finderReload();
      fd.auto = true;
      toast(job.message + (job.errors?.length ? ` · ${t('finder.read_errors', { n: job.failed })}` : ''), job.status === 'done' ? 'ok' : job.status === 'error' ? 'err' : 'warn', 7000);
      return;
    }
    finderRunBar(job);
    fd.timer = setTimeout(tick, 1000);
  };
  tick();
}

function finderResults() {
  const wrap = $('#fdResults');
  if (!wrap) return;
  if (!fdImages('pool').some((i) => i.scored)) { wrap.innerHTML = ''; return; }
  const thr = fdThreshold(), def = fd.s.default_threshold;
  // 門檻滑桿只畫一次：拖曳時只更新下面的結果，不然滑桿會被換掉、拖到一半中斷
  wrap.innerHTML = `<div class="fd-res-head">
      <h2>${esc(t('finder.results'))}</h2><span class="badge ok" id="fdMatchCount"></span>
      <span class="spacer"></span>
      <label class="fd-thr" title="${esc(t('finder.threshold_help'))}">${esc(t('finder.threshold'))}
        <input type="range" id="fdThr" min="0.05" max="0.35" step="0.001" value="${thr}"><b id="fdThrVal">${thr.toFixed(3)}</b></label>
      <button class="btn sm ghost" id="fdThrReset" ${fd.s.threshold == null ? 'disabled' : ''} title="${esc(t('finder.threshold_reset', { v: def.toFixed(3) }))}">↺ ${def.toFixed(3)}</button></div>
    <div id="fdTagBar" class="fd-tagbar"></div>
    <div id="fdResBody"></div>`;
  const thrIn = $('#fdThr');
  thrIn.oninput = () => { fd.s.threshold = +thrIn.value; $('#fdThrVal').textContent = (+thrIn.value).toFixed(3); $('#fdThrReset').disabled = false; finderResultsSoon(); };
  thrIn.onchange = () => {
    api(`/finder/${fd.s.id}`, { method: 'PATCH', body: { threshold: +thrIn.value } }).catch((e) => toast(e.message, 'err'));
    finderRefreshSets();
  };
  $('#fdThrReset').onclick = async () => { fd.s = { ...fd.s, ...await api(`/finder/${fd.s.id}`, { method: 'PATCH', body: { reset_threshold: true } }) }; finderRefresh(); };
  finderResultsBody();
}

function finderResultsBody() {
  const body = $('#fdResBody');
  if (!body) return;
  const pool = fdImages('pool').filter((i) => i.scored || i.manual > 0).sort((a, b) => (a.score ?? 9) - (b.score ?? 9));
  const matches = pool.filter(fdIsMatch);
  const blocked = pool.filter((i) => i.manual !== FD_KEEP && fdIsTarget(i) && fdTagBlock(i));
  const tagOut = blocked.filter((i) => fdTagBlock(i).kind !== 'untagged');
  const untagged = blocked.filter((i) => fdTagBlock(i).kind === 'untagged');
  const group = fd.s.people_mode ? pool.filter((i) => fdIsTarget(i) && (i.people?.n >= 2 || fdRecovered(i))) : []; // 多人圖（處理的、跳過的和找回的）
  if ((fd.filter === 'tagout' && !tagOut.length) || (fd.filter === 'untagged' && !untagged.length)
    || (fd.filter === 'people' && !group.length)) fd.filter = 'match';
  if (fd.auto) fd.sel = new Set(matches.map((i) => i.id));
  const list = fd.filter === 'match' ? matches : fd.filter === 'other' ? pool.filter((i) => !fdIsMatch(i))
    : fd.filter === 'tagout' ? tagOut : fd.filter === 'untagged' ? untagged : fd.filter === 'people' ? group : pool;
  $('#fdMatchCount').textContent = t('finder.match_count', { n: matches.length, total: pool.length });
  finderTagBar();
  // 多人圖的處理結果：已裁切 / 已遮擋，或跳過的原因
  const peopleBadge = (i) => {
    const st = fdPeopleState(i);
    const found = fdRecovered(i) ? `<span class="badge ok" title="${esc(t('finder.people_recovered_help', { v: fdBestPerson(i).toFixed(3) }))}">${esc(t('finder.people_recovered'))}</span>` : '';
    if (!st || st === 'single') return found;
    return found + (st === 'ok' ? `<span class="badge ok" title="${esc(t('finder.people_done_help'))}">${esc(t(`finder.people_done_${fd.s.people_mode}`))}</span>`
      : `<span class="badge warn" title="${esc(t(`finder.people_skip_${st}_help`, { n: fd.s.people_min_side }))}">${esc(t(`finder.people_skip_${st}`))}</span>`);
  };
  const why = (i) => { const b = fd.filter === 'tagout' && fdTagBlock(i); return b && b.kind !== 'untagged' ? `<span class="badge warn" title="${esc(t(`finder.tag_why_${b.kind}`, { tag: fdTagShow(b.tag) }))}">${b.kind === 'missing' ? '∅' : '−'} ${esc(fdTagShow(b.tag))}</span>` : ''; };
  body.innerHTML = `<div class="fd-res-bar">
      <div class="seg">${[['match', matches.length], ...(tagOut.length ? [['tagout', tagOut.length]] : []), ...(untagged.length ? [['untagged', untagged.length]] : []),
        ...(group.length ? [['people', group.length]] : []), ['other', pool.length - matches.length], ['all', pool.length]].map(([f, n]) => `<button class="btn sm ${fd.filter === f ? 'active' : ''}" data-f="${f}" ${['tagout', 'untagged', 'people'].includes(f) || (f === 'match' && fdTagActive()) ? `title="${esc(t(`finder.filter_${f}_help`))}"` : ''}>${esc(t(`finder.filter_${f}`))} <small>${n}</small></button>`).join('')}</div>
      <span class="muted">${esc(t('finder.selected', { n: fd.sel.size }))}${fd.auto ? ` · ${esc(t('finder.auto_select'))}` : ''}</span>
      <span class="spacer"></span>
      <button class="btn sm" data-s="match">${esc(t('finder.sel_match'))}</button>
      <button class="btn sm" data-s="shown">${esc(t('finder.sel_shown'))}</button>
      <button class="btn sm" data-s="invert">${esc(t('finder.sel_invert'))}</button>
      <button class="btn sm ghost" data-s="none">${esc(t('finder.sel_none'))}</button>
      <button class="btn sm" id="fdDups" ${matches.length > 1 ? '' : 'disabled'} title="${esc(t('finder.dup_scope_matches_help'))}">${esc(t('finder.dup_button'))}</button>
      <button class="btn sm ${fd.s.people_mode ? 'active' : ''}" id="fdPeople" title="${esc(t('finder.people_button_help'))}">${esc(t('finder.people_button'))}</button>
      <button class="btn sm" data-m="exclude" ${fd.sel.size ? '' : 'disabled'}>✕ ${esc(t('finder.bulk_exclude', { n: fd.sel.size }))}</button>
      <button class="btn sm" data-m="include" ${fd.sel.size ? '' : 'disabled'}>✓ ${esc(t('finder.bulk_include', { n: fd.sel.size }))}</button>
      <button class="btn sm primary" id="fdDownload" ${fd.sel.size ? '' : 'disabled'}>⬇ ${esc(t('finder.download', { n: fd.sel.size }))}</button>
      <button class="btn sm primary" id="fdToProject" ${fd.sel.size ? '' : 'disabled'}>→ ${esc(t('finder.to_project', { n: fd.sel.size }))}</button></div>
    <div class="fd-grid">${list.slice(0, fd.shown).map((i) => `<div class="fd-card ${fd.sel.has(i.id) ? 'selected' : ''} ${fdIsMatch(i) ? 'match' : ''}" data-id="${i.id}" title="${esc(i.rel_path || i.original_name)}">
        <div class="thumb"><img loading="lazy" src="${fdThumb(i)}" alt=""></div>
        <div class="sel"><input type="checkbox" ${fd.sel.has(i.id) ? 'checked' : ''}></div>
        <div class="fd-tools">${fdMarkButton(i)}<button class="fd-zoom" title="${esc(t('finder.preview'))}">⤢</button></div>
        <div class="fd-score"><span>${i.score == null ? '' : esc(t('finder.diff', { v: i.score.toFixed(3) }))}</span>${why(i)}${peopleBadge(i)}${i.manual ? `<span class="badge ${i.manual > 0 ? 'ok' : 'warn'}">${esc(t(fdManualKey(i.manual)))}</span>` : ''}${i.neg_score != null && i.neg_score <= i.score ? `<span class="badge warn" title="${esc(t('finder.neg_closer_help', { v: i.neg_score.toFixed(3) }))}">${esc(t('finder.neg_closer'))}</span>` : ''}</div></div>`).join('')}</div>
    ${list.length > fd.shown ? `<div class="row" style="justify-content:center;margin-top:14px"><button class="btn" id="fdMore">${esc(t('finder.show_more', { n: list.length - fd.shown }))}</button></div>` : ''}
    ${!list.length ? `<div class="empty">${esc(t('finder.no_results'))}</div>` : `<div class="help" style="margin-top:10px">${esc(t('finder.manual_help'))}</div>`}`;
  $('#fdDups', body).onclick = () => finderDupDialog('pool', 'matches');
  $('#fdPeople', body).onclick = () => finderPeopleDialog();
  $$('[data-m]', body).forEach((b) => {
    b.onclick = async () => {
      const ids = [...fd.sel];
      if (b.dataset.m === 'exclude' && ids.length > 10 && !await confirmBox(t('finder.bulk_exclude_confirm', { n: ids.length }))) return;
      finderMark(ids, b.dataset.m);
    };
  });
  $$('[data-f]', body).forEach((b) => { b.onclick = () => { fd.filter = b.dataset.f; fd.shown = 300; finderResultsBody(); }; });
  $$('[data-s]', body).forEach((b) => {
    b.onclick = () => {
      const a = b.dataset.s;
      fd.auto = a === 'match';
      if (a === 'match') fd.sel = new Set(matches.map((i) => i.id));
      if (a === 'shown') list.forEach((i) => fd.sel.add(i.id));
      if (a === 'invert') fd.sel = new Set(pool.filter((i) => !fd.sel.has(i.id)).map((i) => i.id));
      if (a === 'none') fd.sel.clear();
      finderResultsBody();
    };
  });
  $$('.fd-card', body).forEach((card) => {
    card.onclick = (e) => {
      if (e.target.closest('.fd-zoom')) { finderPreview(list, list.findIndex((i) => i.id === card.dataset.id)); return; }
      const mark = e.target.closest('[data-mark]');
      if (mark) { finderMark([card.dataset.id], mark.dataset.mark); return; }
      const id = card.dataset.id;
      fd.auto = false;
      if (fd.sel.has(id)) fd.sel.delete(id); else fd.sel.add(id);
      finderResultsBody();
    };
  });
  if ($('#fdMore')) $('#fdMore').onclick = () => { fd.shown += 300; finderResultsBody(); };
  $('#fdDownload').onclick = finderDownload;
  $('#fdToProject').onclick = finderToProjectDialog;
}
const finderResultsSoon = debounce(() => finderResultsBody(), 120);

// ---- tag 篩選列（在 CCIP 挑出的結果上再用 WD14 tag 篩）
function finderTagBar() {
  const bar = $('#fdTagBar');
  if (!bar) return;
  const f = fd.s.tag_filter;
  const ccip = fdImages('pool').filter(fdIsTarget);
  const tagged = ccip.filter(fdTagList);
  const missing = ccip.length - tagged.length;
  const focused = document.activeElement?.id === 'fdTagIn';
  if (!tagged.length) {
    bar.innerHTML = ccip.length ? `<div class="row"><b>${esc(t('finder.tag_filter'))}</b><span class="muted">${esc(t('finder.tags_none'))}</span>
      <button class="btn sm" id="fdTagGen">${esc(t('finder.tags_generate'))}</button></div>` : '';
    if ($('#fdTagGen', bar)) $('#fdTagGen', bar).onclick = () => finderStart(true);
    return;
  }
  // 常見 tag：角色 tag 在前；每張都有的 tag 拿來篩沒有意義，不列
  const count = new Map(), chars = new Set();
  for (const i of tagged) fdTagList(i).forEach((x, k) => { count.set(x, (count.get(x) || 0) + 1); if (k < fdTagChar(i)) chars.add(x); });
  const used = new Set([...f.include, ...f.exclude]);
  const ranked = [...count].filter(([x, n]) => !used.has(x) && (n < tagged.length || tagged.length === 1)).sort((a, b) => b[1] - a[1]);
  // 多人圖加的 tag（重疊、找回…）排最前面，方便快速篩選
  const sug = [...ranked.filter(([x]) => fdPeopleTagKey(x)), ...ranked.filter(([x]) => chars.has(x)).slice(0, 6),
    ...ranked.filter(([x]) => !chars.has(x) && !fdPeopleTagKey(x)).slice(0, 18)];
  const chip = (x, kind) => `<span class="fd-tchip ${kind}" title="${esc(t(`finder.tag_${kind}_help`))}">${kind === 'inc' ? '✓' : '✕'} ${esc(fdTagShow(x))}<button data-rm="${esc(x)}" title="${esc(t('common.delete'))}">✕</button></span>`;
  bar.innerHTML = `<div class="row fd-tagrow"><b>${esc(t('finder.tag_filter'))}</b>
      <input type="text" id="fdTagIn" list="fdTagList" placeholder="${esc(t('finder.tag_ph'))}" autocomplete="off">
      <datalist id="fdTagList">${[...count].sort((a, b) => b[1] - a[1]).slice(0, 800).map(([x, n]) => (fdPeopleTagKey(x)
        ? `<option value="${esc(x)}">${esc(fdTagShow(x))} · ${n}</option>` : `<option value="${esc(fdTagShow(x))}">${n}</option>`)).join('')}</datalist>
      ${f.include.map((x) => chip(x, 'inc')).join('')}${f.exclude.map((x) => chip(x, 'exc')).join('')}
      ${used.size ? `<button class="btn sm ghost" id="fdTagClear">${esc(t('finder.tag_clear'))}</button>` : ''}</div>
    ${sug.length ? `<div class="fd-tagsug"><span class="muted">${esc(t('finder.tag_common'))}</span>${sug.map(([x, n]) => `<span class="fd-sug ${chars.has(x) ? 'char' : fdPeopleTagKey(x) ? 'ptag' : ''}">
        <button data-inc="${esc(x)}" title="${esc(t('finder.tag_add_inc', { tag: fdTagShow(x) }))}">${esc(fdTagShow(x))} <small>${n}</small></button><button data-exc="${esc(x)}" title="${esc(t('finder.tag_add_exc', { tag: fdTagShow(x) }))}">−</button></span>`).join('')}</div>` : ''}
    <div class="help">${esc(t('finder.tag_help'))}${missing ? ` ${esc(t(used.size ? 'finder.tags_missing_filtered' : 'finder.tags_missing', { n: missing }))}` : ''}
      ${missing ? `<button class="btn sm ghost" id="fdTagGen">${esc(t('finder.tags_generate'))}</button>` : ''}</div>`;
  const setFilter = (include, exclude) => {
    fd.s.tag_filter = { include, exclude };
    api(`/finder/${fd.s.id}`, { method: 'PATCH', body: { tag_filter: fd.s.tag_filter } }).catch((e) => toast(e.message, 'err'));
    finderResultsBody();
  };
  const add = (x, kind) => {
    x = fdTagNorm(x);
    if (!x) return;
    const inc = f.include.filter((y) => y !== x), exc = f.exclude.filter((y) => y !== x);
    (kind === 'exc' ? exc : inc).push(x);
    setFilter(inc, exc);
  };
  const input = $('#fdTagIn', bar);
  // Enter 加入；前面加 - 代表不能有；逗號可以一次輸入多個
  input.onkeydown = (e) => {
    if (e.key !== 'Enter' || !input.value.trim()) return;
    e.preventDefault();
    const parts = input.value.split(',').map((x) => x.trim()).filter(Boolean);
    let inc = [...f.include], exc = [...f.exclude];
    for (const p of parts) {
      const neg = p.startsWith('-'), x = fdTagNorm(neg ? p.slice(1) : p);
      if (!x) continue;
      inc = inc.filter((y) => y !== x); exc = exc.filter((y) => y !== x);
      (neg ? exc : inc).push(x);
    }
    setFilter(inc, exc);
    setTimeout(() => $('#fdTagIn')?.focus(), 0);
  };
  $$('[data-inc]', bar).forEach((b) => { b.onclick = () => add(b.dataset.inc, 'inc'); });
  $$('[data-exc]', bar).forEach((b) => { b.onclick = () => add(b.dataset.exc, 'exc'); });
  $$('[data-rm]', bar).forEach((b) => { b.onclick = () => setFilter(f.include.filter((y) => y !== b.dataset.rm), f.exclude.filter((y) => y !== b.dataset.rm)); });
  if ($('#fdTagClear', bar)) $('#fdTagClear', bar).onclick = () => setFilter([], []);
  if ($('#fdTagGen', bar)) $('#fdTagGen', bar).onclick = () => finderStart(true);
  if (focused) input.focus();
}

// ---- 移除重複：列出幾乎相同的圖片分組，確認後移除（每組預設保留畫質最好的一張）
// 差異門檻（小圖每個值的平均差，0–255）對應的說明
const fdDupBand = (v) => (v <= 2 ? 'same' : v <= 6 ? 'mouth' : v <= 11 ? 'pose' : 'loose');

async function finderDupDialog(role = 'pool', scope = null) {
  const sid = fd.s.id;
  // 在目前的結果裡找：重複的標成不符合（可以復原）；在整組裡找：從這個篩選移除
  const canMatch = role === 'pool' && fdImages('pool').some((i) => i.scored);
  scope = canMatch ? scope || 'matches' : 'all';
  const thrOf = (sc) => +store.get(`finderDupThr_${sc}`, sc === 'matches' ? 6 : 4);
  let thr = thrOf(scope), data = null, seq = 0, shown = 0, timer = null;
  const PAGE = 120; // 5 萬張可能有上千組：分批顯示，移除時仍然處理全部的組
  const keep = new Map(), skip = new Set(); // 組 → 改留的圖片；不處理的組
  const body = h(`<div class="fd-dups">
      <div class="row fd-dup-opts">${canMatch ? `<div class="seg">${['matches', 'all'].map((sc) => `<button class="btn sm" data-sc="${sc}" title="${esc(t(`finder.dup_scope_${sc}_help`))}">${esc(t(`finder.dup_scope_${sc}`))}</button>`).join('')}</div>` : ''}
        <label class="fd-thr" title="${esc(t('finder.dup_threshold_help'))}">${esc(t('finder.dup_threshold'))}
          <input type="range" id="fdDupThr" min="1" max="16" step="0.5"><b id="fdDupThrVal"></b></label>
        <span class="muted" id="fdDupBand"></span><span class="fd-dup-warn" id="fdDupWarn"></span></div>
      <div id="fdDupBody"></div>
      <div class="help" id="fdDupHelp"></div></div>`);
  const m = modal({
    title: t('finder.dup_title'), body, size: 'browser',
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('finder.dup_remove', { n: 0 }), danger: true, onClick: async (close) => {
        const ids = data.groups.flatMap((g, gi) => (skip.has(gi) ? [] : g.ids.filter((id) => id !== (keep.get(gi) || g.keep))));
        if (!ids.length) return;
        if (data.scope === 'matches') await api(`/finder/${sid}/manual`, { method: 'POST', body: { ids, action: 'exclude' } });
        else await api(`/finder/${sid}/images/delete`, { method: 'POST', body: { ids } });
        close();
        toast(t(data.scope === 'matches' ? 'finder.dup_excluded' : 'finder.dup_removed', { n: ids.length }), 'ok');
        await finderReload();
      } },
    ],
  });
  const btn = $('.modal-foot .danger', m.el), box = $('#fdDupBody', body), thrIn = $('#fdDupThr', body);
  const open = () => document.body.contains(m.el);
  const count = () => {
    const n = data ? data.groups.reduce((s, g, gi) => s + (skip.has(gi) ? 0 : g.ids.length - 1), 0) : 0;
    btn.textContent = t(scope === 'matches' ? 'finder.dup_exclude' : 'finder.dup_remove', { n }); btn.disabled = !n;
  };
  const showThr = () => {
    thrIn.value = thr; $('#fdDupThrVal', body).textContent = thr.toFixed(1);
    $('#fdDupBand', body).textContent = t(`finder.dup_band_${fdDupBand(thr)}`);
    // 同背景、不同角色的圖平均差異約 8：在所有圖片裡找時提醒一下
    $('#fdDupWarn', body).textContent = scope === 'all' && thr >= 7 ? t('finder.dup_band_all_warn') : '';
  };
  const drawGroup = (gi, el = $(`.fd-dup-group[data-g="${gi}"]`, box)) => {
    const g = data.groups[gi], k = keep.get(gi) || g.keep;
    el.classList.toggle('skip', skip.has(gi));
    $$('.fd-dup-img', el).forEach((x) => {
      const on = x.dataset.id === k;
      x.classList.toggle('keep', on); x.classList.toggle('drop', !on);
      $('.badge', x).className = `badge ${on ? 'ok' : 'warn'}`; $('.badge', x).textContent = t(on ? 'finder.dup_keep' : data.scope === 'matches' ? 'finder.dup_drop_matches' : 'finder.dup_drop');
    });
  };
  let imgs = {};
  const groupHTML = (g, gi) => `<div class="fd-dup-group" data-g="${gi}">
        <label class="check"><input type="checkbox" data-skip ${skip.has(gi) ? '' : 'checked'}> ${esc(t('finder.dup_group', { i: gi + 1, n: g.ids.length }))}</label>
        <div class="fd-dup-imgs">${g.ids.map((id) => { const i = imgs[id] || {}; return `<div class="fd-dup-img" data-id="${id}" title="${esc(i.rel_path || i.name || '')}${i.width ? ` · ${i.width}×${i.height}` : ''}">
          <img loading="lazy" src="/api/finder/images/${id}/thumb" alt=""><span class="badge"></span><button class="fd-zoom" data-zoom title="${esc(t('finder.preview'))}">⤢</button>
          <div class="fd-dup-meta">${i.width ? `${i.width}×${i.height}` : ''} · ${esc((i.name || '').split('.').pop().toUpperCase())}${scope === 'all' && i.match ? ` · <b>${esc(t('finder.is_match'))}</b>` : ''}</div></div>`; }).join('')}</div></div>`;
  const more = () => { // 再多顯示一批
    const list = $('.fd-dup-list', box), end = Math.min(data.groups.length, shown + PAGE);
    list.insertAdjacentHTML('beforeend', data.groups.slice(shown, end).map((g, k) => groupHTML(g, shown + k)).join(''));
    [...list.children].slice(shown, end).forEach((el, k) => drawGroup(shown + k, el));
    shown = end;
    const btnMore = $('#fdDupMore', box);
    btnMore.hidden = shown >= data.groups.length;
    btnMore.textContent = t('finder.dup_more', { n: data.groups.length - shown });
  };
  const draw = () => {
    imgs = data.items;
    shown = 0;
    const partial = data.missing ? `<div class="alert info">${esc(t('finder.dup_partial', { n: data.missing }))}</div>` : '';
    const sfx = data.scope === 'matches' ? '_matches' : '';
    box.innerHTML = data.groups.length ? `${partial}<p>${esc(t(`finder.dup_found${sfx}`, { groups: data.groups.length, n: data.removable, total: data.total - data.missing }))}</p>
      <div class="fd-dup-list"></div><div class="row" style="justify-content:center;margin-top:10px"><button class="btn" id="fdDupMore"></button></div>`
      : `${partial}<div class="empty">${esc(t(`finder.dup_none${sfx}`, { total: data.total - data.missing }))}</div>`;
    if (data.groups.length) { $('#fdDupMore', box).onclick = more; more(); }
    count();
  };
  const progress = (text, pct) => { box.innerHTML = `<div class="fd-dup-wait"><span>${esc(text)}</span>${pct == null ? '' : `<div class="progress"><i style="width:${pct}%"></i></div>`}</div>`; };
  const load = async () => {
    const my = ++seq;
    keep.clear(); skip.clear(); data = null; count();
    $$('[data-sc]', body).forEach((b) => b.classList.toggle('active', b.dataset.sc === scope));
    $('#fdDupHelp', body).textContent = t(scope === 'matches' ? 'finder.dup_help_matches' : 'finder.dup_help');
    showThr();
    if (!box.querySelector('.fd-dup-list')) progress(t('common.loading'));
    else box.classList.add('loading'); // 拖門檻時先留著舊的結果
    const url = () => `/finder/${sid}/duplicates?role=${role}&threshold=${thr}&scope=${scope}`;
    try {
      let r = await api(url());
      // 還沒有指紋的圖片先讀一次（辨識過的圖片已經有）。這個篩選已經有工作在跑時（它也會順便算指紋），
      // 不再排一個工作在後面等，先比對已經有指紋的圖片
      if (r.missing && !r.busy) {
        const { job } = await api(`/finder/${sid}/hash`, { method: 'POST', body: { role } });
        if (job) {
          finderWatch(job.id);
          for (;;) {
            if (!open() || my !== seq) return;
            const j = await api(`/jobs/${job.id}`);
            if (['done', 'cancelled', 'error'].includes(j.status)) { if (j.status !== 'done') throw new Error(j.message); break; }
            progress(`${j.status === 'queued' ? t('finder.dup_queued') : t('finder.dup_hashing')} ${j.done}/${j.total}`, j.total ? (j.done / j.total) * 100 : 0);
            await new Promise((res) => setTimeout(res, 700));
          }
        }
        r = await api(url());
      }
      if (!open() || my !== seq) return;
      box.classList.remove('loading');
      data = r; draw();
    } catch (e) { if (my === seq) { box.classList.remove('loading'); box.innerHTML = `<div class="alert err">${esc(e.message)}</div>`; } }
  };
  $$('[data-sc]', body).forEach((b) => { b.onclick = () => { scope = b.dataset.sc; thr = thrOf(scope); box.innerHTML = ''; load(); }; });
  thrIn.oninput = () => {
    thr = +thrIn.value; showThr();
    clearTimeout(timer); timer = setTimeout(() => { store.set(`finderDupThr_${scope}`, thr); load(); }, 300);
  };
  box.onclick = (e) => {
    const g = e.target.closest('.fd-dup-group');
    if (!g || !data) return;
    const gi = +g.dataset.g;
    if (e.target.matches('[data-skip]')) { if (e.target.checked) skip.delete(gi); else skip.add(gi); drawGroup(gi); count(); return; }
    const img = e.target.closest('.fd-dup-img');
    if (!img) return;
    if (e.target.closest('[data-zoom]')) {
      const i = imgs[img.dataset.id];
      modal({ title: i ? `${i.name}${i.width ? `（${i.width}×${i.height}）` : ''}` : '', size: 'wide', body: `<div class="fd-preview"><img src="/api/finder/images/${img.dataset.id}/file" alt=""></div>` });
      return;
    }
    keep.set(gi, img.dataset.id); skip.delete(gi); $('[data-skip]', g).checked = true; drawGroup(gi); count();
  };
  load();
}

// 多人圖：在目標圖片裡找出每個人，只留下目標角色（裁切或白色方塊蓋住別人）；可以順便找回整張圖不夠像的目標
async function finderPeopleDialog() {
  const sid = fd.s.id;
  const body = h(`<div class="fd-people">
      <p>${esc(t('finder.people_intro'))}</p>
      <div class="seg">${['off', 'crop', 'mask'].map((x) => `<button class="btn sm" data-pm="${x}">${esc(t(`finder.people_mode_${x}`))}</button>`).join('')}</div>
      <div class="muted" id="fdPmHelp"></div>
      <div class="fd-pm-opts" id="fdPmOpts">
        <div id="fdPmSideBox"><label class="fd-thr">${esc(t('finder.people_min_side'))}
          <input type="range" id="fdPmSide" min="0" max="1024" step="32"><b id="fdPmSideVal"></b></label>
          <div class="help">${esc(t('finder.people_min_side_help'))}</div></div>
        <div><label class="check"><input type="checkbox" id="fdPmRec"> ${esc(t('finder.people_recover'))}</label>
          <label class="fd-thr" id="fdPmRecBox">${esc(t('finder.people_recover_range'))}
            <input type="range" id="fdPmRecR" min="0.02" max="0.5" step="0.01"><b id="fdPmRecVal"></b></label>
          <div class="help" id="fdPmRecHelp"></div></div></div>
      <div id="fdPmStats"></div>
      <div class="help">${esc(t('finder.people_help'))}</div></div>`);
  const m = modal({
    title: t('finder.people_title'), body,
    actions: [
      { label: t('common.close'), onClick: (c) => c() },
      { label: t('finder.people_start', { n: 0 }), primary: true, onClick: async (close) => {
        try {
          const { job } = await api(`/finder/${sid}/people`, { method: 'POST' });
          close();
          if (job) finderWatch(job.id);
        } catch (e) { toast(e.message, 'err'); }
      } },
    ],
  });
  const btn = $('.modal-foot .primary', m.el);
  const side = $('#fdPmSide', body), rec = $('#fdPmRec', body), range = $('#fdPmRecR', body);
  const save = async (patch) => {
    try {
      const r = await api(`/finder/${sid}`, { method: 'PATCH', body: patch });
      fd.s = { ...fd.s, ...r };
    } catch (e) { toast(e.message, 'err'); }
    draw(); finderResultsBody();
  };
  const draw = () => {
    const mode = fd.s.people_mode || 'off';
    $$('[data-pm]', body).forEach((b) => b.classList.toggle('active', b.dataset.pm === mode));
    $('#fdPmHelp', body).textContent = t(`finder.people_mode_${mode}_help`);
    $('#fdPmOpts', body).hidden = mode === 'off';
    $('#fdPmSideBox', body).hidden = mode !== 'crop';
    side.value = fd.s.people_min_side;
    $('#fdPmSideVal', body).textContent = +fd.s.people_min_side ? `${fd.s.people_min_side} px` : t('finder.people_min_side_none');
    const r = fd.s.people_recover;
    rec.checked = r != null;
    $('#fdPmRecBox', body).hidden = r == null;
    if (r != null) range.value = r;
    $('#fdPmRecVal', body).textContent = r == null ? '' : `+${r.toFixed(2)}`;
    const pool = fdImages('pool').filter((i) => !i.error);
    const inRange = r == null || mode === 'off' ? [] : pool.filter(fdInRecoverRange);
    $('#fdPmRecHelp', body).textContent = r == null ? t('finder.people_recover_help')
      : t('finder.people_recover_info', { max: (fdThreshold() + r).toFixed(3), n: inRange.length, todo: inRange.filter((i) => !i.people).length });
    const targets = pool.filter(fdIsTarget);
    const todo = mode === 'off' ? 0 : pool.filter(fdPeoplePending).length;
    btn.textContent = t('finder.people_start', { n: todo }); btn.hidden = !todo;
    if (mode === 'off') { $('#fdPmStats', body).innerHTML = ''; return; }
    const st = {};
    targets.forEach((i) => { const k = fdPeoplePending(i) ? 'pending' : fdPeopleState(i); st[k] = (st[k] || 0) + 1; });
    const skip = FD_SKIPPED.filter((k) => st[k]);
    const found = targets.filter(fdRecovered).length, unchecked = inRange.filter((i) => !i.people).length;
    $('#fdPmStats', body).innerHTML = `<div class="fd-pm-stats">
        <div><b>${st.ok || 0}</b> ${esc(t(`finder.people_stat_ok_${mode}`))}</div>
        <div><b>${skip.reduce((n, k) => n + st[k], 0)}</b> ${esc(t('finder.people_stat_skip'))}${skip.map((k) => ` <span class="badge warn" title="${esc(t(`finder.people_skip_${k}_help`, { n: fd.s.people_min_side }))}">${esc(t(`finder.people_skip_${k}`))} ${st[k]}</span>`).join('')}</div>
        <div><b>${st.single || 0}</b> ${esc(t('finder.people_stat_single'))}</div>
        ${r != null ? `<div><b>${found}</b> ${esc(t('finder.people_stat_found'))}</div>` : ''}
        ${st.pending ? `<div><b>${st.pending}</b> ${esc(t('finder.people_stat_pending'))}</div>` : ''}
        ${unchecked ? `<div><b>${unchecked}</b> ${esc(t('finder.people_stat_unchecked'))}</div>` : ''}</div>`;
  };
  $$('[data-pm]', body).forEach((b) => { b.onclick = () => save({ people_mode: b.dataset.pm }); });
  // 拖曳時先在本機套用（統計和結果跟著變），放開才存
  side.oninput = () => { fd.s.people_min_side = +side.value; draw(); finderResultsSoon(); };
  side.onchange = () => save({ people_min_side: +side.value });
  range.oninput = () => { fd.s.people_recover = +range.value; draw(); finderResultsSoon(); };
  range.onchange = () => { store.set('finderRecover', +range.value); save({ people_recover: +range.value }); };
  rec.onchange = () => save({ people_recover: rec.checked ? +store.get('finderRecover', 0.1) : 0 });
  draw();
}

function fdMarkButton(i) {
  const b = (mark, cls, icon, key) => `<button class="fd-mark ${cls}" data-mark="${mark}" title="${esc(t(key))}">${icon}</button>`;
  if (i.manual !== FD_KEEP && fdIsTarget(i) && fdTagBlock(i)) return b('keep', 'in', '＋', 'finder.mark_keep'); // 被 tag 篩掉的目標
  if (i.manual) return b('clear', '', '↺', 'finder.mark_clear');
  return fdIsMatch(i) ? b('exclude', 'ex', '✕', 'finder.mark_exclude') : b('include', 'in', '✓', 'finder.mark_include');
}

async function finderMark(ids, action, quiet = false) {
  if (!ids.length) return;
  try {
    await api(`/finder/${fd.s.id}/manual`, { method: 'POST', body: { ids, action } });
  } catch (e) { toast(e.message, 'err'); return; }
  const value = { include: 1, exclude: -1, keep: FD_KEEP, clear: null }[action];
  const set = new Set(ids);
  fd.s.images.forEach((i) => { if (set.has(i.id)) i.manual = value; });
  if (!fd.auto) ids.forEach((id) => (action === 'exclude' ? fd.sel.delete(id) : action !== 'clear' && fd.sel.add(id)));
  if (!quiet) toast(t(`finder.marked_${action}`, { n: ids.length }), 'ok', 2500);
  finderResultsBody();
}

function finderPreview(list, idx) {
  const body = h('<div class="fd-preview"><img id="fdpImg" alt=""><div class="row" id="fdpMeta"></div><div class="fd-ptags" id="fdpTags"></div></div>');
  const m = modal({ title: '', body, size: 'wide', onClose: () => { document.removeEventListener('keydown', keys); finderResultsBody(); } });
  let original = false; // 多人圖：看處理後的圖（預設）或原圖
  const show = (i) => {
    idx = Math.max(0, Math.min(list.length - 1, i));
    const img = list[idx], processed = fdProcessed(img);
    $('#fdpImg', body).src = processed && !original ? `${img.image_url}?people=${fd.s.people_mode}` : img.image_url;
    $('.modal-head h3', m.el).textContent = `${img.original_name}（${idx + 1} / ${list.length}）`;
    $('#fdpMeta', body).innerHTML = `<span>${img.score == null ? '' : `${esc(t('finder.diff', { v: img.score.toFixed(3) }))} · `}${esc(t(fdIsMatch(img) ? 'finder.is_match' : 'finder.not_match'))}${img.manual ? ` · ${esc(t(fdManualKey(img.manual)))}` : ''}${fdRecovered(img) ? ` · ${esc(t('finder.people_recovered_help', { v: fdBestPerson(img).toFixed(3) }))}` : ''}${!fdIsMatch(img) && fdIsTarget(img) && fdTagBlock(img) ? ` · ${esc(t('finder.blocked_by_tags'))}` : ''}</span>
      <span class="muted" style="font-size:12px">${esc(t('finder.preview_keys'))}</span><span class="spacer"></span>
      ${processed ? `<button class="btn ${original ? 'active' : ''}" id="fdpOrig" title="${esc(t('finder.people_original_help'))}">${esc(t('finder.people_original'))}</button>` : ''}
      <button class="btn ${img.manual === -1 ? 'active' : ''}" id="fdpEx">✕ ${esc(t('finder.mark_exclude'))}</button>
      <button class="btn ${img.manual === 1 ? 'active' : ''}" id="fdpIn">✓ ${esc(t('finder.mark_include'))}</button>
      ${img.manual === FD_KEEP || (fdIsTarget(img) && fdTagBlock(img)) ? `<button class="btn ${img.manual === FD_KEEP ? 'active' : ''}" id="fdpKeep" title="${esc(t('finder.mark_keep_help'))}">＋ ${esc(t('finder.mark_keep'))}</button>` : ''}
      <label class="check"><input type="checkbox" id="fdpSel" ${fd.sel.has(img.id) ? 'checked' : ''}> ${esc(t('finder.select_this'))}</label>
      <button class="btn" id="fdpPrev">‹</button><button class="btn" id="fdpNext">›</button>`;
    const f = fd.s.tag_filter;
    const ptags = fdTagList(img);
    $('#fdpTags', body).innerHTML = ptags ? ptags.map((x) => `<span class="fd-ptag ${f.include.includes(x) ? 'inc' : f.exclude.includes(x) ? 'exc' : ''}">${esc(fdTagShow(x))}</span>`).join('') : '';
    $('#fdpEx', body).onclick = () => markAndNext('exclude');
    $('#fdpIn', body).onclick = () => markAndNext('include');
    if ($('#fdpKeep', body)) $('#fdpKeep', body).onclick = () => markAndNext('keep');
    if ($('#fdpOrig', body)) $('#fdpOrig', body).onclick = () => { original = !original; show(idx); };
    $('#fdpSel', body).onchange = (e) => { fd.auto = false; if (e.target.checked) fd.sel.add(img.id); else fd.sel.delete(img.id); };
    $('#fdpPrev', body).onclick = () => show(idx - 1);
    $('#fdpNext', body).onclick = () => show(idx + 1);
  };
  // 判定後跳下一張：同一張再按一次就取消
  const markAndNext = async (action) => {
    const img = list[idx];
    const same = img.manual === { exclude: -1, include: 1, keep: FD_KEEP }[action];
    await finderMark([img.id], same ? 'clear' : action, true);
    show(same ? idx : idx + 1);
  };
  const keys = (e) => {
    if (e.key === 'ArrowLeft') show(idx - 1);
    if (e.key === 'ArrowRight') show(idx + 1);
    if (e.key === ' ') { e.preventDefault(); $('#fdpSel', body).click(); }
    if (e.key === 'x' || e.key === 'X' || e.key === 'Delete') markAndNext('exclude');
    if (e.key === 'v' || e.key === 'V') markAndNext('include');
  };
  document.addEventListener('keydown', keys);
  show(idx);
}

async function finderUpload(role, pairs) {
  const ok = /\.(png|jpe?g|jfif|webp|bmp|gif|tiff?|avif|zip)$/i;
  pairs = pairs.filter(([, p]) => ok.test(p) && !p.split('/').some((seg) => seg.startsWith('.')));
  if (!pairs.length) { toast(t('upload.none'), 'warn'); return; }
  const batches = [];
  let cur = [], size = 0;
  for (const pair of pairs) {
    if (cur.length && (cur.length >= 40 || size > 80e6)) { batches.push(cur); cur = []; size = 0; }
    cur.push(pair); size += pair[0].size;
  }
  if (cur.length) batches.push(cur);
  const total = pairs.reduce((s, p) => s + p[0].size, 0) || 1;
  let sent = 0;
  const result = { added: 0, skipped: [] };
  const bar = $('#fdRun');
  const draw = (loaded) => {
    const pct = Math.round(((sent + loaded) / total) * 100);
    bar.innerHTML = `<span>${esc(t('upload.progress', { pct }))}</span><div class="progress"><i style="width:${pct}%"></i></div>`;
  };
  draw(0);
  try {
    for (const b of batches) {
      const r = await uploadXHR(`/api/finder/${fd.s.id}/upload?role=${role}`, b.map((x) => x[0]), b.map((x) => x[1]), draw);
      sent += b.reduce((s, p) => s + p[0].size, 0);
      result.added += r.added; result.skipped.push(...r.skipped);
      draw(0);
    }
    finderImported(result);
  } catch (e) {
    toast(t('upload.failed', { error: e.message }), 'err');
    await finderReload();
  }
}

async function finderImported(r) {
  importToast(r);
  await finderReload();
}

async function finderProjectPicker(role) {
  const projects = await api('/projects');
  if (!projects.length) { toast(t('finder.no_projects'), 'warn'); return; }
  const body = h(`<div class="fd-picker">
      <div class="row"><select id="fpProj">${projects.map((p) => `<option value="${p.id}">${esc(p.name)}（${p.image_count}）</option>`).join('')}</select>
        <span class="spacer"></span><button class="btn sm" id="fpAll">${esc(t('ws.select_all'))}</button><button class="btn sm ghost" id="fpNone">${esc(t('finder.sel_none'))}</button></div>
      <div class="help">${esc(t(role === 'pool' ? 'finder.pick_pool_help' : 'finder.pick_ref_help'))}</div>
      <div class="up-grid" id="fpGrid"></div></div>`);
  let imgs = [];
  const picked = new Set();
  const m = modal({
    title: t('finder.pick_title', { role: t(`finder.role_${role}`) }), body, size: 'mid',
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('finder.pick_add', { n: 0 }), primary: true, onClick: async (close) => {
        if (!picked.size) return;
        const r = await api(`/finder/${fd.s.id}/import-project`, { method: 'POST', body: { role, project_id: $('#fpProj', body).value, ids: [...picked] } });
        close(); finderImported(r);
      } },
    ],
  });
  const addBtn = $('.modal-foot .primary', m.el);
  const draw = () => {
    $('#fpGrid', body).innerHTML = imgs.map((i) => `<div class="up-item fp-item ${picked.has(i.id) ? 'picked' : ''}" data-id="${i.id}" title="${esc(i.original_name)}"><img loading="lazy" src="${i.thumb_url}" alt=""><input type="checkbox" ${picked.has(i.id) ? 'checked' : ''}></div>`).join('');
    addBtn.textContent = t('finder.pick_add', { n: picked.size }); addBtn.disabled = !picked.size;
  };
  const load = async () => {
    imgs = await api(`/projects/${$('#fpProj', body).value}/images`);
    picked.clear();
    if (role === 'pool') imgs.forEach((i) => picked.add(i.id));
    draw();
  };
  $('#fpProj', body).onchange = load;
  $('#fpAll', body).onclick = () => { imgs.forEach((i) => picked.add(i.id)); draw(); };
  $('#fpNone', body).onclick = () => { picked.clear(); draw(); };
  $('#fpGrid', body).onclick = (e) => {
    const it = e.target.closest('.fp-item');
    if (!it) return;
    if (picked.has(it.dataset.id)) picked.delete(it.dataset.id); else picked.add(it.dataset.id);
    draw();
  };
  load();
}

// 重用其他篩選的「要篩選的圖片」（同一部作品換角色找）：特徵、tag、指紋一起帶過來，只要再算參考圖
async function finderCopyPicker() {
  const sid = fd.s.id;
  const others = (await api('/finder')).filter((x) => x.id !== sid && x.pool_count);
  if (!others.length) { toast(t('finder.copy_none'), 'warn'); return; }
  const modelName = (m) => t(`finder.model_${m}`);
  const body = h(`<div class="fd-copy">
      <p>${esc(t('finder.copy_intro'))}</p>
      <div class="fd-copy-list">${others.map((x, k) => `<label class="fd-copy-item">
        <input type="radio" name="fdCopy" value="${x.id}" ${k ? '' : 'checked'}>
        <span class="grow">${esc(x.name)}</span>
        <span class="muted">${esc(t('finder.copy_count', { n: x.pool_count }))}</span>
        ${x.model !== fd.s.model ? `<span class="badge warn" title="${esc(t('finder.copy_model_help', { model: modelName(x.model) }))}">${esc(modelName(x.model))}</span>` : ''}</label>`).join('')}</div>
      <div class="help">${esc(t('finder.copy_help'))}</div></div>`);
  modal({
    title: t('finder.copy_title'), body,
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('finder.copy_add'), primary: true, onClick: async (close) => {
        const source = $('input[name="fdCopy"]:checked', body)?.value;
        if (!source) return;
        const busy = toast(t('finder.copy_doing'), 'info', 600000);
        try {
          const r = await api(`/finder/${sid}/import-finder`, { method: 'POST', body: { source_id: source } });
          close();
          const done = !r.added || r.reused === r.added ? 'copy_done_all' : r.reused ? 'copy_done_some' : 'copy_done_none';
          toast(t(`finder.${done}`, { n: r.added, reused: r.reused }) + (r.duplicates ? ` ${t('finder.copy_dups', { n: r.duplicates })}` : ''),
            r.added ? 'ok' : 'warn', 8000);
          await finderReload();
        } catch (e) { toast(e.message, 'err'); } finally { busy.remove(); }
      } },
    ],
  });
}

async function finderDownload() {
  const busy = toast(t('finder.zipping'), 'info', 600000);
  try {
    const r = await api(`/finder/${fd.s.id}/download`, { method: 'POST', body: { ids: [...fd.sel] } });
    const a = document.createElement('a'); a.href = r.download_url; a.download = r.file; document.body.append(a); a.click(); a.remove();
    toast(t('finder.downloaded', { n: r.count }), 'ok');
  } catch (e) { toast(e.message, 'err'); } finally { busy.remove(); }
}

// 匯入專案：選目的地，並列出重複的圖片讓使用者自己決定要不要匯入
// （專案裡已經有一模一樣的：預設略過；這批之間相似的：預設全部匯入）
async function finderToProjectDialog() {
  const projects = await api('/projects');
  const lt = state.system.lora_types;
  const sid = fd.s.id, ids = [...fd.sel];
  const PAGE = 60;
  let chk = null, existing = [], seq = 0, timer = null, shown = 0, thr = +store.get('finderImportDupThr', 6);
  // ready：這個目的地檢查完了，畫面上選什麼就匯入什麼（一模一樣的也照選擇）；
  // 檢查失敗時照舊：專案裡或這批裡已經有一樣的都略過
  let ready = false, checking = false;
  const keepExisting = new Set(); // 專案裡已經有、仍然要匯入的
  const drop = new Set(); // 相似分組裡不匯入的
  const body = h(`<div>
    <label class="check"><input type="radio" name="fdDest" value="new" checked> ${esc(t('finder.dest_new'))}</label>
    <div id="fdNewWrap" class="fd-dest">
      <div class="field"><div class="lbl">${esc(t('newproj.name'))}</div><input type="text" id="fdpName" value="${esc(fd.s.name)}"></div>
      <div class="row">
        <div class="field grow"><div class="lbl">${esc(t('newproj.base_model'))}</div>${profileSelectHTML('fdpProfile', 'illustrious')}</div>
        <div class="field grow"><div class="lbl">${esc(t('newproj.lora_type'))}</div><select id="fdpType">${Object.entries(lt).map(([k, v]) => `<option value="${k}">${esc(v.name)}</option>`).join('')}</select></div>
      </div>
      <div class="field"><div class="lbl">${esc(t('newproj.trigger'))}</div><input type="text" id="fdpTrigger" placeholder="${esc(t('newproj.trigger_ph'))}"></div>
    </div>
    ${projects.length ? `<label class="check"><input type="radio" name="fdDest" value="old"> ${esc(t('finder.dest_existing'))}</label>
    <div id="fdOldWrap" class="fd-dest" hidden><select id="fdpProj">${projects.map((p) => `<option value="${p.id}">${esc(p.name)}</option>`).join('')}</select></div>` : ''}
    <div class="help">${esc(t('finder.to_project_help'))}</div>
    <div class="fd-imp" id="fdImp"></div></div>`);
  const box = $('#fdImp', body);
  const dest = () => ($('input[name=fdDest]:checked', body).value === 'new' ? null : $('#fdpProj', body).value);
  const m = modal({
    title: t('finder.to_project', { n: ids.length }), body, size: 'mid',
    actions: [
      { label: t('common.cancel'), onClick: (c) => c() },
      { label: t('common.import'), primary: true, onClick: async (close) => {
        const pid = dest();
        const send = finalIds();
        if (!send.length) return;
        const payload = { ids: send, allow_duplicates: ready, ...(pid
          ? { project_id: pid }
          : { new_project: { name: $('#fdpName', body).value, profile: $('#fdpProfile', body).value, lora_type: $('#fdpType', body).value, trigger: $('#fdpTrigger', body).value } }) };
        const r = await api(`/finder/${sid}/to-project`, { method: 'POST', body: payload });
        close();
        let msg = t('finder.imported', { n: r.added, name: r.project.name });
        if (ids.length > send.length) msg += ` ${t('finder.imported_left_out', { n: ids.length - send.length })}`;
        if (r.skipped.length) msg += ` ${t('finder.imported_skipped', { n: r.skipped.length })}`;
        const go = await confirmBox(msg, { ok: t('finder.go_project') });
        if (go) location.hash = `#/p/${r.project.id}`;
      } },
    ],
  });
  const btn = $('.modal-foot .primary', m.el);
  const open = () => document.body.contains(m.el);
  // 目前的檢查結果只對同一個目的地有效：換目的地前送出的就照舊（重複的略過）
  const existingSet = () => new Set(existing.map((x) => x.id));
  function finalIds() {
    const ex = existingSet();
    return ids.filter((id) => !drop.has(id) && (!ex.has(id) || keepExisting.has(id)));
  }
  const count = () => { const n = finalIds().length; btn.textContent = t('finder.imp_button', { n }); btn.disabled = !n || checking; };
  const identical = (g, id) => { // 小圖完全一樣、尺寸也一樣：通常是同一個檔案的副本
    const a = chk.similar.items[id] || {}, b = chk.similar.items[g.keep] || {};
    return id !== g.keep && g.diffs?.[id] === 0 && a.width === b.width && a.height === b.height;
  };
  const thumb = (id) => `/api/finder/images/${id}/thumb${chk?.people?.[id] ? `?people=${chk.people[id]}` : ''}`;
  const imgHTML = (id, info, extra = '') => `<div class="fd-dup-img" data-id="${id}" title="${esc(info.rel_path || info.name || '')}${info.width ? ` · ${info.width}×${info.height}` : ''}">
      <img loading="lazy" src="${thumb(id)}" alt=""><span class="badge"></span><button class="fd-zoom" data-zoom title="${esc(t('finder.preview'))}">⤢</button>
      <div class="fd-dup-meta">${info.width ? `${info.width}×${info.height}` : ''}${extra}</div></div>`;
  const paint = () => { // 縮圖上的「匯入／不匯入」
    const ex = existingSet();
    $$('.fd-dup-img', box).forEach((x) => {
      const id = x.dataset.id, inExisting = x.closest('[data-sec=existing]');
      const on = !drop.has(id) && (!ex.has(id) || keepExisting.has(id));
      x.classList.toggle('keep', on); x.classList.toggle('drop', !on);
      $('.badge', x).className = `badge ${on ? 'ok' : 'warn'}`;
      $('.badge', x).textContent = t(on ? 'finder.imp_in' : inExisting ? 'finder.imp_skip' : 'finder.imp_out');
    });
    count();
  };
  const groupHTML = (g, gi) => `<div class="fd-dup-group" data-g="${gi}"><div class="muted">${esc(t('finder.dup_group', { i: gi + 1, n: g.ids.length }))}</div>
      <div class="fd-dup-imgs">${g.ids.map((id) => imgHTML(id, chk.similar.items[id] || {}, id === g.keep ? ` · <b>${esc(t('finder.imp_suggest'))}</b>`
        : identical(g, id) ? ` · <b>${esc(t('finder.imp_identical'))}</b>` : '')).join('')}</div></div>`;
  const more = () => {
    const sim = chk.similar, list = $('.fd-dup-list', box), end = Math.min(sim.groups.length, shown + PAGE);
    list.insertAdjacentHTML('beforeend', sim.groups.slice(shown, end).map((g, k) => groupHTML(g, shown + k)).join(''));
    shown = end;
    const b = $('#fdImpMore', box);
    b.hidden = shown >= sim.groups.length; b.textContent = t('finder.dup_more', { n: sim.groups.length - shown });
    paint();
  };
  const draw = () => {
    const sim = chk.similar, pid = dest();
    const nIdent = sim.groups.reduce((a, g) => a + g.ids.filter((id) => identical(g, id)).length, 0);
    shown = 0;
    const exHTML = !pid ? '' : `<div class="fd-imp-sec" data-sec="existing">
        <div class="fd-imp-head"><b>${esc(t('finder.imp_existing_title', { n: existing.length }))}</b>
          ${existing.length ? `<span class="fd-imp-acts"><button class="btn sm" data-ex="in">${esc(t('finder.imp_all_in'))}</button><button class="btn sm" data-ex="out">${esc(t('finder.imp_all_out'))}</button></span>` : ''}</div>
        ${existing.length ? `<div class="help">${esc(t('finder.imp_existing_help'))}</div>
          <div class="fd-dup-imgs fd-imp-wrap">${existing.map((x) => imgHTML(x.id, x)).join('')}</div>`
          : `<div class="muted">${esc(t('finder.imp_existing_none'))}</div>`}</div>`;
    const simHTML = `<div class="fd-imp-sec" data-sec="similar">
        <div class="fd-imp-head"><b>${esc(t('finder.imp_similar_title', { groups: sim.groups.length, n: sim.groups.reduce((a, g) => a + g.ids.length, 0) }))}</b>
          ${sim.groups.length ? `<span class="fd-imp-acts">${nIdent ? `<button class="btn sm" data-sim="identical" title="${esc(t('finder.imp_skip_identical_help'))}">${esc(t('finder.imp_skip_identical', { n: nIdent }))}</button>` : ''}<button class="btn sm" data-sim="one">${esc(t('finder.imp_keep_one'))}</button><button class="btn sm" data-sim="all">${esc(t('finder.imp_all_in'))}</button></span>` : ''}</div>
        <div class="row fd-dup-opts"><label class="fd-thr" title="${esc(t('finder.dup_threshold_help'))}">${esc(t('finder.dup_threshold'))}
          <input type="range" id="fdImpThr" min="1" max="16" step="0.5" value="${thr}"><b>${thr.toFixed(1)}</b></label>
          <span class="muted">${esc(t(`finder.dup_band_${fdDupBand(thr)}`))}</span></div>
        ${sim.missing ? `<div class="alert info">${esc(t('finder.imp_similar_missing', { n: sim.missing }))}</div>` : ''}
        ${sim.groups.length ? `<div class="help">${esc(t('finder.imp_similar_help'))}</div><div class="fd-dup-list"></div>
          <div class="row" style="justify-content:center;margin-top:8px"><button class="btn sm" id="fdImpMore"></button></div>`
          : `<div class="muted">${esc(t('finder.imp_similar_none'))}</div>`}</div>`;
    box.innerHTML = exHTML + simHTML;
    if (sim.groups.length) { $('#fdImpMore', box).onclick = more; more(); }
    const thrIn = $('#fdImpThr', box);
    thrIn.oninput = () => {
      thr = +thrIn.value; thrIn.nextElementSibling.textContent = thr.toFixed(1);
      thrIn.parentElement.nextElementSibling.textContent = t(`finder.dup_band_${fdDupBand(thr)}`);
      clearTimeout(timer); timer = setTimeout(() => { store.set('finderImportDupThr', thr); load(false); }, 300);
    };
    paint();
  };
  // withExisting：換目的地時重新比對專案（要讀每張圖）；只改門檻時沿用上次的結果
  const load = async (withExisting = true) => {
    const my = ++seq, pid = dest();
    checking = true;
    if (withExisting) { existing = []; keepExisting.clear(); chk = null; ready = false; box.innerHTML = `<div class="fd-dup-wait"><span>${esc(t('finder.imp_checking'))}</span></div>`; }
    else box.classList.add('loading');
    count();
    drop.clear();
    try {
      const r = await api(`/finder/${sid}/to-project/check`, { method: 'POST', body: { ids, threshold: thr, ...(withExisting && pid ? { project_id: pid } : {}) } });
      if (!open() || my !== seq) return;
      if (withExisting) existing = r.existing;
      chk = r; ready = true; checking = false; box.classList.remove('loading'); draw();
    } catch (e) {
      if (my !== seq) return;
      checking = false; ready = false; chk = null; existing = []; keepExisting.clear(); drop.clear();
      box.classList.remove('loading');
      box.innerHTML = `<div class="alert err">${esc(t('finder.imp_check_failed', { error: e.message }))}</div>`;
      count();
    }
  };
  box.onclick = (e) => {
    if (!chk) return;
    const exBtn = e.target.closest('[data-ex]'), simBtn = e.target.closest('[data-sim]');
    if (exBtn) { keepExisting.clear(); if (exBtn.dataset.ex === 'in') existing.forEach((x) => keepExisting.add(x.id)); paint(); return; }
    if (simBtn) {
      drop.clear();
      if (simBtn.dataset.sim === 'one') chk.similar.groups.forEach((g) => g.ids.forEach((id) => { if (id !== g.keep) drop.add(id); }));
      if (simBtn.dataset.sim === 'identical') chk.similar.groups.forEach((g) => g.ids.forEach((id) => { if (identical(g, id)) drop.add(id); }));
      paint(); return;
    }
    const img = e.target.closest('.fd-dup-img');
    if (!img) return;
    const id = img.dataset.id;
    if (e.target.closest('[data-zoom]')) {
      const info = chk.similar.items[id] || existing.find((x) => x.id === id) || {};
      const q = chk.people?.[id] ? `?people=${chk.people[id]}` : '';
      modal({ title: info.name ? `${info.name}${info.width ? `（${info.width}×${info.height}）` : ''}` : '', size: 'wide', body: `<div class="fd-preview"><img src="/api/finder/images/${id}/file${q}" alt=""></div>` });
      return;
    }
    if (img.closest('[data-sec=existing]')) { if (keepExisting.has(id)) keepExisting.delete(id); else { keepExisting.add(id); drop.delete(id); } }
    else if (drop.has(id)) drop.delete(id);
    else drop.add(id);
    paint();
  };
  $$('input[name=fdDest]', body).forEach((r) => { r.onchange = () => {
    $('#fdNewWrap', body).hidden = r.value !== 'new' || !r.checked;
    if ($('#fdOldWrap', body)) $('#fdOldWrap', body).hidden = r.value !== 'old' || !r.checked;
    load();
  }; });
  if ($('#fdpProj', body)) $('#fdpProj', body).onchange = () => load();
  count();
  load();
}

/* ================================================================ 底模指南 */
function guideHTML(p, compact = false) {
  const g = p.guide;
  const d = p.defaults;
  const lt = state.system.lora_types;
  const trainRows = Object.entries(g.training).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('');
  const copyBlock = (code) => `<div class="copy-wrap"><pre><code>${esc(code)}</code></pre><button class="btn sm copy" data-copy>${esc(t('common.copy'))}</button></div>`;
  return `${compact ? `<h3 style="margin-bottom:6px">${esc(p.name)}</h3>` : ''}
    <p>${md(g.caption_style)}</p>
    <h2>${esc(t('guide.tag_order'))}</h2><div class="order">${g.tag_order.map((x) => `<span>${esc(x)}</span>`).join('<i>→</i>')}</div>
    <h2>${esc(t('guide.example'))}</h2>${copyBlock(g.example)}
    ${p.rating_map ? `<h2>${esc(t('guide.rating_map'))}</h2><div class="order">${Object.entries(p.rating_map).map(([k, v]) => `<span>${esc(ratingName(k))} → <code>${esc(v)}</code></span>`).join('')}</div>` : ''}
    ${g.nsfw ? `<h2>${esc(t('guide.nsfw'))}</h2><p>${md(g.nsfw)}</p><p class="muted">${md(state.system.nsfw_common || '')}</p>` : ''}
    <h2>${esc(t('guide.training'))}</h2><dl class="kv">${trainRows}<dt>${esc(t('guide.civitai_base'))}</dt><dd>${esc(p.civitai_base)}</dd></dl>
    <h2>${esc(t('guide.a1111'))}</h2>
    <div class="lbl muted" style="font-size:12.5px">Positive</div>${copyBlock(g.a1111.positive)}
    <div class="lbl muted" style="font-size:12.5px">Negative</div>${g.a1111.negative ? copyBlock(g.a1111.negative) : `<p class="muted">${esc(g.a1111.negative_note)}</p>`}
    <p class="muted">${esc(g.a1111.settings)}</p>
    ${g.notes?.length ? `<h2>${esc(t('guide.notes'))}</h2><ul>${g.notes.map((n) => `<li>${md(n)}</li>`).join('')}</ul>` : ''}
    ${compact ? '' : `<h2>${esc(t('guide.defaults'))}</h2><dl class="kv">
      <dt>${esc(t('guide.caption_mode'))}</dt><dd>${esc(state.system.caption_modes[d.caption_mode])}</dd>
      <dt>${esc(t('guide.thresholds'))}</dt><dd>${d.general_threshold} / ${d.character_threshold}</dd>
      <dt>${esc(t('guide.max_tags'))}</dt><dd>${d.max_tags}</dd>
      <dt>VLM</dt><dd>${esc(d.use_vlm ? t('guide.vlm_on', { detail: t(`settings.detail_${d.vlm_detail}`) }) : t('common.off'))}</dd>
      <dt>${esc(t('guide.rating_tags'))}</dt><dd>${esc(onOff(d.include_rating))}</dd>
      ${d.prefix_tags ? `<dt>${esc(t('guide.prefix'))}</dt><dd><code>${esc(d.prefix_tags)}</code></dd>` : ''}
    </dl>
    <h2>${esc(t('guide.by_lora_type'))}</h2>${Object.values(lt).map((x) => `<h3 style="margin:12px 0 4px">${esc(x.name)}</h3><ul>${x.tips.map((tip) => `<li>${md(tip)}</li>`).join('')}</ul>`).join('')}`}`;
}

async function renderGuide(key) {
  key = key || 'illustrious';
  const p = await api(`/profiles/${key}`);
  $('#view').innerHTML = `<section class="page">
    <div class="page-head"><h1>${esc(t('guide.title'))}</h1><span class="spacer"></span><a class="btn" href="/api/profiles/${key}/guide.md?lang=${encodeURIComponent(i18n.lang)}" target="_blank">${esc(t('guide.markdown'))}</a></div>
    <div class="guide-layout">
      <nav class="guide-list">${state.profiles.map((x) => `<a href="#/guide/${x.key}" class="${x.key === key ? 'active' : ''}">${esc(x.name)}</a>`).join('')}</nav>
      <article class="doc"><h1 style="font-size:20px">${esc(p.name)}</h1><p class="muted">${esc(p.summary)}</p>${guideHTML(p)}</article>
    </div></section>`;
  bindCopy($('#view'));
}

/* ================================================================ API / MCP */
// 與 app/mcp_server.py 註冊的工具一致（順序相同）；工具數也從這裡算
const MCP_TOOLS = [
  'list_profiles', 'get_tagging_guide', 'quick_tag_image', 'list_projects', 'create_project', 'update_project_settings',
  'get_project', 'add_images_from_urls', 'list_server_import_folders', 'import_server_folder', 'start_tagging',
  'tag_with_claude_or_codex', 'refine_captions', 'get_job_status', 'list_captions', 'get_image', 'update_image_caption',
  'detect_white_blocks', 'detect_frames', 'upscale_images', 'restore_upscaled_images', 'bulk_edit_tags', 'get_tag_stats', 'export_dataset',
  'get_civitai_training_types', 'prepare_civitai_training', 'get_civitai_preparation', 'submit_civitai_training',
  'get_local_training_info', 'get_training_project_for_tag_project', 'start_local_training', 'get_local_training',
  'stop_local_training', 'get_civitai_training', 'list_active_civitai_trainings', 'import_lora_to_a1111',
];

function renderApi() {
  const o = location.origin;
  const auth = state.system.auth;
  const hdr = auth ? ' \\\n  -H "Authorization: Bearer $API_KEY"' : '';
  const snip = (title, code) => `<div class="field"><div class="lbl">${esc(title)}</div><div class="copy-wrap"><pre><code>${esc(code)}</code></pre><button class="btn sm copy" data-copy>${esc(t('common.copy'))}</button></div></div>`;
  const mcpJson = JSON.stringify({ mcpServers: { 'lora-tag-studio': { type: 'http', url: `${o}/mcp`, ...(auth ? { headers: { Authorization: 'Bearer <API_KEY>' } } : {}) } } }, null, 2);
  const mcpRemote = JSON.stringify({ mcpServers: { 'lora-tag-studio': { command: 'npx', args: ['-y', 'mcp-remote', `${o}/mcp`, ...(auth ? ['--header', 'Authorization: Bearer <API_KEY>'] : [])] } } }, null, 2);
  // 工具表的名稱在底線後可以換行（<wbr>），手機上長名稱不會把表格撐出畫面
  $('#view').innerHTML = `<section class="page">
    <div class="page-head"><h1>${esc(t('api.title'))}</h1><span class="spacer"></span>
      <a class="btn" href="/docs" target="_blank">Swagger UI</a><a class="btn" href="/openapi.json" target="_blank">openapi.json</a><a class="btn" href="/llms.txt" target="_blank">llms.txt</a></div>
    <div class="alert ${auth ? 'info' : 'warn'}" style="margin-bottom:16px">${th(auth ? 'api.auth_on_html' : 'api.auth_off_html')}</div>
    <div class="card-grid">
      <div class="doc"><h2 style="margin-top:0">${esc(t('api.mcp_title'))}</h2>
        <p>${th('api.mcp_desc_html', { url: `${o}/mcp`, n: MCP_TOOLS.length })}</p>
        ${snip('Claude Code', `claude mcp add --transport http lora-tag-studio ${o}/mcp${auth ? ' \\\n  --header "Authorization: Bearer <API_KEY>"' : ''}`)}
        ${snip(t('api.mcp_http_clients'), mcpJson)}
        ${snip(t('api.mcp_claude_desktop'), mcpRemote)}
        <p class="muted">${th('api.openwebui_html', { url: `${o}/mcp` })}</p>
      </div>
      <div class="doc"><h2 style="margin-top:0">${esc(t('api.openapi_title'))}</h2>
        <p>${esc(t('api.openapi_desc'))}</p>
        ${snip(t('api.openapi_spec'), `${o}/openapi.json`)}
        ${snip(t('api.quick_tag'), `curl -X POST ${o}/api/quick-tag/json${hdr} \\\n  -H "Content-Type: application/json" \\\n  -d '{"image_url":"https://…/a.png","profile":"pony_v6","trigger":"mychar"}'`)}
        <p class="muted">${th('api.lang_html')}</p>
      </div>
    </div>
    <div class="doc" style="margin-top:16px"><h2 style="margin-top:0">${esc(t('api.flow_title'))}</h2>
      ${snip(t('api.step1'), `curl -X POST ${o}/api/projects${hdr} -H "Content-Type: application/json" \\\n  -d '{"name":"my-char","profile":"illustrious","lora_type":"character","trigger":"mychar"}'`)}
      ${snip(t('api.step2'), `curl -X POST ${o}/api/projects/<id>/upload${hdr} \\\n  -F "files=@a.png" -F "files=@dataset.zip"`)}
      ${snip(t('api.step3'), `curl -X POST ${o}/api/projects/<id>/tag${hdr} -H "Content-Type: application/json" -d '{"only_untagged":true}'\ncurl ${o}/api/jobs/<job_id>${hdr}`)}
      ${snip(t('api.step4'), `curl ${o}/api/projects/<id>/captions${hdr}\ncurl -X POST ${o}/api/projects/<id>/bulk${hdr} -H "Content-Type: application/json" \\\n  -d '{"action":"remove","tags":["watermark","*username"]}'`)}
      ${snip(t('api.step5'), `curl -OJ "${o}/api/projects/<id>/export?format=civitai"${auth ? ' -H "Authorization: Bearer $API_KEY"' : ''}`)}
    </div>
    <div class="doc" style="margin-top:16px"><h2 style="margin-top:0">${esc(t('api.tools_title'))}</h2>
      <table><tr><th>${esc(t('api.tool'))}</th><th>${esc(t('api.purpose'))}</th></tr>${MCP_TOOLS.map((n) => `<tr><td class="mono">${n.replace(/_/g, '_<wbr>')}</td><td>${esc(t(`api.tools.${n}`))}</td></tr>`).join('')}</table>
    </div></section>`;
  bindCopy($('#view'));
}

/* ================================================================ 啟動 */
function initTheme() {
  const saved = store.get('theme', null);
  const theme = saved || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  document.documentElement.dataset.theme = theme;
  $('#themeBtn').onclick = () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next; store.set('theme', next);
  };
}

(async function main() {
  initTheme();
  try {
    await loadI18n();
    await loadSystem();
  } catch (e) {
    $('#view').innerHTML = `<section class="page"><div class="alert err">${esc(e.unreachable ? e.message : t('common.server_unreachable', { error: e.message }))}</div></section>`;
    return;
  }
  window.addEventListener('hashchange', route);
  route();
  // VLM 還沒就緒（例如 vLLM 正在載入模型）時較頻繁地重新檢查，就緒後改為每分鐘
  const refreshSystem = () => {
    const v = state.system && state.system.vlm;
    const waiting = v && v.backend !== 'none' && !v.available;
    setTimeout(() => api('/system').then((s) => { state.system = s; renderSysStatus(); }).catch(() => {}).finally(refreshSystem), waiting ? 15000 : 60000);
  };
  refreshSystem();
}());
