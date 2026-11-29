# LoRA Tag Studio

**English** | [繁體中文](README.zh-TW.md)

A self-hosted tool that turns a folder of images into a LoRA training dataset. It captions every image automatically (WD14 Danbooru tags plus natural-language descriptions from a vision-language model), lets you review and edit the captions in a web UI, and exports a dataset that Civitai, kohya_ss or Hugging Face can train on directly. It can also send the dataset straight to Civitai's cloud trainer.

- **Captions that match the base model**: SD 1.5 (anime / realistic), SDXL, Pony V6, Illustrious, NoobAI, Animagine, Anima and FLUX.1 each get their own caption format, tag order, rating tags, quality tags and training advice.
- **Two taggers**: WD14 (SmilingWolf v3, ONNX, CPU or GPU) for Danbooru tags, and a VLM (Ollama, JoyCaption, Claude or any OpenAI-compatible endpoint) for natural-language descriptions. JoyCaption's Danbooru mode can also add to or replace the WD14 tags.
- **NSFW support**: WD14 outputs NSFW tags unfiltered, rating tags are converted per base model, there is an explicit-description mode for VLMs, and an optional uncensored JoyCaption service.
- **Web UI**: drag-and-drop folders or zips, gallery filters, a tag editor (drag to reorder, autocomplete), tag statistics, bulk add / remove / replace, trait pruning for character LoRAs, and a blacklist.
- **Frames and white blocks**: finds letterbox / pillarbox bars, borders, game card frames and white masking blocks, so the LoRA does not learn them. Frames can be cropped off in exports and training (with a grid to review the cropped images first); blocks get a keyword to put in the negative prompt.
- **waifu2x upscaling and denoising**: images whose short side is too small are upscaled before training, so the LoRA does not learn blur, and JPEG noise can be removed without changing the size. Originals are kept and can be restored.
- **Character finder**: pick one character out of a pile of images by comparing them with a few reference images (CCIP), then download the picks or import them into a project.
- **Civitai cloud training**: upload images and captions, get a Buzz estimate, start training after you confirm, follow the progress, and download the LoRA of every epoch (Civitai Orchestration API).
- **Local training**: train SD 1.5, SDXL, Illustrious XL, NoobAI-XL and Anima LoRAs on your own GPU with AI Toolkit, with the same settings as Civitai and no Buzz
- **Usable by other LLMs**: a REST API (its OpenAPI spec works as a tool server) and an MCP server (Claude Desktop, Claude Code, Cursor, Open WebUI).
- **Five languages**: the web UI, error messages, tagging guides and exported READMEs are available in English, 繁體中文, 日本語, 한국어 and 简体中文. The UI follows the browser language and can be switched in the top-right corner.

---

## Requirements

- Docker with Docker Compose v2.
- Optional NVIDIA GPU: [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) and driver ≥ 580 (onnxruntime-gpu 1.30 is built for CUDA 13; RTX 50 series is supported).
- Disk space for models, downloaded on first use: WD14 eva02-large about 1.2 GB, Ollama `qwen2.5vl:7b` about 6 GB, JoyCaption about 17 GB.
- JoyCaption needs about 17 GB of VRAM (bf16).

## Quick start

```bash
git clone https://github.com/sss22213/LoRA-Tag-Studio.git
cd LoRA-Tag-Studio
cp .env.example .env          # edit as needed; every variable is described under Configuration
docker compose up -d --build  # CPU only
```

Open <http://localhost:7870>. The WD14 model is downloaded the first time you tag images and kept in the `models` volume.

| Setup | Command |
|---|---|
| CPU, WD14 tags only | `docker compose up -d --build` |
| CPU + Ollama descriptions | `docker compose --profile vlm up -d --build` |
| NVIDIA GPU + Ollama | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile vlm up -d --build` |
| NVIDIA GPU + JoyCaption (NSFW) | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile joycaption up -d --build`, and change the three `VLM_*` lines in `.env` (see [NSFW](#nsfw)) |

> You can also set `COMPOSE_FILE` / `COMPOSE_PROFILES` in `.env`; after that, `docker compose up -d` is enough.

`--profile vlm` starts Ollama and downloads `VLM_MODEL` (default `qwen2.5vl:7b`). To use another model:

```bash
docker compose exec ollama ollama pull qwen2.5vl:32b   # then set VLM_MODEL in .env to the same name
```

### Stopping

```bash
docker compose --profile vlm --profile joycaption down
```

- Include the profiles even if you only started one of them; naming a profile that is not running does no harm. Without them, `down` skips the Ollama / JoyCaption containers and stops with `Network lora-tag-studio_default  Resource is still in use`.
- To stop only one service and keep the rest running: `docker compose --profile joycaption stop joycaption`. Start it again with `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile joycaption up -d joycaption`. To free JoyCaption's VRAM without stopping it, see [Freeing VRAM](#freeing-vram).
- **Do not add `-v`**: it deletes the `models`, `ollama` and `hf-cache` volumes, so WD14, the Ollama model and JoyCaption (about 17 GB) have to be downloaded again. Your projects in `./data` are not affected by `down`.
- If `.env` sets `COMPOSE_PROFILES`, a plain `docker compose down` covers those profiles.

---

## Workflow

1. **Create a project**: pick the target base model, the LoRA type (character / style / concept) and a trigger word. The recommended settings for that base model are applied automatically.
2. **Upload**: drop images, whole folders or zips. A `.txt` file with the same name as an image is imported as its existing caption, so you can edit an old dataset.
   For large datasets, put the folder in `./import/<folder>` and use "More import → Import from a server folder".
3. **Tag**: click "▶ Tag remaining". WD14 produces the tags; in natural / hybrid mode the VLM then writes a description.
4. **Review and fix**
   - Click an image to open the editor: × removes a tag, drag to reorder, Enter adds a tag, ← → moves between images. Changes are saved automatically.
   - "Tag stats" shows tag frequencies across the dataset; remove, replace or blacklist a tag everywhere in one click.
   - Shift / Ctrl + click selects several images for bulk add, remove or re-tag.
   - After changing thresholds or pruning groups, "Apply to existing ▾ → Re-apply threshold + prune + blacklist" rebuilds the tags from the stored WD14 scores without running the model again.
5. **Export**: "⬇ Export dataset" → Civitai zip. On Civitai, open Train a LoRA → Dataset and upload the zip; the captions come with it. The export dialog tells you which base model to choose.
   kohya_ss folder layout (`img/10_trigger class/`) and Hugging Face `metadata.jsonl` are also available.

---

## Captions by base model

| Base model | Caption style | Special tags | Clip skip |
|---|---|---|---|
| SD 1.5 anime | Danbooru tags, ≤ 75 tokens | `nsfw` on NSFW images | 2 |
| SD 1.5 realistic | A short sentence + key tags (`ohwx woman, a photo of …`) | `nsfw` | 1 |
| SDXL / realistic XL | 1–2 natural-language sentences + a few tags | `nsfw` | – |
| Pony V6 XL | Danbooru tags | `source_anime`, `rating_safe/questionable/explicit`; for generation `score_9, score_8_up, …` | 2 |
| Illustrious XL | Danbooru tags: people count → character → series → artist → general | `general/sensitive/nsfw/explicit` (optional) | 2 |
| NoobAI-XL | Same as Illustrious; e621 tags allowed | `general/sensitive/nsfw/explicit` | 2 |
| Animagine XL 3.1 / 4.0 | `1girl, character, series, rating, everything else` | `safe/sensitive/nsfw/explicit` | – |
| Anima (Base / Aesthetic / Turbo) | Danbooru tags (lowercase, spaces; sentences or a mix also work): rating → people count → character → series → @artist → general | `safe/sensitive/nsfw/explicit` first; artist tags need `@` | – |
| FLUX.1 dev | Detailed natural language (2–5 sentences), trigger word as the subject, no shuffling | – | – |

The full guide for each base model (example captions, Civitai training settings, A1111 prompt templates, NSFW notes) is in the web UI under "Tagging guides", or at `GET /api/profiles/<key>/guide.md`.

> **Anima**: stock A1111 cannot run it; generate with ComfyUI or Forge Neo. Train on Anima-Base with sd-scripts (`anima_train_network.py`, export in kohya format) or diffusion-pipe, or choose "Anima" as the base model on Civitai. The sd-scripts example uses `--cache_text_encoder_outputs`, which cannot be combined with `--shuffle_caption`, so captions are not shuffled for this base model.

**LoRA types and pruning**

- **Character**: hair-color and eye-color tags are removed by default so the trigger word learns these fixed traits; clothing, expressions and poses are kept.
- **Style**: style and medium tags (anime coloring, sketch, watercolor…) and character names are removed, so captions only describe the content.
- **Concept**: everything is kept; remove the tags that describe the concept itself by hand.

---

## NSFW

- WD14 outputs Danbooru's NSFW tags without filtering. The rating (general / sensitive / questionable / explicit) is converted to the base model's format, such as `rating_explicit`, `nsfw` or `explicit` (the "Add rating tags" switch).
- For a SFW version, tick the "NSFW tags" prune group (Settings → Prune / blacklist). Censorship tags (`censored`, `mosaic censoring`, `uncensored`) are kept by default so you can control them when generating.
- Natural-language descriptions: tick "Explicit NSFW descriptions" and use an uncensored VLM. The recommended option is `--profile joycaption` (JoyCaption Beta One, 8B, about 17 GB of VRAM in bf16) with these settings in `.env`:
  ```
  VLM_BACKEND=openai
  VLM_BASE_URL=http://joycaption:8000/v1   # compose service name + vLLM port
  VLM_MODEL=joycaption                     # matches --served-model-name
  VLM_API_KEY=EMPTY                        # vLLM does not check the key by default
  ```
  Comment out the three Ollama lines. The first start downloads about 17 GB; JoyCaption is ready when `docker compose --profile joycaption logs -f joycaption` shows `Application startup complete`, and the VLM status in the top-right corner turns available.
  The JoyCaption image is built from `docker/joycaption.Dockerfile`: `vllm/vllm-openai:v0.30.0` with transformers pinned to 5.16.1, because the bundled 5.17 breaks loading Llava models (vllm-project/vllm#58755).
  Claude and most commercial models refuse to describe explicit content; a refused image is marked with an error and keeps its WD14 tags.
- NSFW and explicit thumbnails are blurred by default ("Blur NSFW" in the toolbar).
- Following Civitai's policy, **images that combine minor-coded tags (loli, shota, child…) with sexual content are flagged and excluded from every export**.

## White masking blocks

If you covered other people with white rectangles so that only one person is left, the rectangles are not in the captions, so the LoRA learns them and draws them when you generate. White blocks share the "▣ Frames / blocks" menu in the gallery toolbar with [frames](#frames-bars-borders-and-card-frames-around-the-picture), but detection and keywords stay separate: blocks are mostly in the middle of the picture (covering the people next to the character), so they cannot be cropped and get a keyword (`white rectangle`) instead, while frames sit around the edges and can be cropped off.

- **Detection**: runs automatically on import. For older projects, use "▣ Frames / blocks" → "Detect frames and white blocks" in the gallery toolbar once (frames and blocks are detected together). Images with blocks show ▭ in the top-right corner of their card.
- **One-click keyword**: "Add “white rectangle” to the … images with blocks" in the same menu, or Settings → Tag format / rating → "Add a keyword to images with white blocks". The keyword (default `white rectangle`, editable) is appended to the caption of those images. It is added when the caption is built, so re-tagging does not remove it and turning it off takes effect immediately. After training, put the keyword in the negative prompt to keep the blocks out of your generations.
- **Find and act on them**: after "Show only images with blocks", "Select" and "Delete" in the same menu act on the images with blocks (with no filter, they act on images with a frame or blocks). After selecting, you can add tags or delete them from the bulk bar.
- **Wrong detection**: the "▭ Has white block / No white block" button at the top of the editor overrides the result, and ↺ goes back to the detected value. Re-running detection keeps manual overrides.
- When training on Civitai, the keyword is removed from the sample prompts and added to the sample negative prompt.
- How it works: it looks for almost pure white (RGB ≥ 248) rectangles covering at least 4% of the image; textured white walls and blown-out windows are usually not detected.
- API: `POST /api/projects/{id}/blocks/scan`; MCP: `detect_white_blocks`; settings `block_tag_auto` / `block_tag`.

## Frames (bars, borders and card frames around the picture)

A frame around the picture is learned into the LoRA, and then it shows up when you generate. This covers letterbox bars at the top and bottom, pillarbox bars at the sides, borders of any color (including white), and the thin outline with rounded corners around game card art. A keyword in the caption only ties the frame to that keyword. When most images have a frame (for example a character drawn from game cards), the LoRA still learns the frame as part of the character, and a negative prompt does not fully remove it. Crop the frames off in that case.

- **Detection**: runs automatically on import. Images imported before this feature are checked in the background when you open the project; you can also run "▣ Frames / blocks" → "Detect frames and white blocks" in the gallery toolbar. Images with a frame show ▣ in the top-right corner of their card; hover it to see which sides have a frame and how thick each one is (card frames show "card frame (rounded corners)" instead).
- **What it finds**: frames of any color, on one side, top and bottom, left and right, two adjacent sides (an L shape), or all four sides. It also finds stylized shots where the character overlaps the top or bottom bars, even when most of a bar is covered.
- **Card frames**: the thin outline with rounded corners around game card art is detected too, including cards with transparent rounded corners and cards cropped on one side. Results from an older version of the detection (without card frames or crop areas) are re-checked automatically when you open the project; manual marks are kept.
- **Crop frames off (recommended)**: use "▣ Frames / blocks" → "Crop frames off in exports and training", or turn on the same option in Settings → Tag format / rating.
  - Images are cropped only for zip exports, Civitai uploads and local training (AI Toolkit). Stored images stay unchanged, and you can turn it off at any time. Train the LoRA again after turning it on or off.
  - Bars are cropped to their inner edge, together with a separator line right next to them. Card frames lose the thin line, the white inner border and the rounded corners, so no rounded corner is left. Cards show ▣✂; hover it to see how much is cropped on each side. In the editor, the dashed box is what is kept, and the dimmed area outside it is cropped off.
  - **Review the cropped images**: "▣ Frames / blocks" → "Review the cropped images" shows a grid of the images exports and training will use, with the original size → cropped size (you can preview this before turning cropping on). Click one to open it in the editor as cropped; the button in the top-left corner or the C key switches between the original and the cropped image, and ← → moves to the next one. Mark a wrong crop as "No frame" so it is not cropped, or delete the image; the review grid updates when you close the editor.
  - Cropped images get no frame keyword. Tags that describe the frame are dropped too: `border`, `black border`, `pillarboxed`, `letterboxed`, `rounded corners`, and `card (medium)` for card frames. So are sentences that mention pillarbox or letterbox.
  - When the character overlaps a bar, the part on the bar is cropped off with it.
  - Images marked framed by hand, with no detected frame, are not cropped. They get the keyword when it is on.
- **One-click keyword**: use the same menu, or Settings → Tag format / rating → "Add a keyword to images with a frame". The default keyword is `border`. You can change it, for example to `letterboxed`, and separate several keywords with commas. As with white blocks, the keyword is added when the caption is built, so re-tagging does not remove it. Put the keyword in the negative prompt when you generate. This is enough when only a few images have a frame; when most do, crop the frames off instead.
- **Find, act on, and fix them**: this works the same as for white blocks. After "Show only images with a frame", "Select" and "Delete" act on the images with a frame. When detection is wrong, use "▣ Has frame / No frame" at the top of the editor, and ↺ to go back to the detected value.
- When training on Civitai or locally, the keyword is removed from the sample prompts. With the keyword or cropping on, it is also added to the sample negative prompt. Upscaling or restoring an image does not change the result or the crop area (the crop area is stored as fractions).
- **Not counted as frames**:
  - White bars that are white blocks (covering other people) at the edge: these count as white blocks.
  - 1 px lines without rounded corners: common at the edges of video frames.
  - Walls or doors in the scene: these have gradients or texture, or differ in color between the left and right sides.
- **May be missed**: bars with film grain, and bars that are covered too much. You can mark these manually.
- How it works: on each side it looks for a bar that starts at the edge, has one color, and ends in a straight line. A bar on one side alone must be perfectly flat. Bars in pairs (top and bottom, left and right, or two adjacent sides) must be the same color. For card frames, it looks for a thin line of one color in the outer 1–3 rows on every side, plus rounded corners (the corner outside the line is another color, or transparent).
- How the crop area is found: for bars, it starts at the detected inner edge and keeps going through rows of one color (separator lines, shadows; at most 1.5% more). For card frames, it takes the thin line plus the inner rows of one color, and adds the length of the rounded corner along the diagonal (at most 6% of the short side). Nothing is cropped if less than 25% of the width or height would be left.
- API: `POST /api/projects/{id}/frames/scan` (no body = images not checked yet and older results; `{"force": true}` re-detects all images); MCP: `detect_frames`; settings `frame_crop` / `frame_tag_auto` / `frame_tag`. Each image has `frame` = `{sides: {top|bottom|left|right: thickness 0–1}, colors, card, crop: {side: fraction cropped off}, v, override}` (`null` = not checked yet), plus `has_frame`, `frame_tag_applied`, `frame_cropped` (cropped in exports and training), `frame_stale` (an older result that will be re-checked), `cropped_url` (the cropped image, the same as in exports; add `&size=360` for a WebP thumbnail) and `cropped_size` (the cropped width and height).

## Upscaling and denoising (waifu2x)

Trainers enlarge images whose short side is below the training resolution (about 1024 px for SDXL / Illustrious) with a plain resize. That blurs them, and the LoRA learns the blur. JPEG compression noise is learned too. The "⤢ Upscale / denoise" button in the gallery toolbar fixes both with waifu2x; pick "Upscale low-resolution images" or "Denoise only (keep the size)" at the top of the dialog. The number on the button is how many images are below the upscale threshold; processed images show ⤢2x / ⤢4x or ✧ denoised on their card.

- **Which images**: upscaling picks every image not processed yet whose short side is below 1024 px (you can change the threshold). Denoising picks every JPEG / lossy WebP not processed yet, whatever its size, or with "All images not processed yet (including PNG)" the PNGs too: saving as PNG adds no noise, but a PNG can still carry noise from video compression or an earlier JPEG. To pick images yourself, select them and use the button in the bulk bar, or "Upscale…" in the editor. Images with a short side below 384 px are marked "too small": upscaling cannot bring their detail back, so removing them is usually better.
- **Options**: model `art` (illustrations / anime, recommended), `art_scan` (scans with halftone or paper texture) or `photo`. When upscaling, noise reduction "Auto" uses level 1 for JPEG and lossy WebP and none otherwise, and scale "Auto" uses 2x, or 4x when 2x still stays below the threshold. When only denoising, level 1 suits ordinary JPEGs; levels 2–3 are for clearly blocky images and also smooth away fine lines and textures.
- **Originals are kept**: the result is saved as PNG and the original goes to `data/projects/<id>/originals/`. "Restore original" (editor or bulk bar) or "Restore all originals" (in the dialog) puts it back. Upscaling again always starts from the original, and importing the original again is recognized as a duplicate.
- Tags do not need to be redone (WD14 looks at a 448 px copy anyway). White blocks are re-detected and manual marks are kept; frame results stay the same. The upscaled file has a new content hash, so the next Civitai training uploads the new version.
- **Models**: the waifu2x `swin_unet` ONNX models from [nunif](https://github.com/nagadomi/nunif) (by nagadomi, MIT). On first use, only the models a job needs are read straight out of the release zip (about 17–19 MB each) into the `models` volume. They run on the same onnxruntime as WD14, so no PyTorch or Vulkan is needed.
- **Speed and VRAM**: measured on an RTX 5090, 960×540 → 1920×1080 takes about 0.3 s per image; on CPU it takes about 6–9 s. Each loaded model uses about 0.6–0.8 GB of VRAM, plus about 0.5 GB for CUDA itself, and everything is freed when the job ends. Upscaling and tagging jobs run one after the other, never at the same time.
- API: `POST /api/projects/{id}/upscale` (`"scale": 1` = denoise only), `POST /api/projects/{id}/upscale/restore`; MCP: `upscale_images`, `restore_upscaled_images`.

## SMB servers (NAS / shared folders)

Images on a NAS or a Windows shared folder can be added without going through the browser: "More import → SMB server" in a project, or "Add → SMB server" in the character finder.

- **Connection**: host (IP or name; pasting `\\nas\share` fills in the share too), share name, user name, password, optional domain and port (445). "Test connection" checks the host, the login and the share; a connection is only saved when it works. The password is stored on the server (`data/studio.db`, not encrypted, like the Civitai key in `.env`) and is never shown by the page or the API; leave it empty when editing to keep it.
- **Pick like in a file browser**:
  - Click a folder to open it; images show thumbnails. Thumbnails can be turned off for a plain list, which is faster on a slow network.
  - Tick folders and images to import several at once. Ticks are kept when you change folders or connections, so one import can combine several NAS boxes.
  - Shift selects a range, and "Select all here" ticks everything in the current folder.
  - ⤢ opens a preview; ← → move between images and Space ticks one.
  - With nothing ticked, the current folder is imported.
  - Ticked folders can include their sub folders. Duplicates, such as a folder and an image inside it, are imported once.
  - The import runs as a background job with progress, so large folders do not freeze the page. If one item cannot be read, the others are still imported and the error is listed in the job result.
  - Thumbnails are cached in `data/cache/smb/` and removed when a connection is edited or deleted.
- **Projects** download the images (training and export need local files); same-name `.txt` files become existing captions, also for individually ticked images. **Character searches** only store the SMB paths and read the files when needed (search, previews, downloads), so a large share takes no extra space. Deleting a connection makes those images unreadable; the confirmation shows how many there are.
- The app container must reach the SMB server. Use an IP address if a name such as `nas.local` (mDNS) does not resolve inside Docker. Set `API_KEY` when the app is reachable from other machines.
- Uses [smbprotocol](https://github.com/jborean93/smbprotocol) (MIT); SMB 2 / 3.
- API: `GET/POST /api/smb`, `PATCH/DELETE /api/smb/{id}`, `POST /api/smb/test`, `GET /api/smb/{id}/browse?path=` (sub folders and images with name, size and mtime), `POST /api/smb/import` (`items`: `[{conn_id, path, dir}]`, may span connections; `target`: `project` / `finder`).

## Character finder (CCIP)

"Character finder" in the top bar picks the images of one character out of a pile of images. It is separate from projects and never changes project images.

1. **New search**: choose the CCIP default model (150 MB, about 2 GB of VRAM) or the large model (384 MB, about 3 GB, slightly more accurate).
2. **Reference images of the character**: one works; 3–10 solo images with a clear face, different angles and outfits are steadier. A reference that does not look like the others is marked with "?".
3. **Exclude (optional)**: images of similar-looking characters, for example the same hair color. Images that look more like these do not match.
4. **Images to search**: as many as you like.
5. **Run**, then review the results, sorted by similarity. Matches are selected automatically. The threshold slider starts at the model's published value (0.178 / 0.213); lower is stricter.
6. **Fix mistakes by hand**: ✕ on a card marks a wrong pick as "not the target"; ✓ under "Others" marks an image the model missed as the target (the tag filter below still applies to it). In the preview, ← → browse, X excludes and V marks the target. Manual decisions stay when the threshold changes or on re-runs; ↺ undoes them.
7. **Tag filter (optional)**: "Also generate tags" is on by default and tags the images to search with WD14 during the run. Above the results you can type tags:
   - A match must have a tag, or must not have it when it starts with `-`, e.g. `-multiple girls` drops group shots.
   - "Common" lists the tags found in the results with their counts, character tags first; click a tag to require it, or the − next to it to exclude it.
   - Only the targets are filtered: CCIP matches and images marked ✓. ✕ always excludes. Images removed by tags are listed under "Filtered by tags" with the reason; when WD14 got the tags wrong, ＋ ("Keep despite tags") keeps one anyway.
   - While a filter is set, images without tags cannot be checked, so they do not match and are listed under "No tags yet"; they are checked once tagged. "Matches" therefore means targets that pass the tag filter (plus images kept despite tags).
   - The filter is saved, and downloads and project imports use the filtered result. If tags were not generated, a "Generate tags" button above the results adds them without recomputing features.
8. **Download** the selected images as a zip, or **import them into a new or existing project** (images only, duplicates skipped).

- **Group shots** (the "Group shots" button in the results bar): keeps only the target character in target images that show several people. In anime screenshot sets, a third to a half of the CCIP matches are group shots, and the tag filter usually drops them.
  - **How**: an anime person detector and a head detector find every person and head; each person is compared with the references (CCIP), and the most similar one within the threshold is the target.
  - **Crop the target** (recommended): the target becomes a solo image. The crop avoids other people's bodies and never contains another person's head.
  - **Cover the others with white**: the whole frame stays and the others are covered with white blocks; projects detect the blocks and add the white block keyword (see [White masking blocks](#white-masking-blocks)).
  - **Skipped and left as they are**: heads that overlap, crops whose short side is below the minimum (default 384 px, adjustable; use 512 or more for SDXL-type training), nobody similar enough, or two equally similar people. The "Group shots" tab shows each result or the reason, and the preview switches between the processed image and the original.
  - Skipped images get the tag `people_overlap`, `people_small`, `people_no_target` or `people_ambiguous` for the tag filter. They are listed first in the tag suggestions (as "Group: overlap" and so on), so one click excludes them or shows only them.
  - **Recover missed targets** (option): with several people or a small character, the whole image is often not similar enough to pass the threshold. Non-matching images up to the threshold + a search range (default +0.10) are also checked person by person, and one person within the threshold makes the image a target ("Recovered", tag `people_recovered`). A wider range recovers more but checks more images.
  - Processed images are tagged again with WD14 and the tag filter uses those tags (a crop no longer has `multiple girls`; one that still shows part of someone else usually does, so it stays filtered). Downloads and project imports get the processed image as PNG; originals are not changed.
  - While a mode is on, new target images are processed during the search. On the author's 2,083 target images of one character: 796 cropped, 162 skipped, 1,125 already solo; matches with the tag filter went from 973 to 1,544. About 80 s for 2,000 images from a NAS on an RTX 5090. Recovery with +0.10 checked 1,171 more images in about 2 minutes and found 655 more images of the character; in spot checks almost all were correct.
  - **Models**: [deepghs/anime_person_detection](https://huggingface.co/deepghs/anime_person_detection) (`person_detect_v1.1_m`, 103 MB) and [deepghs/anime_head_detection](https://huggingface.co/deepghs/anime_head_detection) (`head_detect_v2.0_s`, 44 MB), MIT license, downloaded on first use and freed with CCIP.
- **Remove duplicates**: lists groups of nearly identical images and acts only after you confirm. Two places:
  - **In the results** (the button in the results bar, or the ⋯ menu at the top right): only the current matches are compared, and duplicates are excluded (restore them with ↺ in the "Others" tab).
  - **In all images to search** (the button in the "Images to search" header): duplicates are removed from the search. 50,000 images take a few seconds the first time; changing the tolerance afterwards is almost instant.
  - **Tolerance** (1–16): the average difference of the two images shrunk to 32×32 (0–255). Up to 2 = practically identical (size, compression, subtitles); 3–6 = the same shot, even if the mouth or a blink differs; 7–11 = expressions and gestures may differ too; higher may also include camera moves. Across all images, 8 or more can also group different characters on the same background, so keep it lower there (default 4; 6 in the results). A perceptual hash picks the candidates first.
  - **Which image is kept**: one that currently matches first, so a frame of another character never replaces one of yours. Then the highest resolution (PNG first on a tie). Click a thumbnail to keep another one; unticked groups are left alone.
  - Images are only removed from the search; files on SMB, in the server folder or in projects are not deleted. Images that were already searched have fingerprints; the others are read once first (CPU only).

- **Image sources** for references, exclusions and the images to search: images, folders or zip files from your computer (button or drag and drop), an SMB server (referenced, see [SMB servers](#smb-servers-nas--shared-folders)), the server import folder (`./import`, referenced instead of copied), or images of an existing project (hard-linked, so no extra space).
- **Reusing another search's images**: to find another character in the same images, add the images to search with "＋ Add → From another search". Their CCIP features (when both searches use the same model), WD14 tags and duplicate fingerprints come along, so only the references need processing: copying 25,000 images takes about 5 seconds and gives the same matches as the original search. Scores, group-shot results and manual ✓ ✕ depend on the references and are not copied; images already in the search are skipped, and uploaded images are hard-linked, so deleting the other search does not affect this one.
- Features are stored, so changing the threshold is instant, and adding images only processes the new ones. Changing the references or exclusions keeps the features but needs a re-run; switching the model recomputes everything.
- **Accuracy**: tested on the author's anime screenshot datasets, five similar characters from the same series plus one from another series. It identified 99.7% of solo images correctly with only 1–5 references each, and also found about two thirds of the images WD14 could not recognize.
- **Limitations**: CCIP compares whole images. A small character in a crowded frame, several characters in one image, or images mostly covered by white blocks can be missed or confused. Original or very new characters were not tested.
- **Speed and VRAM**: about 35 ms per image on an RTX 5090 (mostly image decoding), about 130 ms on CPU. The model is freed when the job ends; generating tags loads WD14 for the run and frees it again if it was not loaded before. The search shares the job queue with tagging and upscaling, so they never run at the same time. Next to "Run" there is the same VRAM menu as in the top bar, and "Free other models' VRAM first" unloads WD14 and waifu2x and puts JoyCaption to sleep before the search starts.
- **Model**: [deepghs/ccip_onnx](https://huggingface.co/deepghs/ccip_onnx) (OpenRAIL license), downloaded from Hugging Face on first use.
- Files: uploads live in `data/finder/<id>/`. Deleting a search deletes them; files in the server import folder are never touched.
- API: `POST /api/finder`, `POST /api/finder/{id}/upload?role=ref|neg|pool`, `/import-server`, `/import-project`, `/import-finder` (`source_id`: reuse another search's pool), `/run` (`tags: true` also tags the pool), `/manual`, `PATCH /api/finder/{id}` (`tag_filter`), `GET /duplicates?threshold=1–16&scope=all|matches`, `/hash`, `PATCH` with `people_mode` (`off` / `crop` / `mask`), `people_min_side` and `people_recover`, and `POST /people` (group shots), `/download`, `/to-project` (see `/docs`).

## Danbooru tags from a VLM (JoyCaption)

JoyCaption Beta One has a built-in "Danbooru tag list" mode. Settings → "Danbooru tags (WD14 / VLM)" → "Danbooru tags from the VLM":

| Mode | Result |
|---|---|
| Off (default) | WD14 only |
| Supplement | WD14 tags + the VLM's character / series / artist tags |
| Merge | All WD14 tags + all VLM tags |
| VLM only | Only the VLM's tags; WD14 only provides the rating (safe / nsfw…) |

- This adds one VLM call per image, independent of "Enable VLM descriptions". The raw VLM output is stored, so after changing the mode or thresholds, "Apply to existing → Re-apply threshold + prune + blacklist" is enough; the VLM is not called again.
- **VLMs often invent characters and series that do not exist** (in testing, anime screenshots of Chino Kafuu were labeled as several characters that do not exist). When WD14 has recognized a character and the VLM disagrees, the VLM's character and series tags are ignored. "VLM only" mode skips this check.
- Artist tags from the VLM are off by default ("Use artist tags guessed by the VLM"); for Anima the `@` prefix is added automatically.
- VLM tags have no confidence scores, so thresholds only apply to WD14. For anime images WD14 is usually the better source; VLM tags help with new characters or niche concepts WD14 does not know.
- REST `POST /api/quick-tag(/json)` and MCP `quick_tag_image` accept `vlm_tags`; project settings can be changed with `update_project_settings`.

## Claude / Codex (your subscription)

Your logged-in **Claude Code** (`claude`) or **OpenAI Codex** (`codex`) can write the captions or correct existing ones, using your subscription instead of an API key.

- **Tagging**: "✦ AI ▾ → Tag with Claude / Codex…" in the top bar, or "✦ AI tag" in the selection bar. Pick the engine and model, what to generate (tags and caption, tags only, or caption only; the other one is left as it is), where the tags come from (AI only, with WD14 giving just the rating, or AI merged with WD14) and which images. The choice is saved in the project settings ("Natural language (VLM)" → "VLM engine"), so images added later and "▶ Tag remaining" use the same engine. In a test on anime screenshots Claude gave 37–38 tags per image in about 4 s and Codex 27–29 in about 10 s, and both named the character and series correctly. Anything replaced can be restored. About 5–20 s per image (tags and caption together take two calls, `TAG_CONCURRENCY` images at a time), counted against your subscription.
- **Correcting**: "✦ AI ▾ → Correct with Claude / Codex…", or "✦ AI correct" in the selection bar. The model looks at each image with its current tags and caption, removes wrong tags (not visible, contradicting each other, another character such as `sinon` on a Lucia dataset), adds clearly visible missing ones and fixes the caption (for example a leaked "Reference tags: …" list). Choose tags, caption or both, and add your own instructions. The result still goes through the project's prune groups, blacklist, trigger and tag limit, so traits removed on purpose are not added back. Corrected cards show ✦ with the model's note; "✦ AI ▾ → Undo the last AI tagging / correction" restores the previous tags and caption.
- **Setup (Docker)**: log in on the host first (`claude`, `codex`), then add to `.env` (absolute paths) and rebuild the app:
  ```bash
  CLAUDE_CREDS_DIR=/home/<you>/.claude
  CODEX_CREDS_DIR=/home/<you>/.codex
  ```
  The image installs the Claude Code CLI; Codex's executable comes from the mounted `~/.codex`. Both folders are mounted read-write so the login can be refreshed, and the CLIs run as the owner of those folders, so the files stay yours.
- **Models**: the Claude menu offers the aliases `sonnet` (default), `opus`, `haiku` and `fable`, which the CLI maps to the latest models; the menu shows the current ones (Sonnet 5.5, Opus 5.5, Haiku 5.5, Fable 5.2). The Codex menu lists the models your account can use, in Codex's order (models that cannot read images are left out). That list comes from Codex's own cache, which the app refreshes in the background with `codex debug models` (it only fetches the catalog and uses no quota) when it is more than 6 hours old, so new models show up without opening Codex. Set `CLAUDE_MODELS` / `CODEX_MODELS` to choose the list yourself.
- **Safety**: Claude runs with every tool off (`--tools ""`) and `--safe-mode` (no hooks, MCP servers, plugins or CLAUDE.md from your settings); Codex runs with a read-only sandbox, its built-in tools off and `--ignore-user-config`. They only see the image and the prompt.
- Claude and Codex may refuse adult content; refused images are marked as failed. Use JoyCaption for NSFW datasets.
- API: `POST /api/projects/{id}/ai-tag` (`engine`, `model`, `content`, `tag_mode`, `ids`, `only_untagged`), `POST /api/projects/{id}/refine` (`engine`, `model`, `target`, `instructions`, `ids`), `POST /bulk` with `undo_refine`; `GET /api/system` → `cli` shows whether each CLI is installed and logged in, and its models. MCP tools `tag_with_claude_or_codex` and `refine_captions`.

## Freeing VRAM

The "VRAM ▾" button in the top-right corner frees the VRAM held by the local models and loads them back, which helps when the GPU is shared with ComfyUI or other tools.

- **WD14**: "Free WD14's VRAM" unloads the model. The next tagging loads it again automatically (a few seconds), or use "Load WD14" to load it in advance. About 0.5 GB used by CUDA itself stays until the app restarts.
- **JoyCaption**: "Put the VLM to sleep" uses vLLM's sleep mode and frees the VRAM without stopping the container. The next VLM call wakes it automatically, or use "Wake the VLM". Waking fails if other programs have taken the VRAM in the meantime. The menu offers two sleep modes:
  - **Keep in system RAM** (default, vLLM level 1): the weights move to system RAM (about 17–23 GB for JoyCaption) and waking takes a few seconds. vLLM keeps that RAM allocated even after waking, until the container restarts.
  - **Free system RAM too** (level 2): the weights are dropped and reloaded from disk (the Hugging Face cache) when it wakes, which is slower. After switching from the first mode, restart the JoyCaption container once to free the RAM it already took. A sleeping VLM always wakes the way it was put to sleep, also after an app restart.
- **waifu2x**: loaded only while upscaling and freed automatically when the job ends. "Free waifu2x's VRAM" is there in case a job was interrupted.
- Freeing is refused while a tagging or upscaling job is queued or running.
- The bundled `joycaption` service starts vLLM with `--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1`. If your container was created before this, recreate it with `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile joycaption up -d joycaption`. The development endpoints this turns on are only reachable from the app, because the service publishes no port.
- Ollama unloads its model by itself after `OLLAMA_KEEP_ALIVE` (default 10 minutes) and cannot be put to sleep from here.
- The menu also shows the GPU's total VRAM use (all programs) when `nvidia-smi` is available.
- **CCIP** (character finder): loaded only while a search runs and freed automatically.
- API: `GET /api/gpu`, `POST /api/gpu/{release_wd14|load_wd14|sleep_vlm|wake_vlm|release_waifu2x|release_ccip|unload_forge}` (`unload_forge` moves Forge's checkpoint out of VRAM, needs `A1111_URL`), `PATCH /api/gpu` (`vlm_sleep_level`: 1 or 2).

## Civitai cloud training

Train on Civitai's GPUs through the [Orchestration API](https://developer.civitai.com/orchestration/) instead of your own:

1. Create a key at civitai.com → Account settings → API Keys, put it in `CIVITAI_API_KEY` in `.env` and rebuild the app container. The key stays on the server and is never sent to the browser.
2. On the project page, click "☁ Civitai training" and choose a training type. The form shows only the parameters that type supports, pre-filled with its values (what you see is exactly what is sent), and estimates the Buzz price as you type.
3. "Upload and estimate cost" uploads the images as JPEG (each one goes through Civitai's moderation; blocked images are listed) and prices the run with `whatif`. **Nothing is charged.**
4. Only "Start training" submits the run and spends Buzz. The "Training runs" list then shows progress, moderation results, a download link and sample images for every epoch, and a cancel button.

**Progress**: the home page lists running trainings from all projects (and those that finished in the last 24 hours) under "Civitai cloud training"; project cards and the Civitai button on the project page show the percentage, and clicking opens that project's "Training runs" list. It refreshes every 15 seconds:

- Queued: how many jobs are ahead and the expected start time.
- Training: percentage, current phase (loading the base model, training, uploading…), finished and remaining epochs, current and remaining steps, seconds per step, elapsed time, and the estimated time left and finish time.
- Steps and seconds per step come from Civitai's live trace (runs are submitted with `trace: "events"`). Time left ≈ remaining steps × seconds per step; sample generation and uploads between epochs can add a little. Without trace data, the finished epoch count or Civitai's own estimate is used.
- API: `GET /api/civitai/active`; MCP: `list_active_civitai_trainings`. `get_civitai_training` also includes `progress`.

**Training types**: all 26 types that Civitai's AI Toolkit can train from an image dataset.

| Group | Training types |
|---|---|
| Image | SD 1.5, SDXL, Anima, Flux.1 dev / schnell, Flux.2 Klein 4B / 9B, Chroma1-HD, ERNIE-Image, Qwen-Image (latest / 2509), Qwen Image 2.1, Z-Image Turbo / Base, Boogu, HiDream O1, Ideogram 4, Krea 2, Mage-Flow, Ming |
| Video (trainable from images) | LTX-2, LTX-2.3, LTX-2.5, Wan 2.1 / 2.2 (marked as preview by Civitai), MiniMax H3 |

- The default follows the project's base model: SD 1.5 → `sd1`; SDXL / Pony / Illustrious / NoobAI / Animagine → `sdxl`, training on SDXL 1.0, Pony Diffusion V6 XL, Illustrious-XL v0.1, NoobAI-XL eps 1.1 and Animagine XL 4.0 respectively; Anima → `anima` (Anima-Base v1.0); FLUX.1 dev → `flux1-dev`.
- Values and prices come from the [Civitai documentation](https://developer.civitai.com/orchestration/recipes/). Types the documentation does not cover (Anima, Qwen 2.1, Boogu, HiDream O1, Ideogram 4, Krea 2, Mage-Flow, Ming, LTX-2.5, MiniMax H3) use AI Toolkit's generic values; check the estimate for their price.
- Music types (ACE-Step, YuE2) need audio data and are not supported; this tool only handles images.

**Parameters** (from Civitai's `v2-consumers.json` spec; they differ per type):

| Parameter | Types |
|---|---|
| Steps, epochs, learning rate, LR scheduler, optimizer, network dim / alpha, noise offset, flip, shuffle / keep tokens, LoRA to continue from, sample prompts / negative prompt / CFG / LoRA strength | All |
| Batch size | Up to 4 for SD 1.5 / SDXL; 2 for Flux.2 Klein 4B, ERNIE, Z-Image; fixed at 1 for the rest |
| Custom base checkpoint | SD 1.5, SDXL and Anima only (Civitai fixes the base model for the other types) |
| Trigger word | SD 1.5, SDXL, Flux.1, Flux.2 Klein, Chroma, Z-Image (for other types the trigger is written at the start of every caption) |
| Min SNR γ, train text encoder, text encoder LR | SD 1.5 and SDXL only (the documentation says the other types do not train the text encoder) |

- Defaults: cosine LR scheduler; noise offset 0.1 for SDXL, 0 otherwise; Min SNR γ 5; text encoder LR 5e-5; sample LoRA strength 1.0; sample CFG uses Civitai's generation default for the base model (SDXL 7, Flux.1 3.5, Klein 5, Qwen 2.5, Anima 4…). Flux.1 schnell and MiniMax H3 have no published value and are left to Civitai.
- The base checkpoint and the LoRA to continue from accept an AIR, a model version ID, or a civitai.com URL containing `modelVersionId` (resolved with the Site API). The checkpoint's type is checked; a LoRA is checked to really be a LoRA, and for SD / Flux / Klein / Chroma / ERNIE / Qwen / Z-Image / Anima, to belong to the same base model (Wan and LTX use different names on the site and are validated by Civitai's estimate).
- Resolution, repeats, clip skip and other settings of the civitai.com trainer are not part of the API and cannot be set; Civitai picks the training resolution for the base model. Flux.2 Klein edit training (`isEditTraining`) needs paired reference images and is not supported.
- Only the images an export would include are uploaded (minor-coded + sexual images are excluded per Civitai's policy). Captions are identical to the exported `.txt` files; shuffle / keep tokens default to the tagging settings. Civitai accepts at most 1024 characters per caption: longer captions leave out their lowest-scoring WD14 tags until they fit (tags you added yourself go last), and the trigger, description, appended tags and white-block keyword are always kept.

**Uploads and retraining**

- Uploaded images are recognized by their content and remembered for about 25 days, so training again does not upload them again. Captions are sent with every training request, so **editing tags never needs a re-upload**. Images are uploaded again when they change, when "Upload long side" changes, when the API key changes, or automatically when Civitai no longer knows them.
- "Force re-upload of all images" (API / MCP: `force_upload`) re-uploads everything, for example after changing image files outside the app or to have Civitai moderate them again.
- **Retrain with these settings**: every entry in "Training runs" has this button. It fills the form with that run's training parameters, sample prompts and upload settings; your current tags are used, and the queue priority keeps the form's choice. You still estimate and confirm before anything is submitted. In the API / MCP, a run's `request` holds those parameters.

**Queue priority**: "Normal" is what the High Priority switch of the civitai.com trainer sends (the default here); "Low" is the value without that switch, which the API also uses when no priority is given; "High" is only available through the API and its effect depends on the account tier. In our tests the estimated price was the same for all three; the estimate always shows the actual price.

**Cost, cancelling and refunds**

- The estimate may include a Civitai discount; the form then also shows the undiscounted price, and the final charge may settle at that amount (charged when the run is submitted, the rest when it finishes). "Training runs" shows what was actually charged according to Civitai's transactions.
- Cancelling sends `status: canceled`, the same request the civitai.com site uses; training stops and cannot be resumed. Cancelling is asynchronous: Civitai shows "Canceled" only after the training machine stops, which can take a few minutes, and the run shows "Cancelling" until then. Civitai only documents refunds for work that has not started; after cancelling, "Training runs" shows the Buzz actually refunded (it keeps checking for an hour after the run ends).
- Prices follow Civitai's current rates (for example 0.2 Buzz per step + 10 Buzz per epoch for SDXL / SD1, and at least 80% of the default configuration's price). The estimate is the reference.

**Import into A1111 / Forge**: each epoch in the training history has a "→ A1111" button; nothing is imported until you press it.
- Needs the LoRA import API of [Forge Neo Chino](https://github.com/sss22213/sd-webui-forge-neo-chino) (`POST /sdapi/v1/lora/import`) and `A1111_URL` in `.env`. Use `http://host.docker.internal:7860` when Forge runs on the same host; without it the button is hidden.
- Forge downloads the LoRA itself from Civitai's signed URL; it does not pass through this app. The file goes into `A1111_LORA_SUBFOLDER` (default `LoRA-Tag-Studio`) of the Lora folder, named like `kirima_syaro_20261004_3rmo_e10.safetensors` (trigger word, training date and id, epoch).
- The card is filled in too: the trigger word (added after `<lora:…>` when you click the card), the base model type (used by Forge's preset filter), a description (project and epoch), and the first sample image as the preview.
- No Forge restart is needed; press refresh in the Lora tab. When it is done, a ready-to-paste prompt is shown.
- An identical file already in Forge is not downloaded again. A different file with the same name asks before overwriting. Imported epochs are marked "In A1111".
- API: `POST /api/civitai/runs/{id}/a1111` (`epoch`, `overwrite`), and `GET /api/a1111` checks that Forge is reachable; MCP tool `import_lora_to_a1111`.

**API / MCP**: `GET /api/civitai` lists every type's `fields`, `defaults` and `max_batch`; sending a parameter the type does not support returns an error. MCP flow: `get_civitai_training_types` → `prepare_civitai_training` (takes `training_type`, `priority`, `force_upload` and the parameters above) → `get_civitai_preparation` (the estimate) → `submit_civitai_training` only after the user confirms the cost → `get_civitai_training`.

## Local training (AI Toolkit)

Train LoRAs on this machine's GPU: no Buzz, no cloud queue, and the images never leave it. The engine is [AI Toolkit](https://github.com/ostris/ai-toolkit), running as a separate Docker service. Its own web page is not exposed; everything is done on the Training page here.

**Base models**

| Base model | Default | Source |
|---|---|---|
| SD 1.5 | `v1-5-pruned-emaonly.safetensors` | Checkpoint folder, or Hugging Face when it is not there |
| SDXL | `stable-diffusion-xl-base-1.0` | Downloaded from Hugging Face on the first run |
| Illustrious XL | `illustriousXL_v01.safetensors` | Checkpoint folder |
| NoobAI-XL | `noobaiXLNAIXL_earlyAccessVersion.safetensors` | Checkpoint folder |
| Anima | `Anima-Base-v1.0-Diffusers` | Downloaded from Hugging Face on the first run (about 5.7 GB) |

The SD family can use another model of the same family from the checkpoint folder (for example `waiIllustriousSDXL_v170`). The list is sorted out with Forge's `.civitai.info` files, or by file size when a model has none.

**Setup** (NVIDIA GPU, driver 580 or newer): add these lines to `.env` and start with `--profile aitoolkit`:

```
AI_TOOLKIT_AUTH=<make up a password>
AITOOLKIT_BASE_MODELS_DIR=/path/to/forge/models/Stable-diffusion
```

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile aitoolkit up -d --build
```

- The `aitoolkit` container refuses to start without `AI_TOOLKIT_AUTH`. The password is only used between LoRA Tag Studio and AI Toolkit; you never type it.
- The image version is pinned (`ostris/aitoolkit:0.13.41`): the job format changes between versions, so test an upgrade before changing `docker-compose.yml`.
- Files live in `data/aitoolkit/`: `datasets` (snapshots), `output` (LoRAs, samples), `state` (job database), `hf-cache` (downloaded base models). The container runs as root, so deleting them by hand needs sudo; Delete on the Training page works without it.

**How to use it**

1. Training in the top menu → New training project, then pick the dataset: a tag project, or images with same-name `.txt` files in the server import folder. "⚙ Train locally" in a tag project sends it directly.
2. The settings match the Civitai form (steps, epochs, learning rate, optimizer, dim / alpha, samples…), plus training resolutions and caching. One dataset can be trained many times on different base models.
3. Start training: the dataset is copied into a snapshot (later tag edits do not affect a running job), the VRAM LoRA Tag Studio holds is freed (WD14, waifu2x, JoyCaption goes to sleep) and the job joins AI Toolkit's queue. One GPU runs one job at a time.
4. Each run shows progress, time left, the LoRA and samples of every epoch, the loss curve and the log. You can stop it (saved epochs stay), run it again with the same settings, or continue from an earlier epoch.

**Forge**
- "→ A1111" on a run sends the LoRA to Forge (`POST /sdapi/v1/lora/upload`), with the trigger word and base model type, like Civitai runs.
- Forge's VRAM is never freed automatically. Use "Unload Forge's model" in the VRAM menu or on the Training page; it loads again on the next generation.

**Differences from Civitai**
- There is no 1024-character caption limit, so captions are not cut and results can differ slightly.
- Images with minor features and sexual content are still excluded, for server folders too.
- The LoRA format is the same as Civitai's (same key names and shapes).

**API / MCP**: `GET /api/aitoolkit`, `/api/train/projects`, `POST /api/train/projects/{id}/runs`, `GET /api/train/runs/{id}` (`/stop`, `/loss`, `/log`, `/a1111`); MCP tools `get_local_training_info`, `get_training_project_for_tag_project`, `start_local_training`, `get_local_training`, `stop_local_training`.

---

## Using it from other LLMs

The web UI's "API / MCP" page has ready-to-copy settings.

### MCP

Streamable HTTP endpoint: `http://<host>:7870/mcp`

```bash
# Claude Code
claude mcp add --transport http lora-tag-studio http://localhost:7870/mcp
```

```jsonc
// Cursor / VS Code / other clients that support HTTP
{ "mcpServers": { "lora-tag-studio": { "type": "http", "url": "http://localhost:7870/mcp" } } }
```

35 tools:

| Area | Tools |
|---|---|
| Base models and quick tagging | `list_profiles`, `get_tagging_guide`, `quick_tag_image` |
| Projects and import | `list_projects`, `create_project`, `get_project`, `update_project_settings`, `add_images_from_urls`, `list_server_import_folders`, `import_server_folder` |
| Tagging and editing | `start_tagging`, `get_job_status`, `list_captions`, `get_image`, `update_image_caption`, `bulk_edit_tags`, `get_tag_stats`, `detect_white_blocks`, `detect_frames`, `tag_with_claude_or_codex`, `refine_captions` |
| Upscaling | `upscale_images`, `restore_upscaled_images` |
| Export | `export_dataset` |
| Civitai training | `get_civitai_training_types`, `prepare_civitai_training`, `get_civitai_preparation`, `submit_civitai_training`, `get_civitai_training`, `list_active_civitai_trainings`, `import_lora_to_a1111` |
| Local training | `get_local_training_info`, `get_training_project_for_tag_project`, `start_local_training`, `get_local_training`, `stop_local_training` |

### REST / OpenAPI

- Swagger UI at `/docs`, spec at `/openapi.json` (works as an Open WebUI OpenAPI tool server, a GPTs action, etc.).
- A guide written for LLMs: `/llms.txt`.

```bash
# Caption a single image without creating a project
curl -X POST http://localhost:7870/api/quick-tag/json -H "Content-Type: application/json" \
  -d '{"image_url":"https://example.com/a.png","profile":"pony_v6","trigger":"mychar"}'

# Full workflow
curl -X POST http://localhost:7870/api/projects -H "Content-Type: application/json" \
  -d '{"name":"my-char","profile":"illustrious","lora_type":"character","trigger":"mychar"}'
curl -X POST http://localhost:7870/api/projects/<id>/upload -F "files=@dataset.zip"
curl -X POST http://localhost:7870/api/projects/<id>/tag -H "Content-Type: application/json" -d '{"only_untagged":true}'
curl http://localhost:7870/api/jobs/<job_id>
curl -OJ "http://localhost:7870/api/projects/<id>/export?format=civitai"
```

When `API_KEY` is set, every `/api` and `/mcp` request needs `Authorization: Bearer <API_KEY>` (or `X-API-Key`). The web UI asks for the key and keeps it in a cookie.

**Response language**: API messages, base model names and guides use `?lang=`, then the `X-Lang` header, then `Accept-Language`, and fall back to `DEFAULT_LANG` (default `en`). MCP uses `DEFAULT_LANG`; `get_tagging_guide` also takes `language`. Codes: `zh-TW`, `en`, `ja`, `ko`, `zh-CN` (listed by `GET /api/i18n`).

---

## Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `APP_PORT` | `7870` | Published port (avoids A1111's 7860) |
| `API_KEY` | empty | Enables authentication; always set it when the server is reachable from outside |
| `PUBLIC_BASE_URL` | empty | Prefix for download links returned to LLMs, e.g. `http://192.168.1.10:7870` |
| `DEFAULT_LANG` | `en` | Language for API / MCP requests that do not specify one: `zh-TW` / `en` / `ja` / `ko` / `zh-CN` (the web UI follows the browser) |
| `WD14_MODEL` | `SmilingWolf/wd-eva02-large-tagger-v3` | Default WD14 model (can be changed per project) |
| `ORT_DEVICE` | `auto` | `auto` / `cpu` / `cuda` (also used by waifu2x) |
| `WAIFU2X_DIR` | `/models/waifu2x` | Where the waifu2x models are stored |
| `WAIFU2X_MODELS_URL` | nunif release `waifu2x_onnx_models_20250502.zip` | Zip the waifu2x models are read from (needs HTTP range support) |
| `TAG_CONCURRENCY` | `2` | Images processed at the same time (raise it for a remote VLM) |
| `HF_TOKEN` | empty | Optional Hugging Face token for faster downloads |
| `VLM_BACKEND` | `openai` | `openai` (OpenAI-compatible) / `anthropic` / `none` |
| `VLM_BASE_URL` / `VLM_MODEL` / `VLM_API_KEY` | Ollama | OpenAI-compatible endpoint |
| `VLM_TIMEOUT` | `180` | VLM request timeout in seconds |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` / `ANTHROPIC_EFFORT` | –, `claude-opus-5-5`, `low` | Used with `VLM_BACKEND=anthropic`. Server-side refusal fallback is on for Fable 5.2 / 5.1, Opus 5.5 / 5 and Sonnet 5.5; effort is not sent to Haiku 4.5 and older models |
| `CLAUDE_CREDS_DIR` / `CODEX_CREDS_DIR` | – | Host folders of your logged-in Claude Code / Codex (`/home/<you>/.claude`, `/home/<you>/.codex`), see [Claude / Codex](#claude--codex-your-subscription) |
| `CLAUDE_MODELS` / `CODEX_MODELS` / `CLI_EFFORT` | `sonnet,opus,haiku,fable` / from Codex's model list / `low` | Models offered for Claude / Codex and their reasoning effort. The CLI maps the Claude aliases to the latest models (currently Sonnet 5.5, Opus 5.5, Haiku 5.5 and Fable 5.2, shown in the menu); full names such as `claude-opus-5-5` also work. The Codex list depends on your account and is refreshed in the background with `codex debug models` when it is more than 6 hours old |
| `ALLOW_PRIVATE_URLS` | `0` | Allow private network addresses in "Import from URL" (off to prevent SSRF) |
| `MAX_UPLOAD_MB` | `2048` | Largest single uploaded file in MB (a zip counts as one file; any number of files per upload; `0` = no limit) |
| `AITOOLKIT_URL` | `http://aitoolkit:8675` in Docker Compose, empty otherwise | Local training: address of the AI Toolkit service. Without Docker it must be set (for example `http://localhost:8675`), otherwise the Training page always says it is not set up |
| `AI_TOOLKIT_AUTH` | empty | Local training: password between LoRA Tag Studio and AI Toolkit, required with the `aitoolkit` profile |
| `AITOOLKIT_BASE_MODELS_DIR` | `./data/aitoolkit/base-models` | Checkpoint folder for local training (Forge's `models/Stable-diffusion`) |
| `AITOOLKIT_GPU` | `0` | GPU used for local training |
| `CIVITAI_API_KEY` | empty | Key for Civitai cloud training (kept on the server) |
| `A1111_URL` | empty | A1111 / Forge address (needs Forge Neo Chino's LoRA import API), e.g. `http://host.docker.internal:7860`; enables "→ A1111" in the training history |
| `A1111_LORA_SUBFOLDER` | `LoRA-Tag-Studio` | Sub folder of the Lora folder to import into (empty = the Lora folder itself) |
| `A1111_API_AUTH` | empty | `user:password` when Forge runs with `--api-auth` |
| `JOYCAPTION_GPU_UTIL` | `0.7` | Share of VRAM vLLM reserves |
| `JOYCAPTION_VLLM_IMAGE` / `JOYCAPTION_TRANSFORMERS` | `vllm/vllm-openai:v0.30.0` / `5.16.1` | vLLM image and transformers version for JoyCaption; rebuild with `--build` after changing them |

The comments in `.env.example` are in Traditional Chinese; this table covers the same variables.

Data lives in `./data` (SQLite database, images, thumbnails, export zips) and `./import` (read-only folder for server-side imports). Both are excluded from git.

---

## Project structure

```
app/
  main.py            FastAPI entry point, API key check, language negotiation, MCP mount, /llms.txt
  i18n.py            Locale loading, language negotiation, translation
  locales/*.json     Text for each language (server: backend / guides, ui: web UI)  ← translations live here
  api.py             REST API
  mcp_server.py      MCP tools
  profiles.py        Base model defaults, rating mappings, tagging guides  ← add or adjust base models here
  pipeline.py        Tagging pipeline for one image
  jobs.py            Background job queue (tagging, upscaling)
  services.py        Logic shared by the API and MCP
  exporter.py        Civitai / kohya / jsonl export
  civitai.py         Civitai cloud training (Orchestration API)
  aitoolkit.py       Local training (AI Toolkit)
  a1111.py           Import trained LoRAs into A1111 / Forge
  upscale.py         waifu2x upscaling: model download, tiled inference, backup / restore
  finder.py          Character finder: CCIP features, scoring, tag filter, duplicates, image sources, download / import
  people.py          Group shots: person / head detection, picking the target, crop or white blocks
  smb.py             SMB sources: saved connections, browsing and thumbnails, importing ticked folders / images
  storage.py         Uploads, folder / zip import, thumbnails
  db.py              SQLite
  tagging/
    wd14.py          WD14 ONNX inference
    vlm.py           OpenAI-compatible / Claude descriptions
    cli.py           Logged-in Claude Code / Codex CLIs as image describers
    refine.py        Correcting existing tags and captions with Claude / Codex
    postprocess.py   Thresholds, ordering, pruning groups, blacklist, caption assembly
    blocks.py        Detection of white masking blocks
    frames.py        Frame detection (letterbox / pillarbox bars, borders, card frames) and crop areas
web/                 Web UI (plain HTML / CSS / JS, no build step)
docker/
  joycaption.Dockerfile  vLLM image for JoyCaption
scripts/
  check_locales.py   Checks that every locale has the same keys and {placeholders} as en.json
```

## Development

Run without Docker (Python 3.12):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt onnxruntime
DATA_DIR=./data IMPORT_DIR=./import VLM_BACKEND=none uvicorn app.main:app --reload --port 7870
```

**Translations**: edit `app/locales/<code>.json` (missing keys fall back to English). To add a language, add a new JSON file; `_meta.order` sets its position in the menu. Then run `python3 scripts/check_locales.py` (standard library only) and rebuild with `--build`.

---

## Troubleshooting

- **VLM shows as unreachable**: make sure you started with `--profile vlm` and that `docker compose logs ollama-pull` shows the model has finished downloading.
- **VLM returns 404**: the model name does not match `ollama list`.
- **The GPU is not used**: if the top-right corner shows "WD14 · CPU", check that you used `docker-compose.gpu.yml` and rebuilt with `--build`, and that `docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi` works.
- **The GPU worked, then models load on the CPU after a few days**: when the host's systemd reloads its configuration (unattended upgrades and snap refreshes do this), containers that got the GPU through `deploy.resources` lose access to it; models that are already loaded keep working, the next load quietly falls back to the CPU, and `docker exec <container> nvidia-smi` prints `Failed to initialize NVML: Unknown Error`. `docker-compose.gpu.yml` therefore passes the GPU with CDI (`devices: - nvidia.com/gpu=all`), which survives the reload. This needs a CDI spec: NVIDIA Container Toolkit 1.18 or later creates it automatically; with older versions run `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` once. Containers created with the old file need to be recreated (`up -d --force-recreate`).
- **JoyCaption runs out of memory**: lower `JOYCAPTION_GPU_UTIL` or use a smaller VLM; the GPU build of WD14 uses about 1–2 GB. To share the GPU with other tools, put JoyCaption to sleep from the "VRAM ▾" menu when you are not tagging.
- **The VRAM menu says the VLM cannot sleep**: the joycaption container was created without sleep mode; recreate it with `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile joycaption up -d joycaption`.
- **`docker compose down` shows `Network lora-tag-studio_default  Resource is still in use`**: a container from a profile (JoyCaption or Ollama) is still running. Run `docker compose --profile vlm --profile joycaption down` (see [Stopping](#stopping)).
- **JoyCaption fails with `cannot import name 'PixtralRotaryEmbedding'`**: an unpatched `vllm/vllm-openai` image is in use. Check that the joycaption service in `docker-compose.yml` uses `build:` and run `docker compose ... --profile joycaption up -d --build`.
- **The web UI shows key names such as `common.server_unreachable`**: the image has no locale files (`app/locales/*.json`); rebuild with `--build`. `docker compose logs app` lists the loaded languages at startup.
- **Upscaling fails at "Preparing the waifu2x models"**: the app has to reach github.com once to download the models; `docker compose logs app` shows the error.
- **Captions longer than 75 tokens**: CLIP in SD 1.5 / SDXL reads 75 tokens at a time; lower "Max tags" or raise the threshold. kohya can use `--max_token_length=225`.

## Notes

- This project is not affiliated with Civitai. Cloud training spends Buzz from your own Civitai account; check the estimate before you confirm.
- You are responsible for having the rights to the images you train on and for following the content rules of the services you use.
- Models (WD14, waifu2x, CCIP, JoyCaption, Ollama models) are downloaded from their publishers at runtime and are subject to their own licenses.

## License

[MIT](LICENSE)
