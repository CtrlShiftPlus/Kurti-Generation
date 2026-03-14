import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image, ImageFilter, ImageEnhance, ImageChops, ImageOps, ImageDraw, ImageFont
import requests
import io
import base64
import random
import numpy as np
from collections import deque
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)

SPRITE_PATH   = "static/images/kurti_sprite - Copy.png"
UPLOAD_FOLDER = "data"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXT = {"png", "jpg", "jpeg", "webp", "bmp"}

# Fixed output canvas sizes — each is visibly distinct
SIZE_DIMENSIONS = {
    "S":   (260,  440),
    "M":   (310,  520),
    "L":   (370,  610),
    "XL":  (440,  710),
    "XXL": (520,  820),
}


# ---------------------------------------------------------------------------
# BFS flood-fill from corners — identifies true background
# ---------------------------------------------------------------------------
def flood_fill_background(rgb_arr, dist_threshold=30):
    h, w     = rgb_arr.shape[:2]
    bg_color = rgb_arr[0, 0].astype(float)
    diff     = rgb_arr.astype(float) - bg_color
    dist_map = np.sqrt(np.sum(diff ** 2, axis=2))

    is_bg = np.zeros((h, w), dtype=bool)
    queue = deque()

    def try_seed(y, x):
        if dist_map[y, x] < dist_threshold and not is_bg[y, x]:
            is_bg[y, x] = True
            queue.append((y, x))

    for x in range(w):
        try_seed(0, x); try_seed(h - 1, x)
    for y in range(h):
        try_seed(y, 0); try_seed(y, w - 1)

    while queue:
        y, x = queue.popleft()
        for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                if dist_map[ny, nx] < dist_threshold and not is_bg[ny, nx]:
                    is_bg[ny, nx] = True
                    queue.append((ny, nx))
    return is_bg


# ---------------------------------------------------------------------------
# Kurti body mask (L, 255=inside) + outline overlay (RGBA black lines)
# ---------------------------------------------------------------------------
def build_kurti_masks(rgb_img):
    arr  = np.array(rgb_img)
    h, w = arr.shape[:2]

    is_bg      = flood_fill_background(arr, dist_threshold=30)
    is_kurti   = ~is_bg
    gray       = arr.mean(axis=2)
    is_outline = (gray < 80) & is_kurti
    is_body    = is_kurti & ~is_outline

    body_arr  = is_body.astype(np.uint8) * 255
    body_mask = Image.fromarray(body_arr, "L")
    body_mask = body_mask.filter(ImageFilter.MaxFilter(3))
    body_mask = body_mask.filter(ImageFilter.GaussianBlur(1))

    out_alpha = is_outline.astype(np.uint8) * 255
    rgba      = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:,:,3] = out_alpha
    outline_overlay = Image.fromarray(rgba, "RGBA")

    return body_mask, outline_overlay


# ---------------------------------------------------------------------------
# Remove light/white background from neck sprite (pixel-level threshold).
# Matches the original working approach.
# ---------------------------------------------------------------------------
def remove_background(img):
    img  = img.convert("RGBA")
    data = img.getdata()
    new_data = []
    for item in data:
        if item[0] > 200 and item[1] > 200 and item[2] > 200:
            new_data.append((255, 255, 255, 0))   # transparent
        else:
            new_data.append(item)
    img.putdata(new_data)
    return img


# ---------------------------------------------------------------------------
# Crop one cell from the 2×3 sprite sheet (RGBA, bg removed for neck cells)
# ---------------------------------------------------------------------------
def crop_from_sprite_rgba(row, col):
    """Returns RGBA cell with white/light background removed."""
    sprite = Image.open(SPRITE_PATH).convert("RGBA")
    sw, sh = sprite.size
    cw, ch = sw // 3, sh // 2
    cell   = sprite.crop((col*cw, row*ch, col*cw+cw, row*ch+ch))
    return remove_background(cell)


def crop_from_sprite_rgb(row, col):
    """Returns plain RGB cell (for kurti body processing)."""
    sprite = Image.open(SPRITE_PATH).convert("RGB")
    sw, sh = sprite.size
    cw, ch = sw // 3, sh // 2
    return sprite.crop((col*cw, row*ch, col*cw+cw, row*ch+ch))


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def trim_transparent(img):
    bbox = img.getbbox()
    return img.crop(bbox) if bbox else img


def fetch_pattern(width, height, query):
    try:
        term = query.replace(" ", ",")
        seed = random.randint(1, 999999)
        url  = f"https://loremflickr.com/{width}/{height}/{term}?random={seed}"
        print("Fetching pattern:", url)
        r = requests.get(url, timeout=6)
        r.raise_for_status()
        if "image" not in r.headers.get("Content-Type", ""):
            raise ValueError("Not an image")
        return Image.open(io.BytesIO(r.content)).convert("RGBA").resize((width, height))
    except Exception as e:
        print("Pattern fetch failed:", e)
        return Image.new("RGBA", (width, height), (200, 180, 255, 255))


def generate_random_solid(width, height):
    r = random.randint(40, 220)
    g = random.randint(40, 220)
    b = random.randint(40, 220)
    return Image.new("RGBA", (width, height), (r, g, b, 255))


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def get_uploaded_pattern(pattern_name, width, height, selected_file=None):
    folder = os.path.join(UPLOAD_FOLDER, pattern_name)
    if not os.path.isdir(folder):
        return None
    # If a specific file was selected by the user, try that first
    if selected_file:
        fpath = os.path.join(folder, secure_filename(selected_file))
        if os.path.isfile(fpath):
            try:
                img = Image.open(fpath).convert("RGBA").resize((width, height))
                print(f"Using selected pattern: {fpath}")
                return img
            except Exception as e:
                print(f"Could not open selected {fpath}: {e}")
    # Fall back to first available file
    for fname in sorted(os.listdir(folder)):
        if allowed_file(fname):
            fpath = os.path.join(folder, fname)
            try:
                img = Image.open(fpath).convert("RGBA").resize((width, height))
                print(f"Using uploaded pattern: {fpath}")
                return img
            except Exception as e:
                print(f"Could not open {fpath}: {e}")
    return None


# ---------------------------------------------------------------------------
# Upload route
# ---------------------------------------------------------------------------
@app.route('/upload_pattern', methods=['POST'])
def upload_pattern():
    pattern_name = request.form.get("pattern_name", "").strip()
    if not pattern_name:
        return jsonify({"error": "pattern_name is required"}), 400
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(f.filename):
        return jsonify({"error": "File type not allowed"}), 400
    folder    = os.path.join(UPLOAD_FOLDER, pattern_name)
    os.makedirs(folder, exist_ok=True)
    filename  = secure_filename(f.filename)
    save_path = os.path.join(folder, filename)
    f.save(save_path)
    print(f"Saved: {save_path}")
    return jsonify({"success": True, "path": save_path})


# ---------------------------------------------------------------------------
# Return saved upload info for all patterns (used on page load)
# ---------------------------------------------------------------------------
@app.route('/get_uploads', methods=['GET'])
def get_uploads():
    """
    Returns a dict: { pattern_name: [ {name, url}, ... ], ... }
    — ALL saved images for every pattern folder.
    """
    result = {}
    if os.path.isdir(UPLOAD_FOLDER):
        for pattern_name in sorted(os.listdir(UPLOAD_FOLDER)):
            folder = os.path.join(UPLOAD_FOLDER, pattern_name)
            if os.path.isdir(folder):
                files = []
                for fname in sorted(os.listdir(folder)):
                    if allowed_file(fname):
                        files.append({
                            "name": fname,
                            "url":  f"/uploaded_image/{pattern_name}/{fname}"
                        })
                if files:
                    result[pattern_name] = files
    return jsonify(result)


# ---------------------------------------------------------------------------
# Serve a saved upload image so the browser can display it
# ---------------------------------------------------------------------------
@app.route('/uploaded_image/<pattern_name>/<filename>')
def serve_upload(pattern_name, filename):
    from flask import send_from_directory
    folder = os.path.join(UPLOAD_FOLDER, pattern_name)
    return send_from_directory(folder, filename)


# ---------------------------------------------------------------------------
# Main generation route
# ---------------------------------------------------------------------------
@app.route('/')
def home():
    return render_template("index.html")


@app.route('/generate_kurti', methods=['POST'])
def generate_kurti():
    if request.is_json:
        data = request.json
    else:
        data = request.form

    pattern      = data.get("pattern")
    neck         = data.get("neck")
    sleeve       = data.get("sleeve")
    size         = data.get("size", "S")
    selected_file = data.get("selected_file")  # optional: specific filename chosen from list

    if not pattern or not neck or not sleeve:
        return jsonify({"error": "Missing required parameters"}), 400

    target_w, target_h = SIZE_DIMENSIONS.get(size, SIZE_DIMENSIONS["S"])

    # ================================================================== #
    # 1. Load sleeve sprite cell → scale to final size immediately
    # ================================================================== #
    sleeve_map = {"nosleeve":(0,0), "halfsleeve":(0,1), "fullsleeve":(0,2)}
    base_rgb   = crop_from_sprite_rgb(*sleeve_map[sleeve])
    base_rgb   = base_rgb.resize((target_w, target_h), Image.LANCZOS)
    W, H       = base_rgb.size

    # ================================================================== #
    # 2. Build kurti body mask + outline overlay (at final size)
    # ================================================================== #
    body_mask, outline_overlay = build_kurti_masks(base_rgb)

    # ================================================================== #
    # 3. Pattern — uploaded > fetched > solid fallback
    # ================================================================== #
    pq_map = {
        "floral":    "floral fabric",
        "geometric": "geometric textile",
        "paisley":   "paisley fabric",
        "stripe":    "striped textile",
        "solid":     "fabric texture",
        "ethnic":    "traditional fabric",
    }
    pattern_img = get_uploaded_pattern(pattern, W, H, selected_file)
    if pattern_img is None:
        pattern_img = generate_random_solid(W, H) if pattern == "solid" \
                      else fetch_pattern(W, H, pq_map.get(pattern, "fabric texture"))
    pattern_img = pattern_img.convert("RGBA").resize((W, H))

    # ================================================================== #
    # 4. Kurti bounding box (from body mask)
    # ================================================================== #
    bbox = body_mask.getbbox() or (0, 0, W, H)
    bleft, btop, bright, bbottom = bbox
    kw       = bright  - bleft
    kh       = bbottom - btop
    center_x = bleft + kw // 2

    # ================================================================== #
    # 5. Load neck sprite (RGBA, bg removed) — original working approach
    # ================================================================== #
    neck_map  = {"vneck":(1,0), "collared":(1,1), "chinese":(1,2)}
    neck_img  = crop_from_sprite_rgba(*neck_map[neck])
    neck_img  = trim_transparent(neck_img)

    # V-neck: remove tiny protruding pixels at very top
    if neck == "vneck":
        trim_px  = int(neck_img.height * 0.06)
        neck_img = neck_img.crop((0, trim_px, neck_img.width, neck_img.height))

    # Convert to greyscale — preserve alpha, push all pixels dark
    orig_alpha = neck_img.split()[3]
    gray = ImageOps.grayscale(neck_img)
    # Boost contrast so faint lines become crisp
    gray = ImageEnhance.Contrast(gray).enhance(3.0)
    # Darken everything: lines (near 0) stay black, light areas also pulled dark
    gray_arr = np.array(gray).astype(float)
    # Force all pixels to near-black (charcoal dark like reference image)
    # Replace every pixel value with a fixed dark charcoal: RGB(30,28,32)
    # Alpha stays from orig_alpha — only opacity is preserved, color goes dark
    dark_val = 28  # charcoal — lower = darker, 0 = pure black
    dark_arr = np.full_like(gray_arr, dark_val)
    dark_channel = Image.fromarray(dark_arr, "L")
    neck_img = Image.merge("RGBA", (dark_channel, dark_channel, dark_channel, orig_alpha))

    # ================================================================== #
    # 6. Scale neck proportionally to final kurti size
    # ================================================================== #
    target_nw  = int(kw * 0.48)
    aspect     = neck_img.height / max(neck_img.width, 1)
    target_nh  = int(target_nw * aspect)
    neck_img   = neck_img.resize((target_nw, target_nh), Image.LANCZOS)

    # After resize: boost contrast to keep edges crisp, brightness low = stay dark
    neck_img = ImageEnhance.Contrast(neck_img).enhance(3.0)
    neck_img = ImageEnhance.Brightness(neck_img).enhance(0.35)

    # V-neck: remove stray interpolated pixels at top after resize
    if neck == "vneck":
        alpha_ch  = neck_img.split()[3]
        nw2, nh2  = alpha_ch.size
        first_row = None
        for y in range(nh2):
            for x in range(nw2):
                if alpha_ch.getpixel((x, y)) > 20:
                    first_row = y
                    break
            if first_row is not None:
                break
        if first_row and first_row > 0:
            neck_img = neck_img.crop((0, first_row, nw2, nh2))

    neck_w, neck_h = neck_img.size
    neck_alpha     = neck_img.split()[3]

    # ================================================================== #
    # 7. Position neck on canvas  (original anchor: 5% down from btop)
    # ================================================================== #
    neck_depth_anchor = btop + int(kh * 0.05)
    x_pos = center_x - neck_w // 2
    y_pos = neck_depth_anchor

    # ================================================================== #
    # 8. Build removal mask  — exact original logic, size-aware
    #
    # For EVERY neck type:
    #   Column-scan neck alpha top-to-bottom → first opaque pixel marks
    #   the neckline curve edge.  Draw a filled line from btop down to
    #   that edge so fabric is erased above the neck overlay curve.
    #
    # For V-NECK additionally:
    #   - `extra_depth`  pushes the cut lower so the V reads deeper
    #   - An extra upper-curve crop + second pass fills the open V gap
    #     that sits between the two wings of the overlay
    # ================================================================== #
    extend_mask = Image.new("L", (W, H), 0)
    draw_e      = ImageDraw.Draw(extend_mask)

    for x in range(neck_w):
        for y in range(neck_h):
            if neck_alpha.getpixel((x, y)) > 25:
                gx = x + x_pos
                gy = y + y_pos

                if neck == "vneck":
                    extra_depth = int(neck_h * 0.08)
                    gy = max(btop, gy - extra_depth)

                draw_e.line([(gx, btop), (gx, gy)], fill=255)
                break   # first opaque hit per column only

    # V-neck: also fill the open gap between the two wings with an upper
    # curve mask (original step — pastes upper 45% of neck alpha at y_pos
    # so the centre of the V is cleanly removed)
    if neck == "vneck":
        upper_curve = neck_alpha.crop(
            (0, 0, neck_w, int(neck_h * 0.45))
        )
        curve_mask = Image.new("L", (W, H), 0)
        curve_mask.paste(upper_curve, (x_pos, y_pos))
        # Merge: take max of both masks so nothing is missed
        em_arr = np.maximum(np.array(extend_mask), np.array(curve_mask))
        extend_mask = Image.fromarray(em_arr, "L")

    removal_mask = extend_mask.filter(ImageFilter.GaussianBlur(2))
    removal_arr  = np.array(removal_mask)

    # ================================================================== #
    # 9. Apply removal to both body mask and outline overlay
    # ================================================================== #
    # Carved body mask — fabric disappears inside the neck opening
    body_arr         = np.array(body_mask).astype(int)
    carved_body      = np.clip(body_arr - removal_arr, 0, 255).astype(np.uint8)
    carved_body_mask = Image.fromarray(carved_body, "L")

    # Erase base-sprite U-neckline outline from outline_overlay so the
    # baked-in U arch doesn't show through the chosen neck overlay.
    # We clear a rectangle covering the entire neck overlay footprint.
    clear_x1 = max(0, x_pos - 6)
    clear_x2 = min(W, x_pos + neck_w + 6)
    clear_y1 = btop
    clear_y2 = min(H, y_pos + neck_h + 4)
    outline_arr = np.array(outline_overlay)
    outline_arr[clear_y1:clear_y2, clear_x1:clear_x2, 3] = 0
    outline_overlay = Image.fromarray(outline_arr, "RGBA")

    # ================================================================== #
    # 10. Composite: pattern → kurti outline → shadow → neck graphic
    # ================================================================== #
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # Layer 1 — pattern clipped to carved body (no fabric in neck opening)
    pat_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pat_layer.paste(pattern_img, (0, 0), mask=carved_body_mask)
    canvas = Image.alpha_composite(canvas, pat_layer)

    # Layer 2 — kurti outline (U-neckline region already blanked)
    canvas = Image.alpha_composite(canvas, outline_overlay)

    # Layer 3 — soft depth shadow just below neck graphic
    shadow_src   = ImageEnhance.Brightness(neck_img).enhance(0.25)
    shadow_src   = shadow_src.filter(ImageFilter.GaussianBlur(6))
    shadow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow_layer.paste(shadow_src, (x_pos, y_pos + 5), mask=shadow_src)
    canvas = Image.alpha_composite(canvas, shadow_layer)

    # Layer 4 — neck graphic on top, fully visible with decorative lines
    neck_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    neck_layer.paste(neck_img, (x_pos, y_pos), mask=neck_img)
    canvas = Image.alpha_composite(canvas, neck_layer)

    # ================================================================== #
    # 11. Size badge
    # ================================================================== #
    draw    = ImageDraw.Draw(canvas)
    badge_r = max(18, int(W * 0.07))
    bx      = W - badge_r - 10
    by      = H - badge_r - 10
    draw.ellipse([bx-badge_r, by-badge_r, bx+badge_r, by+badge_r],
                 fill=(80, 50, 120, 220))
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            size=int(badge_r * 1.0))
    except Exception:
        font = ImageFont.load_default()
    bb = draw.textbbox((0, 0), size, font=font)
    draw.text((bx-(bb[2]-bb[0])//2, by-(bb[3]-bb[1])//2),
              size, fill=(255,255,255,255), font=font)

    # ================================================================== #
    # 12. Encode and return
    # ================================================================== #
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    img_str = base64.b64encode(buf.getvalue()).decode()
    return jsonify({"image_data": img_str, "width": W, "height": H})


if __name__ == "__main__":
    app.run(debug=True)