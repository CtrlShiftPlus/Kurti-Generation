from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image, ImageFilter, ImageEnhance, ImageChops, ImageOps, ImageDraw
import requests
import io
import base64
import random

app = Flask(__name__)
CORS(app)

SPRITE_PATH = "static/images/kurti_sprite - Copy.png"


# Remove white/light background → make transparent
def remove_background(img):
    img = img.convert("RGBA")
    datas = img.getdata()
    new_data = []

    for item in datas:
        if item[0] > 230 and item[1] > 230 and item[2] > 230:
            new_data.append((255, 255, 255, 0))
        else:
            new_data.append(item)

    img.putdata(new_data)
    return img


# Crop sprite (2 rows × 3 columns)
def crop_from_sprite(row, col):
    sprite = Image.open(SPRITE_PATH).convert("RGBA")
    width, height = sprite.size
    cell_width = width // 3
    cell_height = height // 2
    left = col * cell_width
    top = row * cell_height
    right = left + cell_width
    bottom = top + cell_height
    cropped = sprite.crop((left, top, right, bottom))
    return remove_background(cropped)


# Fetch pattern image
def fetch_pattern(width, height, query):
    try:
        search_term = query.replace(" ", ",")
        random_seed = random.randint(1, 999999)
        url = f"https://loremflickr.com/{width}/{height}/{search_term}?random={random_seed}"
        print("Fetching pattern:", url)
        response = requests.get(url, timeout=6)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if "image" not in content_type:
            raise Exception("Response not image")
        img = Image.open(io.BytesIO(response.content)).convert("RGBA")
        img = img.resize((width, height))
        return img
    except Exception as e:
        print("Pattern fetch failed:", e)
        return Image.new("RGBA", (width, height), (200, 180, 255, 255))


# Helper: create feathered mask for blending
def create_feathered_mask(size, feather_radius=10):
    mask = Image.new("L", size, 0)
    from PIL import ImageDraw
    d = ImageDraw.Draw(mask)
    d.rectangle([0, 0, size[0], size[1]], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(feather_radius))
    return mask

def trim_transparent(img):
    bbox = img.getbbox()
    if bbox:
        return img.crop(bbox)
    return img

def generate_random_solid(width, height):
    r = random.randint(40, 220)
    g = random.randint(40, 220)
    b = random.randint(40, 220)
    return Image.new("RGBA", (width, height), (r, g, b, 255))


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/generate_kurti', methods=['POST'])
def generate_kurti():
    data = request.json
    pattern = data.get("pattern")
    neck = data.get("neck")
    sleeve = data.get("sleeve")

    # 1. Sleeve base
    sleeve_map = {
        "nosleeve": (0, 0),
        "halfsleeve": (0, 1),
        "fullsleeve": (0, 2)
    }
    row, col = sleeve_map[sleeve]
    base_img = crop_from_sprite(row, col)

    width, height = base_img.size

    # 2. Pattern fetch
    pattern_query_map = {
        "floral": "floral fabric",
        "geometric": "geometric textile",
        "paisley": "paisley fabric",
        "stripe": "striped textile",
        "solid": "fabric texture",
        "ethnic": "traditional fabric"
    }
    if pattern == "solid":
        pattern_img = generate_random_solid(width, height)
    else:
        query = pattern_query_map.get(pattern, "fabric texture")
        pattern_img = fetch_pattern(width, height, query)

        if pattern_img.mode != 'RGBA':
            pattern_img = pattern_img.convert('RGBA')

    # 3. Create exact outline mask for the sprite
    sprite_mask = base_img.convert("L")
    threshold = 150  # Lower threshold for better outline detection
    outline_mask = sprite_mask.point(lambda p: 255 if p > threshold else 0)

    # Optional: smooth the outline for blending
    outline_mask = outline_mask.filter(ImageFilter.GaussianBlur(1))

    # 4. Confine pattern within the outline
    pattern_resized = pattern_img.resize((width, height))
    pattern_confined = Image.new("RGBA", (width, height))
    pattern_confined.paste(pattern_resized, (0, 0), mask=outline_mask)

    # 5. Overlay pattern within the outline
    final_img = Image.alpha_composite(base_img, pattern_confined)

    from PIL import ImageChops, ImageEnhance

    # --------------------------------------------------
    # 6. GET KURTI BOUNDING BOX
    # --------------------------------------------------
    bbox = base_img.getchannel("A").getbbox()
    if not bbox:
        bbox = (0, 0, width, height)

    left, top, right, bottom = bbox
    kurti_width = right - left
    kurti_height = bottom - top
    center_x = left + kurti_width // 2


    # --------------------------------------------------
    # 7. LOAD + TRIM NECK (REMOVE EMPTY SPACE)
    # --------------------------------------------------
    neck_map = {
        "vneck": (1, 0),
        "collared": (1, 1),
        "chinese": (1, 2)
    }
    n_row, n_col = neck_map[neck]
    neck_img = crop_from_sprite(n_row, n_col)

    neck_img = trim_transparent(neck_img)
    
    # --------------------------------------------------
    # FIX: Remove tiny protruding pixels (V-neck only)
    # --------------------------------------------------
    if neck == "vneck":
        trim_pixels = int(neck_img.height * 0.06)
        neck_img = neck_img.crop(
            (0, trim_pixels, neck_img.width, neck_img.height)
        )

    # Convert to grayscale
    gray = ImageOps.grayscale(neck_img)

    # Make pure black lines
    enhancer = ImageEnhance.Contrast(gray)
    gray = enhancer.enhance(3.0)

    # Threshold to force black lines
    gray = gray.point(lambda p: 0 if p < 120 else 255)

    # Rebuild RGBA using original alpha
    neck_img = Image.merge(
        "RGBA",
        (gray, gray, gray, neck_img.split()[3])
    )

    # --------------------------------------------------
    # 8. SCALE PROPERLY
    # --------------------------------------------------
    target_neck_width = int(kurti_width * 0.48)

    aspect_ratio = neck_img.height / neck_img.width
    target_neck_height = int(target_neck_width * aspect_ratio)

    neck_img = neck_img.resize(
        (target_neck_width, target_neck_height),
        Image.LANCZOS
    )

    # Always define alpha + dimensions for all neck types
    alpha = neck_img.split()[3]
    w, h = alpha.size

    # --------------------------------------------------
    # PRECISE FIX: Remove protruding pixels (after scaling)
    # --------------------------------------------------
    if neck == "vneck":

        first_valid_row = None

        for y in range(h):
            for x in range(w):
                if alpha.getpixel((x, y)) > 20:  # ignore faint interpolation pixels
                    first_valid_row = y
                    break
            if first_valid_row is not None:
                break

        if first_valid_row is not None and first_valid_row > 0:
            neck_img = neck_img.crop((0, first_valid_row, w, h))


    # --------------------------------------------------
    # 9. DARKEN FOR VISIBILITY
    # --------------------------------------------------
    contrast = ImageEnhance.Contrast(neck_img)
    neck_img = contrast.enhance(2.2)

    brightness = ImageEnhance.Brightness(neck_img)
    neck_img = brightness.enhance(0.7)


    # --------------------------------------------------
    # 10. CORRECT VERTICAL ALIGNMENT
    # --------------------------------------------------
    # Instead of using top of kurti, anchor to neckline depth
    neck_depth_anchor = top + int(kurti_height * 0.05)

    x_position = center_x - target_neck_width // 2
    y_position = neck_depth_anchor


    # --------------------------------------------------
    # 11. CARVE CURVED NECK OPENING (NO RECTANGLE)
    # --------------------------------------------------

    # Get neck alpha
    neck_alpha = neck_img.split()[3]

    # Create full-size mask
    neck_full_mask = Image.new("L", (width, height), 0)
    neck_full_mask.paste(neck_alpha, (x_position, y_position))

    # Extract only upper portion of neck curve
    upper_curve = neck_alpha.crop(
        (0, 0, target_neck_width, int(target_neck_height * 0.45))
    )

    curve_mask = Image.new("L", (width, height), 0)
    curve_mask.paste(upper_curve, (x_position, y_position))

    # Now extend that mask upward to the border
    extend_mask = Image.new("L", (width, height), 0)
    draw_extend = ImageDraw.Draw(extend_mask)

    for x in range(w):
        for y in range(h):
            if neck_alpha.getpixel((x, y)) > 25:  # detect earlier
                global_x = x + x_position
                global_y = y + y_position

                # ADD EXTRA DEPTH FOR V-NECK
                if neck == "vneck":
                    extra_depth = int(h * 0.08)   # increase cut depth
                    global_y = max(top, global_y - extra_depth)

                draw_extend.line([(global_x, top), (global_x, global_y)], fill=255)
                break

    # Final removal mask
    removal_mask = extend_mask.filter(ImageFilter.GaussianBlur(2))

    # Remove from base
    base_alpha = base_img.split()[3]
    base_alpha = ImageChops.subtract(base_alpha, removal_mask)
    base_img.putalpha(base_alpha)

    # Remove from pattern
    pattern_mask = outline_mask.copy()
    pattern_mask = ImageChops.subtract(pattern_mask, removal_mask)

    pattern_confined = Image.new("RGBA", (width, height))
    pattern_confined.paste(pattern_resized, (0, 0), mask=pattern_mask)

    final_img = Image.alpha_composite(base_img, pattern_confined)


    # --------------------------------------------------
    # 12. ADD DEPTH SHADOW
    # --------------------------------------------------
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow = ImageEnhance.Brightness(neck_img).enhance(0.25)
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))

    shadow_layer.paste(shadow, (x_position, y_position + 5), mask=shadow)
    final_img = Image.alpha_composite(final_img, shadow_layer)


    # --------------------------------------------------
    # 13. DRAW NECK FINAL (TOP LAYER)
    # --------------------------------------------------
    neck_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    neck_layer.paste(neck_img, (x_position, y_position), mask=neck_img)

    final_img = Image.alpha_composite(final_img, neck_layer)



    # 12. Save as base64
    buffered = io.BytesIO()
    final_img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    return jsonify({"image_data": img_str})


if __name__ == "__main__":
    app.run(debug=True)