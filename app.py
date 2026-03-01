from flask import Flask, jsonify, request,render_template
from PIL import Image, ImageDraw, ImageFont
import base64
from io import BytesIO
import os
import glob
import random

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')  # Renders index.html from the templates folder



# Define the route to generate the Kurti image
@app.route('/generate_kurti', methods=['POST'])
def generate_kurti():
    data = request.json
    # 1. Get raw data from frontend
    raw_pattern = data.get('pattern', '').lower()
    raw_neck = data.get('neck', '').lower()
    raw_sleeve = data.get('sleeve', '').lower()

    if not all([raw_pattern, raw_neck, raw_sleeve]):
        return jsonify({'error': 'Missing required fields'}), 400

    # 2. Mapping Layer: Translate frontend names to filename keywords
    # Pattern Mapping
    pattern = raw_pattern
    if 'stripe' in raw_pattern: pattern = 'striped'
    
    # Neck Mapping (Special handling for "Chinese")
    neck = raw_neck
    if 'chinese' in raw_neck: 
        neck = 'chinese'
    elif 'v' in raw_neck: 
        neck = 'vneck'
    elif 'collared' in raw_neck:
        neck = 'collared'

    # Sleeve Mapping
    sleeve = raw_sleeve
    if 'no' in raw_sleeve: sleeve = 'nosleeve'
    elif 'half' in raw_sleeve: sleeve = 'halfsleeve'
    elif 'full' in raw_sleeve: sleeve = 'fullsleeve'

    # Construct filename pattern
    filename_prefix = f"{pattern}_{neck}_{sleeve}"

    # 3. Find all matching images in static/images/
    search_path = os.path.join('static', 'images', f"{filename_prefix}_*.jpg")
    matching_files = glob.glob(search_path)

    if matching_files:
        # 4. Randomly select one image
        selected_file = random.choice(matching_files)
        filename = os.path.basename(selected_file)
        return jsonify({"image_url": f"/static/images/{filename}"})
    else:
        # Fallback if no images found
        return jsonify({"image_url": "/static/images/not_found.jpg", "message": "No images found for this combo"})

# Function to generate image based on selected options
def generate_image(pattern, neck, sleeve):
    # Create a new blank image (e.g., 400x600 pixels)
    img = Image.new('RGB', (400, 600), color='white')
    draw = ImageDraw.Draw(img)

    # Use a simple font for text
    font = ImageFont.load_default()

    # Draw the selected pattern, neck, and sleeve
    pattern_color = {
        'floral': '#ff69b4',
        'geometric': '#4169e1',
        'paisley': '#9370db',
        'stripe': '#20b2aa',
        'solid': '#ff6347',
        'ethnic': '#daa520'
    }.get(pattern, '#000000')

    draw.rectangle([50, 150, 350, 550], fill=pattern_color)
    draw.text((150, 100), f'{pattern} Pattern', fill="black", font=font)
    draw.text((150, 160), f'Neck: {neck}', fill="black", font=font)
    draw.text((150, 180), f'Sleeve: {sleeve}', fill="black", font=font)

    return img

# Convert the image to base64
def image_to_base64(img):
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

if __name__ == '__main__':
    app.run(debug=True)