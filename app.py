from flask import Flask, request, jsonify, render_template
from diffusers import StableDiffusionPipeline
import torch
import base64
from io import BytesIO

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

# 1. Load with float16 for speed and memory efficiency
print("Loading model...")
pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4", 
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")
print("Model loaded.")

# Mappings updated for higher accuracy
pattern_descriptions = {
    'floral': 'floral print fabric',
    'geometric': 'geometric pattern fabric',
    'paisley': 'paisley print fabric',
    'stripe': 'vertical stripes fabric',
    'solid': 'solid color plain fabric',
    'ethnic': 'ethnic traditional embroidery'
}

# 2. Stronger sleeve descriptions to override the AI's bias
sleeve_descriptions = {
    'no_sleeve': 'sleeveless, no sleeves, arms exposed, tank top style',
    'half_sleeve': 'short sleeves, half sleeves, mid-arm length sleeves',
    'full_sleeve': 'long sleeves, full length sleeves'
}

neck_descriptions = {
    'v_neck': 'V-neckline',
    'collared': 'shirt collar',
    'chinese_collar': 'mandarin chinese collar'
}

def create_prompt(pattern, sleeve, neck):
    p_desc = pattern_descriptions.get(pattern, '')
    s_desc = sleeve_descriptions.get(sleeve, '')
    n_desc = neck_descriptions.get(neck, '')
    
    # We focus on "Flat lay" and "folded" to keep humans out of the image
    return (f"A professional e-commerce flat lay photography of a kurti garment, "
            f"laid flat on a white background, {s_desc}, {p_desc}, {n_desc}, "
            f"no people, product shot, high resolution.")

@app.route('/generate-kurti', methods=['POST'])
def generate_kurti():
    data = request.json
    sleeve_key = data.get('sleeve')
    prompt = create_prompt(data.get('pattern'), sleeve_key, data.get('neck'))
    
    # 3. Create a dynamic negative prompt to block long sleeves when not wanted
    neg_prompt = "person, face, skin, model, body, neck, head, blurry, messy, mannequin"
    if sleeve_key in ['no_sleeve', 'half_sleeve']:
        neg_prompt += ", long sleeves, full sleeves, wrist length sleeves"

    try:
        with torch.inference_mode():
            # 4. Use guidance_scale=12 to force the AI to listen to the sleeve choice
            image = pipe(
                prompt=prompt, 
                negative_prompt=neg_prompt,
                num_inference_steps=25,
                guidance_scale=12.0 
            ).images[0]
            
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return jsonify({'image_base64': img_str, 'prompt': prompt})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000)
