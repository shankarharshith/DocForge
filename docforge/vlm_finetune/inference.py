import os
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
from PIL import Image

# Configuration
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
ADAPTERS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "adapters"))

def run_vlm_inference(image_path, prompt="Examine this document image. Identify if there are any signs of tampering. If so, specify the location and details of the edit."):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return None
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running VLM inference on {device}...")
    
    # Load processor
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    
    # Load base model
    if device == "cuda":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        
    # Load LoRA adapters if they exist
    if os.path.exists(ADAPTERS_PATH) and os.path.exists(os.path.join(ADAPTERS_PATH, "adapter_config.json")):
        print(f"Loading LoRA adapters from {ADAPTERS_PATH}...")
        model = PeftModel.from_pretrained(model, ADAPTERS_PATH)
    else:
        print("LoRA adapters not found. Running zero-shot base VLM model.")
        
    # Load image
    image = Image.open(image_path).convert("RGB")
    
    # Format message
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    # Prepare text prompt
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # Process inputs
    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(device)
    
    # Generate
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=256)
        
    # Trim inputs from generated ids
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    # Decode response
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    
    return output_text

if __name__ == "__main__":
    # Test path
    test_image = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset", "copy_move", "copymove_0000.jpg"))
    if os.path.exists(test_image):
        response = run_vlm_inference(test_image)
        print("\n--- Model Response ---")
        print(response)
    else:
        print(f"Test image not found at {test_image}. Run generate_tampered.py first.")
