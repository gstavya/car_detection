from transformers import LlavaProcessor, LlavaForConditionalGeneration
from PIL import Image
import torch

# Initialize LLaVA model
MODEL_ID = "llava-hf/llava-1.5-7b-hf"

def load_llava_model():
    """Load LLaVA model and processor"""
    print("Loading LLaVA model...")
    processor = LlavaProcessor.from_pretrained(MODEL_ID)
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto"
    )
    print("LLaVA model loaded successfully!")
    return processor, model

def run_llava_inference(image_path, prompt=None):
    """Run LLaVA inference on an image"""
    try:
        # Load model
        processor, model = load_llava_model()
        
        # Load image
        image = Image.open(image_path).convert("RGB")
        print(f"Loaded image: {image_path} (size: {image.size})")
        
        # Default prompt if none provided
        if prompt is None:
            prompt = "USER: <image>\nWhat is the brand of this car? Only respond with the brand name if you are confident you can identify it clearly. If you are not confident or cannot clearly see the brand, respond with 'unknown'. Just the brand name or 'unknown'.\nASSISTANT:"
        
        print("Running inference...")
        
        # Process inputs - pass text and images separately
        inputs = processor(text=prompt, images=image, return_tensors="pt", padding=True)
        
        # Move inputs to model device
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            generate_ids = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        
        # Decode response - skip the input prompt tokens
        input_len = inputs['input_ids'].shape[1]
        generate_ids = generate_ids[0][input_len:]
        response = processor.decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        
        response = response.strip()
        print(f"\nResponse: {response}")
        
        return response
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return None

if __name__ == "__main__":
    image_path = "car5.png"
    
    print("="*60)
    print("LLaVA Inference on car.png")
    print("="*60)
    
    result = run_llava_inference(image_path)
    
    if result:
        print("\n" + "="*60)
        print("Final Result:")
        print(result)
        print("="*60)

