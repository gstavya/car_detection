import requests
import math
import os
import json
from transformers import LlavaProcessor, LlavaForConditionalGeneration
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO
import numpy as np

API_KEY = "AIzaSyDT0RoMlJLxVTtissEfkDHt6OzyIc5724g"

# Initialize LLaVA model (using a smaller model for efficiency)
MODEL_ID = "llava-hf/llava-1.5-7b-hf"
processor = None
model = None
yolo_model = None

# COCO class IDs for vehicles: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]

def load_yolo_model():
    """Load YOLO model for car detection"""
    global yolo_model
    if yolo_model is None:
        print("Loading YOLO model...")
        yolo_model = YOLO('yolov8n.pt')  # Using nano model for speed
        print("YOLO model loaded successfully!")
    return yolo_model

def load_llava_model():
    """Load LLaVA model and processor"""
    global processor, model
    if processor is None or model is None:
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

def detect_car_brand_with_llava(car_image):
    """Use LLaVA to detect car brand from a cropped car image"""
    try:
        processor, model = load_llava_model()
        
        # Zoom in 2x on the cropped car image
        original_size = car_image.size
        zoomed_size = (original_size[0] * 2, original_size[1] * 2)
        car_image = car_image.resize(zoomed_size, Image.Resampling.LANCZOS)
        
        # Create prompt to detect car brand (LLaVA format)
        prompt = "USER: <image>\nWhat is the brand of this car? Only respond with the brand name if you are confident you can identify it clearly. If you are not confident or cannot clearly see the brand, respond with 'unknown'. Just the brand name or 'unknown'.\nASSISTANT:"
        
        # Process inputs - pass text and images separately
        inputs = processor(text=prompt, images=car_image, return_tensors="pt", padding=True)
        
        # Move inputs to model device
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            generate_ids = model.generate(**inputs, max_new_tokens=50, do_sample=False)
        
        # Decode response - skip the input prompt tokens
        input_len = inputs['input_ids'].shape[1]
        generate_ids = generate_ids[0][input_len:]
        response = processor.decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        
        response = response.strip()
        response_lower = response.lower()
        
        # Normalize "unknown" responses - check for uncertainty indicators
        if ('unknown' in response_lower or 
            'cannot' in response_lower or 
            'unclear' in response_lower or 
            'not sure' in response_lower or
            'unable' in response_lower or
            'cannot determine' in response_lower):
            return "unknown"
        
        return response
    except Exception as e:
        return f"Error: {str(e)}"

def detect_car_brands(image_path, output_base_name=None):
    """Use YOLO to detect cars, then LLaVA to identify brands"""
    try:
        # Load YOLO model
        yolo = load_yolo_model()
        
        # Load image
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)
        
        # Use YOLO to detect vehicles
        results = yolo(image_np, conf=0.25, verbose=False)
        
        car_brands = []
        saved_car_images = []
        detections = []  # Store bbox and brand for drawing
        
        # Generate base name for saved car images
        if output_base_name is None:
            # Extract base name from image_path (e.g., "streetview_1_5203.jpg" -> "streetview_1_5203")
            base_name = os.path.splitext(os.path.basename(image_path))[0]
        else:
            base_name = output_base_name
        
        # Process each detection
        car_index = 0
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            
            for i, box in enumerate(boxes):
                # Check if it's a vehicle class
                class_id = int(box.cls[0])
                if class_id not in VEHICLE_CLASSES:
                    continue
                
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Crop the car from the image
                car_crop = image.crop((x1, y1, x2, y2))
                
                # Save the cropped car image
                car_image_filename = f"{base_name}_car_{car_index + 1}.jpg"
                car_crop.save(car_image_filename)
                saved_car_images.append(car_image_filename)
                print(f"    💾 Saved car image: {car_image_filename}")
                
                # Use LLaVA to detect brand
                brand = detect_car_brand_with_llava(car_crop)
                car_brands.append(brand)
                
                # Store detection info for drawing
                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "brand": brand
                })
                car_index += 1
        
        # Draw detections on the image
        if len(detections) > 0:
            draw = ImageDraw.Draw(image)
            
            # Try to load a font, fallback to default if not available
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
            except:
                try:
                    font = ImageFont.truetype("arial.ttf", 20)
                except:
                    font = ImageFont.load_default()
            
            # Colors for different elements
            box_color = (0, 255, 0)  # Green boxes
            text_color = (255, 255, 255)  # White text
            text_bg_color = (0, 0, 0)  # Black background for text
            
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                brand = det["brand"]
                
                # Draw bounding box
                draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
                
                # Prepare label text
                label = brand if brand != "unknown" else "Vehicle"
                
                # Get text size for background
                bbox = draw.textbbox((0, 0), label, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                
                # Draw text background
                text_bg = [x1, y1 - text_height - 5, x1 + text_width + 10, y1 - 5]
                draw.rectangle(text_bg, fill=text_bg_color)
                
                # Draw text
                draw.text((x1 + 5, y1 - text_height - 2), label, fill=text_color, font=font)
            
            # Save annotated image
            annotated_filename = f"{base_name}_detections.jpg"
            image.save(annotated_filename)
            print(f"    🎨 Saved annotated image: {annotated_filename}")
        
        if len(car_brands) == 0:
            return {"formatted": "No cars detected", "list": [], "car_images": [], "annotated_image": None}
        
        # Return both formatted string and list
        unique_brands = list(set(car_brands))
        if len(unique_brands) == 1:
            formatted = unique_brands[0]
        else:
            formatted = ", ".join(unique_brands)
        
        annotated_filename = f"{base_name}_detections.jpg" if len(detections) > 0 else None
        return {"formatted": formatted, "list": car_brands, "car_images": saved_car_images, "annotated_image": annotated_filename}
            
    except Exception as e:
        return {"formatted": f"Error analyzing image: {str(e)}", "list": [], "car_images": [], "annotated_image": None}

def get_streetview_pano(lat, lng):
    url = "https://maps.googleapis.com/maps/api/streetview/metadata"
    params = {"location": f"{lat},{lng}", "key": API_KEY}
    r = requests.get(url, params=params).json()

    if r["status"] != "OK":
        return None, None

    pano = r["location"]
    return pano["lat"], pano["lng"]

def compute_heading(cam_lat, cam_lng, target_lat, target_lng):
    cam_lat = math.radians(cam_lat)
    target_lat = math.radians(target_lat)
    d_lng = math.radians(target_lng - cam_lng)

    y = math.sin(d_lng) * math.cos(target_lat)
    x = math.cos(cam_lat) * math.sin(target_lat) - \
        math.sin(cam_lat) * math.cos(target_lat) * math.cos(d_lng)

    heading = (math.degrees(math.atan2(y, x)) + 360) % 360
    return heading

def download_streetview_image(pano_lat, pano_lng, heading, filename):
    url = "https://maps.googleapis.com/maps/api/streetview"
    
    # Try different resolutions in order of preference
    # Google Street View API limits:
    # - Free tier: max 640x640
    # - Premium tier: up to 2048x2048
    sizes_to_try = ["2048x2048", "1280x1280", "1024x1024", "640x640"]
    
    for size in sizes_to_try:
        params = {
            "size": size,
            "location": f"{pano_lat},{pano_lng}",
            "heading": heading,
            "pitch": 0,
            "fov": 80,
            "key": API_KEY
        }
        
        r = requests.get(url, params=params)
        if r.status_code == 200:
            # Check if we got a valid image (not an error image)
            if len(r.content) > 1000:  # Valid images are typically > 1KB
                with open(filename, "wb") as f:
                    f.write(r.content)
                print(f"    Downloaded at {size} resolution")
                return True
    
    return False

def process_house(house_data, index):
    """Process a single house: get street view and detect car brands"""
    # Extract coordinates (GeoJSON format: [lng, lat])
    coords = house_data["geometry"]["coordinates"]
    lng, lat = coords[0], coords[1]
    
    # Extract address info
    props = house_data["properties"]
    house_number = props.get("addr:housenumber", "Unknown")
    street = props.get("addr:street", "Unknown")
    address = f"{house_number} {street}"
    
    print(f"\n[{index}] Processing: {address} ({lat}, {lng})")
    
    # Get street view panorama
    pano_lat, pano_lng = get_streetview_pano(lat, lng)
    if pano_lat is None:
        print(f"  ⚠️  No Street View available")
        return {
            "address": address,
            "coordinates": {"lat": lat, "lng": lng},
            "street_view_available": False,
            "car_brands": None
        }
    
    # Compute heading to point camera at house
    heading = compute_heading(pano_lat, pano_lng, lat, lng)
    
    # Download street view image
    image_filename = f"streetview_{index}_{house_number.replace(' ', '_')}.jpg"
    success = download_streetview_image(pano_lat, pano_lng, heading, image_filename)
    
    if not success:
        print(f"  ⚠️  Failed to download Street View image")
        return {
            "address": address,
            "coordinates": {"lat": lat, "lng": lng},
            "street_view_available": False,
            "car_brands": None
        }
    
    print(f"  ✓ Saved Street View image → {image_filename}")
    
    # Detect cars with YOLO, then identify brands with LLaVA
    print(f"  🔍 Detecting cars with YOLO...")
    # Extract base name for car images (remove .jpg extension)
    base_name = os.path.splitext(image_filename)[0]
    car_brands_result = detect_car_brands(image_filename, output_base_name=base_name)
    car_brands_formatted = car_brands_result["formatted"]
    car_brands_list = car_brands_result["list"]
    car_images = car_brands_result.get("car_images", [])
    annotated_image = car_brands_result.get("annotated_image", None)
    print(f"  🚗 Car brands detected: {car_brands_formatted}")
    
    return {
        "address": address,
        "coordinates": {"lat": lat, "lng": lng},
        "street_view_available": True,
        "image_file": image_filename,
        "car_brands": car_brands_formatted,
        "car_brands_list": car_brands_list,
        "car_images": car_images,
        "annotated_image": annotated_image
    }

def load_geojson(filename):
    """Load GeoJSON file"""
    with open(filename, 'r') as f:
        return json.load(f)

# -----------------------------
# Main execution
# -----------------------------
if __name__ == "__main__":
    geojson_file = "amberwood.geojson"
    
    print(f"Loading GeoJSON file: {geojson_file}")
    geojson_data = load_geojson(geojson_file)
    
    features = geojson_data.get("features", [])
    print(f"Found {len(features)} houses to process\n")
    
    results = []
    
    for i, feature in enumerate(features, 1):
        try:
            result = process_house(feature, i)
            results.append(result)
        except Exception as e:
            print(f"  ❌ Error processing house {i}: {str(e)}")
            results.append({
                "index": i,
                "error": str(e)
            })
    
    # Calculate statistics
    total_cars = 0
    tesla_cars = 0
    
    for result in results:
        if "error" not in result and result.get("street_view_available"):
            car_brands_list = result.get("car_brands_list", [])
            total_cars += len(car_brands_list)
            # Count Tesla cars (case-insensitive)
            for brand in car_brands_list:
                if brand.lower() == "tesla" or "tesla" in brand.lower():
                    tesla_cars += 1
    
    # Calculate Tesla percentage
    tesla_percentage = (tesla_cars / total_cars * 100) if total_cars > 0 else 0
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for i, result in enumerate(results, 1):
        if "error" in result:
            print(f"\n[{i}] Error: {result['error']}")
        else:
            print(f"\n[{i}] {result['address']}")
            if result.get("street_view_available"):
                print(f"    Car brands: {result.get('car_brands', 'N/A')}")
            else:
                print(f"    Street View: Not available")
    
    # Print statistics
    print("\n" + "="*60)
    print("STATISTICS")
    print("="*60)
    print(f"Total cars detected: {total_cars}")
    print(f"Tesla cars: {tesla_cars}")
    print(f"Tesla percentage: {tesla_percentage:.2f}%")
    
    # Save results to JSON
    output_file = "car_detection_results.json"
    results_with_stats = {
        "results": results,
        "statistics": {
            "total_cars": total_cars,
            "tesla_cars": tesla_cars,
            "tesla_percentage": round(tesla_percentage, 2)
        }
    }
    with open(output_file, 'w') as f:
        json.dump(results_with_stats, f, indent=2)
    print(f"\n✓ Results saved to {output_file}")
