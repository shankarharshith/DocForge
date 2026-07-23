import os
import random
import csv
import math
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

# Configuration
DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
NUM_BASE_TEMPLATES = 100
IMAGES_PER_CLASS = 150  # 150 authentic, 150 copy_move, 150 spliced, 150 font_mismatch, 150 retouched

# Seed for reproducibility
random.seed(42)

# Ensure folders exist
for folder in ["authentic", "copy_move", "spliced", "font_mismatch", "retouched"]:
    os.makedirs(os.path.join(DATASET_DIR, folder), exist_ok=True)

# Try loading standard Windows fonts, fallback to default if not available
def get_font(font_name="arial.ttf", size=18):
    # Try common Windows/Linux system paths or relative
    sys_fonts = [
        font_name,
        f"C:\\Windows\\Fonts\\{font_name}",
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        f"/usr/share/fonts/TTF/{font_name}"
    ]
    for path in sys_fonts:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()

# Synthesize a clean card background and template info
def generate_base_card(card_id):
    # Create card base (600x400)
    img = Image.new("RGB", (600, 400), color=(240, 244, 248))
    draw = ImageDraw.Draw(img)
    
    # Draw a header bar
    header_colors = [
        (44, 62, 80),   # Navy
        (26, 188, 156), # Teal
        (41, 128, 185), # Blue
        (39, 174, 96),  # Green
        (142, 68, 173)  # Purple
    ]
    header_color = header_colors[card_id % len(header_colors)]
    draw.rectangle([0, 0, 600, 60], fill=header_color)
    
    # Draw header text
    font_header = get_font("arialbd.ttf", 22)
    draw.text((20, 15), "IDENTITY CARD", font=font_header, fill=(255, 255, 255))
    draw.text((450, 20), f"STATE: ST-{card_id:02d}", font=get_font("arial.ttf", 16), fill=(255, 255, 255))
    
    # Card Border
    draw.rectangle([0, 0, 599, 399], outline=(180, 180, 180), width=3)
    
    # Generate random fields
    first_names = ["James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", "William", "Elizabeth", "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah", "Charles", "Karen"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin"]
    
    first_name = random.choice(first_names)
    last_name = random.choice(last_names)
    dob = f"{random.randint(1960, 2005)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"
    dl_number = f"DL-{random.randint(10000000, 99999999)}"
    expiry = f"{random.randint(2027, 2038)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"
    
    # Draw text fields
    font_label = get_font("arial.ttf", 14)
    font_value = get_font("arialbd.ttf", 16)
    
    fields = [
        ("LAST NAME", last_name, 100),
        ("FIRST NAME", first_name, 150),
        ("DOB", dob, 200),
        ("ID NUMBER", dl_number, 250),
        ("EXPIRY", expiry, 300)
    ]
    
    field_coords = {} # To keep track of field positions for text tampering
    
    for label, val, y_pos in fields:
        draw.text((220, y_pos), label, font=font_label, fill=(100, 110, 120))
        draw.text((220, y_pos + 18), val, font=font_value, fill=(30, 30, 30))
        
        # Approximate bounding box for the value text (x1, y1, x2, y2)
        val_len = len(val) * 10
        field_coords[label] = (220, y_pos + 16, 220 + val_len, y_pos + 36)
        
    # Draw photo placeholder (avatar)
    # Background box for photo
    photo_box = [30, 90, 180, 290]
    draw.rectangle(photo_box, fill=(220, 225, 230), outline=(150, 150, 150), width=2)
    
    # Stylized Avatar: Head and body
    body_color = (random.randint(50, 180), random.randint(50, 180), random.randint(50, 180))
    # Draw shoulders
    draw.chord([40, 190, 170, 310], 180, 360, fill=body_color)
    # Draw head
    head_color = (244, 200, 160) # flesh tone
    draw.ellipse([75, 120, 135, 180], fill=head_color)
    # Draw hair or accessories to make it unique
    hair_color = random.choice([(40, 30, 20), (180, 120, 40), (100, 60, 20)])
    draw.chord([75, 115, 135, 145], 180, 360, fill=hair_color)
    
    # Signature line
    draw.line([30, 350, 180, 350], fill=(120, 120, 120), width=1)
    draw.text((30, 355), "SIGNATURE", font=get_font("arial.ttf", 10), fill=(150, 150, 150))
    # Simulated signature scribble
    sig_points = [(35 + i*15, 345 + int(math.sin(i) * 5) + random.randint(-2, 2)) for i in range(10)]
    for i in range(len(sig_points)-1):
        draw.line([sig_points[i], sig_points[i+1]], fill=(20, 50, 150), width=2)
        
    return img, field_coords, photo_box

# Tamper 1: Copy-Move
# Copies a part of the ID number or date and pastes it onto another location (e.g. duplicating it)
def apply_copy_move(img, field_coords):
    modified = img.copy()
    
    # Target: ID NUMBER field value
    x1, y1, x2, y2 = field_coords["ID NUMBER"]
    # Crop the ID text
    crop_width = x2 - x1
    crop_height = y2 - y1
    cropped = modified.crop((x1, y1, x2, y2))
    
    # Paste it somewhere else (e.g., above or below, or in a blank space to simulate a watermark/shadow mismatch, or over another text field)
    # Let's paste it below the expiry date or over the EXPIRY field
    px, py, px_end, py_end = field_coords["EXPIRY"]
    dest_y = py + 25
    dest_x = px
    
    modified.paste(cropped, (dest_x, dest_y))
    
    # Bounding box is where the copied content was pasted
    bbox = [dest_x, dest_y, dest_x + crop_width, dest_y + crop_height]
    return modified, bbox

# Tamper 2: Splicing
# Cuts a photo from another card (donor) and pastes it into this card's photo box
def apply_splicing(img, photo_box, donor_img):
    modified = img.copy()
    
    # Crop photo box from donor
    x1, y1, x2, y2 = photo_box
    # Shrink the box slightly to avoid cutting outline
    crop_box = (x1 + 3, y1 + 3, x2 - 3, y2 - 3)
    donor_photo = donor_img.crop(crop_box)
    
    # Paste onto modified
    modified.paste(donor_photo, (x1 + 3, y1 + 3))
    
    return modified, list(photo_box)

# Tamper 3: Font Mismatch
# Erases a text field and redraws it in a very different/mismatched font (e.g., Courier New or Georgia)
def apply_font_mismatch(img, field_coords):
    modified = img.copy()
    draw = ImageDraw.Draw(modified)
    
    # Choose a field to modify (e.g. DOB or EXPIRY)
    field_to_modify = "DOB"
    x1, y1, x2, y2 = field_coords[field_to_modify]
    
    # Cover the original text with the background color
    # Background color is (240, 244, 248)
    draw.rectangle([x1, y1, x2, y2], fill=(240, 244, 248))
    
    # Generate new value
    new_dob = f"{random.randint(1960, 2005)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"
    
    # Use Courier New bold font to make the mismatch highly obvious
    mismatched_font = get_font("courbd.ttf", 17)
    
    # Draw new text
    draw.text((x1, y1), new_dob, font=mismatched_font, fill=(30, 30, 30))
    
    bbox = [x1, y1, x2, y2]
    return modified, bbox

# Tamper 4: Retouch
# Localized blur and brightness shift on a field
def apply_retouch(img, field_coords):
    modified = img.copy()
    
    # Choose a field (e.g. LAST NAME or FIRST NAME)
    field_to_modify = "LAST NAME"
    x1, y1, x2, y2 = field_coords[field_to_modify]
    
    # Crop the region
    region = modified.crop((x1 - 5, y1 - 5, x2 + 5, y2 + 5))
    
    # Apply heavy blur
    blurred_region = region.filter(ImageFilter.GaussianBlur(radius=3.0))
    
    # Apply brightness shift (darken or brighten) using ImageEnhance
    enhancer = ImageEnhance.Brightness(blurred_region)
    retouched_region = enhancer.enhance(0.85) # darken slightly
    
    modified.paste(retouched_region, (x1 - 5, y1 - 5))
    
    bbox = [x1 - 5, y1 - 5, x2 + 5, y2 + 5]
    return modified, bbox

def main():
    print("Generating base templates...")
    templates = []
    for i in range(NUM_BASE_TEMPLATES):
        card, coords, photo_box = generate_base_card(i)
        templates.append((card, coords, photo_box))
        
    labels = []
    
    print("Generating dataset images...")
    
    # Class 0: Authentic
    for i in range(IMAGES_PER_CLASS):
        # Pick a random template card
        card, coords, photo_box = random.choice(templates)
        card_copy = card.copy()
        
        # Save authentic
        filename = f"auth_{i:04d}.jpg"
        save_path = os.path.join(DATASET_DIR, "authentic", filename)
        card_copy.save(save_path, "JPEG", quality=random.randint(85, 95))
        
        labels.append({
            "image_path": f"authentic/{filename}",
            "label": "authentic",
            "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 0, "bbox_y2": 0
        })

    # Class 1: Copy-Move
    for i in range(IMAGES_PER_CLASS):
        card, coords, photo_box = random.choice(templates)
        tampered_img, bbox = apply_copy_move(card, coords)
        
        filename = f"copymove_{i:04d}.jpg"
        save_path = os.path.join(DATASET_DIR, "copy_move", filename)
        tampered_img.save(save_path, "JPEG", quality=random.randint(85, 95))
        
        labels.append({
            "image_path": f"copy_move/{filename}",
            "label": "copy_move",
            "bbox_x1": bbox[0], "bbox_y1": bbox[1], "bbox_x2": bbox[2], "bbox_y2": bbox[3]
        })

    # Class 2: Spliced
    for i in range(IMAGES_PER_CLASS):
        card, coords, photo_box = random.choice(templates)
        # Select a different card as donor
        donor_card, _, _ = random.choice(templates)
        while donor_card == card:
            donor_card, _, _ = random.choice(templates)
            
        tampered_img, bbox = apply_splicing(card, photo_box, donor_card)
        
        filename = f"spliced_{i:04d}.jpg"
        save_path = os.path.join(DATASET_DIR, "spliced", filename)
        tampered_img.save(save_path, "JPEG", quality=random.randint(85, 95))
        
        labels.append({
            "image_path": f"spliced/{filename}",
            "label": "spliced",
            "bbox_x1": bbox[0], "bbox_y1": bbox[1], "bbox_x2": bbox[2], "bbox_y2": bbox[3]
        })

    # Class 3: Font Mismatch
    for i in range(IMAGES_PER_CLASS):
        card, coords, photo_box = random.choice(templates)
        tampered_img, bbox = apply_font_mismatch(card, coords)
        
        filename = f"fontmismatch_{i:04d}.jpg"
        save_path = os.path.join(DATASET_DIR, "font_mismatch", filename)
        tampered_img.save(save_path, "JPEG", quality=random.randint(85, 95))
        
        labels.append({
            "image_path": f"font_mismatch/{filename}",
            "label": "font_mismatch",
            "bbox_x1": bbox[0], "bbox_y1": bbox[1], "bbox_x2": bbox[2], "bbox_y2": bbox[3]
        })

    # Class 4: Retouched (Unseen Held-out class)
    for i in range(IMAGES_PER_CLASS):
        card, coords, photo_box = random.choice(templates)
        tampered_img, bbox = apply_retouch(card, coords)
        
        filename = f"retouched_{i:04d}.jpg"
        save_path = os.path.join(DATASET_DIR, "retouched", filename)
        tampered_img.save(save_path, "JPEG", quality=random.randint(85, 95))
        
        labels.append({
            "image_path": f"retouched/{filename}",
            "label": "retouched",
            "bbox_x1": bbox[0], "bbox_y1": bbox[1], "bbox_x2": bbox[2], "bbox_y2": bbox[3]
        })

    # Write labels to labels.csv
    csv_file = os.path.join(DATASET_DIR, "labels.csv")
    with open(csv_file, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
        writer.writeheader()
        writer.writerows(labels)
        
    print(f"Generated {len(labels)} total images.")
    print(f"Metadata saved to {csv_file}.")

    # Split into train/val/test
    # Hold out "retouched" class from train and val!
    # Train: 70% of auth, copy_move, spliced, font_mismatch
    # Val: 15% of auth, copy_move, spliced, font_mismatch
    # Test: 15% of auth, copy_move, spliced, font_mismatch AND 100% of retouched!
    
    train_list = []
    val_list = []
    test_list = []
    
    classes_to_split = ["authentic", "copy_move", "spliced", "font_mismatch"]
    
    for cls in classes_to_split:
        cls_labels = [l for l in labels if l["label"] == cls]
        random.shuffle(cls_labels)
        
        n = len(cls_labels)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        
        train_list.extend(cls_labels[:n_train])
        val_list.extend(cls_labels[n_train:n_train + n_val])
        test_list.extend(cls_labels[n_train + n_val:])
        
    # Add ALL retouched images to the test list for generalization testing
    retouched_labels = [l for l in labels if l["label"] == "retouched"]
    test_list.extend(retouched_labels)
    
    # Write split CSV files
    def write_split(split_name, items):
        split_path = os.path.join(DATASET_DIR, f"{split_name}.csv")
        with open(split_path, mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "label", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
            writer.writeheader()
            writer.writerows(items)
        print(f"Split '{split_name}' written with {len(items)} items.")
        
    write_split("train", train_list)
    write_split("val", val_list)
    write_split("test", test_list)
    
    print("Dataset generation complete!")

if __name__ == "__main__":
    main()
