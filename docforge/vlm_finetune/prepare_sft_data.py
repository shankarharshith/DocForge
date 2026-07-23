import os
import csv
import json

# Configuration
DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
OUTPUT_JSON = os.path.abspath(os.path.join(os.path.dirname(__file__), "vlm_sft_dataset.json"))

def generate_explanation(label, x1, y1, x2, y2):
    # Map label to natural-language descriptions
    if label == "authentic":
        return "This document appears to be authentic. The font alignments, styling, and photo placeholders are consistent across all fields, showing no signs of digital editing, copy-paste, splicing, or retouching."
    elif label == "copy_move":
        return f"This document shows signs of tampering. A copy-move forgery is present near coordinates [{x1}, {y1}, {x2}, {y2}]. Specifically, text elements or serial numbers appear to have been duplicated and pasted elsewhere in the document to replicate layout or values."
    elif label == "spliced":
        return f"This document is compromised. Splicing tampering is identified in the photo/avatar region at coordinates [{x1}, {y1}, {x2}, {y2}]. The face photo has been cropped from an external donor card and pasted onto this template, resulting in boundary artifacts."
    elif label == "font_mismatch":
        return f"This document has been digitally altered. A font mismatch is detected at coordinates [{x1}, {y1}, {x2}, {y2}]. The text characters in this field have been rewritten in an inconsistent typeface or weight, which does not match the rest of the document's design system."
    elif label == "retouched":
        return f"This document shows signs of modification. Localized retouching or smoothing has been applied at coordinates [{x1}, {y1}, {x2}, {y2}]. The text fields in this area are blurred or filtered, likely to obscure or manually rewrite dates or names."
    return "Unknown document status."

def main():
    labels_csv = os.path.join(DATASET_DIR, "labels.csv")
    if not os.path.exists(labels_csv):
        print(f"Error: dataset CSV not found at {labels_csv}. Run generate_tampered.py first.")
        return
        
    sft_data = []
    
    with open(labels_csv, mode="r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = os.path.join("dataset", row["image_path"]) # Relative path from docforge root
            label = row["label"]
            x1, y1, x2, y2 = int(row["bbox_x1"]), int(row["bbox_y1"]), int(row["bbox_x2"]), int(row["bbox_y2"])
            
            explanation = generate_explanation(label, x1, y1, x2, y2)
            
            # Format according to Qwen2-VL / LLAVA SFT style
            conversation = {
                "id": f"identity_{img_path.replace('/', '_').replace('\\', '_')}",
                "image": img_path,
                "conversations": [
                    {
                        "from": "user",
                        "value": "<image>\nExamine this document image. Identify if there are any signs of tampering. If so, specify the location and details of the edit."
                    },
                    {
                        "from": "gpt",
                        "value": explanation
                    }
                ]
            }
            sft_data.append(conversation)
            
    with open(OUTPUT_JSON, "w") as f:
        json.dump(sft_data, f, indent=2)
        
    print(f"Generated {len(sft_data)} VLM SFT data items and saved to {OUTPUT_JSON}.")

if __name__ == "__main__":
    main()
