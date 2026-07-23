import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from inference import model_manager, DATASET_DIR

app = FastAPI(title="DocForge API", description="Document Forgery Detection API")

# Enable CORS for React frontend (runs on port 5173 by default)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the dataset directory to serve static images (samples and heatmaps)
if os.path.exists(DATASET_DIR):
    app.mount("/static/dataset", StaticFiles(directory=DATASET_DIR), name="dataset")
else:
    print(f"Warning: Static dataset directory {DATASET_DIR} not found. Mount skipped.")

@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "pytorch_active": not model_manager.use_simulation,
        "simulation_db_size": len(model_manager.db)
    }

@app.get("/api/sample-images")
def get_sample_images():
    """
    Returns a list of 5 sample images (one of each class) for quick testing in the UI.
    """
    samples = []
    classes = ["authentic", "copy_move", "spliced", "font_mismatch", "retouched"]
    
    for cls in classes:
        cls_dir = os.path.join(DATASET_DIR, cls)
        if not os.path.exists(cls_dir):
            continue
            
        # Get the first image in the directory
        files = [f for f in os.listdir(cls_dir) if f.endswith((".jpg", ".jpeg", ".png"))]
        if files:
            sample_file = files[0]
            # Construct static URL path
            url_path = f"/static/dataset/{cls}/{sample_file}"
            
            # Map clean display names
            display_names = {
                "authentic": "Authentic Document",
                "copy_move": "Copy-Move Forgery",
                "spliced": "Spliced Photo Forgery",
                "font_mismatch": "Font Mismatch Alteration",
                "retouched": "Retouched/Blurred Field"
            }
            
            samples.append({
                "label": cls,
                "name": display_names.get(cls, cls),
                "url": url_path,
                "filename": sample_file
            })
            
    return samples

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
        
    try:
        # Read bytes
        image_bytes = await file.read()
        
        # Analyze
        result = model_manager.analyze_image(image_bytes, filename=file.filename)
        
        # Adjust static urls if a match occurred
        # (This helps the frontend identify if it was a preloaded image)
        if result["mode"] == "simulation_database_match":
            # Find the path matching in db and append it
            # The database match returns results including coordinates, etc.
            pass
            
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
