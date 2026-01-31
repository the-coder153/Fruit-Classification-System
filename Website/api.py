import tensorflow as tf
from keras.models import load_model
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import io

# --- 1. Model Loading: CHANGE 'your_model_name.h5' to your file name ---
MODEL_PATH = 'model.h5' # <-- 👈 EDIT THIS LINE
try:
    MODEL = load_model(MODEL_PATH)
    print(f"Model {MODEL_PATH} loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    MODEL = None

# --- 2. FastAPI Setup ---
app = FastAPI()

# Allow the web app (frontend) to talk to the API (backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 3. Preprocessing Function: EDIT size and class_names ---
def preprocess_image(image_bytes):
    # 1. Open and resize the image
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # 🚨 EDIT THIS SIZE if your model needs a different input (e.g., 299, 299)
    image = image.resize((150, 150)) 
    
    # 2. Convert to NumPy array and Normalize
    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0 # Standard normalization
    
    # 3. Add batch dimension (required for Keras predict)
    processed_image = np.expand_dims(image_array, axis=0)
    
    return processed_image

# 🚨 EDIT THIS LIST with your actual class labels (e.g., ["apple", "banana", "orange"])
CLASS_NAMES = ["freshapples", "freshbanana", "freshoranges", "rottenapples", "rottenbanana", "rottenoranges"] 

# --- 4. Prediction Endpoint ---
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if MODEL is None:
        return {"error": "Model failed to load. Check server console."}, 500

    try:
        image_bytes = await file.read()
        processed_input = preprocess_image(image_bytes)
        
        # Make the prediction
        predictions = MODEL.predict(processed_input).tolist()[0]
        
        # Find the best prediction
        predicted_index = int(np.argmax(predictions))
        predicted_name = CLASS_NAMES[predicted_index]
        
        return {
            "prediction": predicted_name,
            "confidence": predictions[predicted_index]
        }
    except Exception as e:
        return {"error": f"Prediction failed due to processing error: {e}"}

# Run the server with: uvicorn api:app --reload