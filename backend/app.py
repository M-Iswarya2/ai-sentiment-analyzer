from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline

app = FastAPI()

# Enable CORS so frontend can call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Hugging Face pre-trained sentiment model
# This downloads the model on first run (~70MB)
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)


# Request body model
class InputText(BaseModel):
    text: str

# Welcome route (optional)
@app.get("/")
def home():
    return {"message": "AI Sentiment Analyzer is running!"}

# Prediction route
@app.post("/predict")
def predict_sentiment(input_data: InputText):
    result = sentiment_pipeline(input_data.text)[0]  # Get first result
    label = result["label"].lower()

    # Map labels to fixed values
    if label == "positive":
        sentiment = "positive"
    elif label == "negative":
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return {
        "sentiment": sentiment,
        "score": round(result["score"], 4)  # confidence score
    }
