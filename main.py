from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

class Message(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Spam Detection API is running!"}

@app.post("/predict")
def predict(msg: Message):
    text_vec = vectorizer.transform([msg.text])
    prediction = model.predict(text_vec)[0]
    probability = model.predict_proba(text_vec)[0]
    
    result = "SPAM" if prediction == 1 else "HAM"
    confidence = round(float(max(probability)) * 100, 2)
    
    return {
        "message": msg.text,
        "prediction": result,
        "confidence": f"{confidence}%"
    }