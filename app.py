from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained pipeline
model = joblib.load("sentiment_pipeline.pkl")

# Emoji + color mapping
SENTIMENT_STYLE = {
    "anger": {"emoji": "😡", "color": "text-red-600"},
    "fear": {"emoji": "😨", "color": "text-purple-600"},
    "joy": {"emoji": "😄", "color": "text-yellow-500"},
    "neutral": {"emoji": "😐", "color": "text-gray-600"},
    "sadness": {"emoji": "😢", "color": "text-blue-600"},
}

# Your label mapping (adjust if needed)
LABELS = ["anger", "fear", "joy", "neutral", "sadness"]

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    text = ""

    if request.method == "POST":
        text = request.form["text"]

        pred = model.predict([text])[0]
        sentiment = LABELS[pred]

        style = SENTIMENT_STYLE[sentiment]

        result = {
            "sentiment": sentiment.capitalize(),
            "emoji": style["emoji"],
            "color": style["color"]
        }

    return render_template("index.html", result=result, text=text)


if __name__ == "__main__":
    app.run(debug=True)
