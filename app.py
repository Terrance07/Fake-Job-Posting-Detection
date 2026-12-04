from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("models/best_ml_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    title = request.form["title"]
    company = request.form["company"]
    description = request.form["description"]
    requirements = request.form["requirements"]
    salary = request.form["salary"]

    text = title + " " + company + " " + description + " " + requirements + " " + salary

    prediction = model.predict([text.lower()])

    if prediction[0] == 1:
        result = "Potentially Fake Job"
    else:
        result = "Likely Real Job"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run()