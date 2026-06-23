from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Load data and Train ML Model
# Namma create panna jobs.csv file-ah open panrom
data = pd.read_csv('jobs.csv')
X = data['description']  # Job description text data
y = data['is_fake']      # 0 (Real) or 1 (Fake) text output

# Text data-va numbers-ah mathi, model-ah train panna pipeline set panrom
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X, y) # Intha line thaan computer-ku fake words-ah kathu kudukum

# 2. Flask App Setup
app = Flask(__name__)

# Website main page open aagum pothu intha function run aagum
@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_text = ""
    
    # User website-la submit button click panna intha step nadakum
    if request.method == 'POST':
        # Textbox-la user input panna description-ah edukrom
        job_description = request.form['description']
        
        # Namma ready panna model-kitta kuduthu prediction kekrom
        prediction = model.predict([job_description])[0]
        
        # Model '1' nu sonna athu Fake, '0' nu sonna Real
        if prediction == 1:
            prediction_text = "⚠️ Alert: This looks like a FAKE Job/Internship!"
        else:
            prediction_text = "✅ Safe: This looks like a REAL Job Opportunity."
            
    # Kadaisila html template ku result-ah anuprom
    return render_template('index.html', result=prediction_text)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)