from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import numpy as np
import joblib
import os
users = {
    'admin': generate_password_hash('password123'),
    'user1': generate_password_hash('password'),
}

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Required for session management

random_forest_model = joblib.load('Models/cancer_cell_classifier.pkl')


@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and check_password_hash(users[username], password):
            session['username'] = username
            hashed_password = generate_password_hash(password)

            return render_template('index.html', 
                                   username=username, 
                                   hashed_password=hashed_password)
        else:
            return render_template('login.html', error='Invalid credentials')
    return render_template('login.html')


@app.route('/index')
def index():
    if 'username' in session:
        return render_template('index.html', username=session['username'])
    return redirect(url_for('login'))

@app.route('/predict', methods = ['POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    features = [
        int(request.form['Clump']),
        int(request.form['UnifSize']),
        int(request.form['UnifShape']),
        int(request.form['MargAdh']),
        int(request.form['SingEpiSize']),
        int(request.form['BareNuc']),
        int(request.form['BlandChrom']),
        int(request.form['NormNucl']),
        int(request.form['Mit'])

    ]
    features = np.array(features).reshape(1, -1)
    prediction = random_forest_model.predict(features)
    if prediction[0] == 2:
        result = 'Benign'
    else:
        result = 'Malignant'

    return render_template('index.html', result=result)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))
#production

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)