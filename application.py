from flask import Flask, render_template, request
import csv, io, base64, os
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# MUST be named application
application = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
application.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@application.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return render_template('index.html', error_msg='No selected file.', step=1)
            try:
                filepath = os.path.join(application.config['UPLOAD_FOLDER'], 'data.csv')
                file.save(filepath)
                with open(filepath, 'r', encoding='utf-8') as f:
                    csv_reader = csv.reader(f)
                    headers = next(csv_reader, None)
                    data_preview = [row for i, row in enumerate(csv_reader) if i < 10]
                return render_template('index.html', headers=headers, data_preview=data_preview, step=2)
            except Exception as e:
                return render_template('index.html', error_msg=f"Error: {e}", step=1)
        
        elif 'x_var' in request.form and 'y_var' in request.form:
            x_var, y_var = request.form['x_var'], request.form['y_var']
            filepath = os.path.join(application.config['UPLOAD_FOLDER'], 'data.csv')
            try:
                x_data, y_data = [], []
                with open(filepath, 'r', encoding='utf-8') as f:
                    csv_reader = csv.reader(f)
                    headers = next(csv_reader)
                    x_idx, y_idx = headers.index(x_var), headers.index(y_var)
                    for row in csv_reader:
                        if len(row) > max(x_idx, y_idx):
                            try:
                                x_data.append(float(row[x_idx].strip()))
                                y_data.append(float(row[y_idx].strip()))
                            except ValueError: continue
                
                X = np.array(x_data).reshape(-1, 1)
                y = np.array(y_data)
                model = LinearRegression().fit(X, y)
                y_pred = model.predict(X)
                
                plt.figure(figsize=(8, 5))
                plt.scatter(X, y, color='blue')
                plt.plot(X, y_pred, color='red')
                
                img = io.BytesIO()
                plt.savefig(img, format='png')
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode('utf8')
                plt.close()
                return render_template('index.html', plot_url=plot_url, accuracy=round(r2_score(y, y_pred)*100, 2), step=3)
            except Exception as e:
                return render_template('index.html', error_msg=f"Analysis error: {e}", step=1)

    return render_template('index.html', step=1)

if __name__ == '__main__':
    application.run(host='0.0.0.0', port=8000)