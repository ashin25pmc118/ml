from flask import Flask, render_template, request
import csv
import io
import base64
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# MUST be named 'application' for deployment (AWS EB, etc.)
application = Flask(__name__)
application.secret_key = "secret_key_for_session"

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
application.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global variables to store the trained model and column names
trained_model = None
selected_vars = {"x": "", "y": ""}
trained_accuracy = None
trained_plot_url = None


@application.route('/', methods=['GET', 'POST'])
def index():
    global trained_model, selected_vars, trained_accuracy, trained_plot_url

    if request.method == 'POST':

        # STEP 1: Handle File Upload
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
                    if not headers:
                        raise ValueError("The uploaded CSV file is empty.")

                    data_preview = [row for i, row in enumerate(csv_reader) if i < 10]

                return render_template('index.html', headers=headers, data_preview=data_preview, step=2)
            except Exception as e:
                return render_template('index.html', error_msg=f"Error: {e}", step=1)

        # STEP 2: Process Variables & Train Model
        elif 'x_var' in request.form and 'y_var' in request.form:
            selected_vars["x"] = request.form['x_var']
            selected_vars["y"] = request.form['y_var']
            filepath = os.path.join(application.config['UPLOAD_FOLDER'], 'data.csv')

            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    csv_reader = csv.reader(f)
                    headers = list(next(csv_reader))
                    x_idx, y_idx = headers.index(selected_vars["x"]), headers.index(selected_vars["y"])

                    x_data, y_data = [], []
                    for row in csv_reader:
                        if len(row) > max(x_idx, y_idx):
                            try:
                                x_data.append(float(row[x_idx].strip()))
                                y_data.append(float(row[y_idx].strip()))
                            except ValueError:
                                continue

                if len(x_data) == 0 or len(y_data) == 0:
                    raise ValueError("No valid numeric data found for the selected columns.")

                X = np.array(x_data).reshape(-1, 1)
                y = np.array(y_data)

                trained_model = LinearRegression()
                trained_model.fit(X, y)
                y_pred = trained_model.predict(X)
                accuracy = round(r2_score(y, y_pred) * 100, 2)
                trained_accuracy = accuracy

                # Plotting
                plt.figure(figsize=(8, 5))
                plt.scatter(X, y, color='blue', alpha=0.6, label='Actual data')
                plt.plot(X, y_pred, color='red', linewidth=2, label='Regression line')
                plt.xlabel(selected_vars["x"])
                plt.ylabel(selected_vars["y"])
                plt.title(f'Linear Regression: {selected_vars["y"]} vs {selected_vars["x"]}')
                plt.legend()
                plt.grid(True, alpha=0.3)

                img = io.BytesIO()
                plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode('utf8')
                plt.close()
                trained_plot_url = plot_url

                return render_template('index.html',
                                       plot_url=plot_url,
                                       accuracy=accuracy,
                                       x_var=selected_vars["x"],
                                       y_var=selected_vars["y"],
                                       step=3)
            except Exception as e:
                return render_template('index.html', error_msg=f"Analysis error: {e}", step=1)

        # STEP 3: Handle Prediction — user inputs a numeric value directly
        elif 'predict_value' in request.form:
            try:
                val = float(request.form['predict_value'])
                if trained_model is None:
                    raise ValueError("No trained model found. Please upload data and train a model first.")

                prediction = trained_model.predict(np.array([[val]]))[0]
                return render_template('index.html',
                                       prediction=round(prediction, 4),
                                       input_val=val,
                                       x_var=selected_vars["x"],
                                       y_var=selected_vars["y"],
                                       plot_url=trained_plot_url,
                                       accuracy=trained_accuracy,
                                       step=3)
            except ValueError as e:
                return render_template('index.html',
                                       error_msg=f"Prediction error: {e}",
                                       plot_url=trained_plot_url,
                                       accuracy=trained_accuracy,
                                       x_var=selected_vars["x"],
                                       y_var=selected_vars["y"],
                                       step=3)

    return render_template('index.html', step=1)


if __name__ == '__main__':
    # For local development
    application.run(host='0.0.0.0', port=8001, debug=True)