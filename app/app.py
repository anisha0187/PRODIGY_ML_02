import os
import threading
import webbrowser
import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_flash_messages'

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Models
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'kmeans_model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'scaler.pkl')

try:
    kmeans_model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("[INFO] Models loaded successfully.")
except Exception as e:
    print(f"[ERROR] Could not load models. Please check paths. Error: {e}")
    kmeans_model = None
    scaler = None

# Cluster Map - Derived from typical mall customer K-means logic 
# (You might need to adjust based on the exact train_model.py output)
# We will define generic mappings and assign colors for UI
CLUSTER_LABELS = {
    0: {"label": "Standard Customers", "color": "#f87171"},  # Red
    1: {"label": "Premium Customers", "color": "#3b82f6"},   # Blue
    2: {"label": "Impulsive Spenders", "color": "#10b981"},  # Green
    3: {"label": "Conservative High Earners", "color": "#8b5cf6"}, # Purple
    4: {"label": "Budget Customers", "color": "#f59e0b"}     # Orange
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        flash('No file part in the request')
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Read CSV
            df = pd.read_csv(filepath)
            
            # Check for required columns
            required_cols = ["Annual Income (k$)", "Spending Score (1-100)"]
            if not all(col in df.columns for col in required_cols):
                flash(f'CSV must contain the following columns: {", ".join(required_cols)}')
                return redirect(url_for('index'))
            
            # Preprocessing exactly as done during training
            X = df[required_cols]
            
            # Predict
            if scaler and kmeans_model:
                X_scaled = scaler.transform(X)
                clusters = kmeans_model.predict(X_scaled)
                
                # Add predictions to dataframe
                df['Cluster_ID'] = clusters
                df['Segment_Label'] = df['Cluster_ID'].map(lambda x: CLUSTER_LABELS.get(x, {}).get("label", f"Cluster {x}"))
                df['Color'] = df['Cluster_ID'].map(lambda x: CLUSTER_LABELS.get(x, {}).get("color", "#cccccc"))
                
                # Calculate summary statistics
                cluster_stats = df.groupby(['Cluster_ID', 'Segment_Label']).agg(
                    Count=('Cluster_ID', 'size'),
                    Avg_Income=('Annual Income (k$)', 'mean'),
                    Avg_Spending=('Spending Score (1-100)', 'mean')
                ).reset_index().to_dict('records')
                
                # Convert DataFrame to dictionary for frontend rendering
                data_records = df.to_dict('records')
                
                # Prepare chart data
                chart_data = {
                    "data": data_records
                }
                
                return render_template('results.html', 
                                      records=data_records, 
                                      stats=cluster_stats, 
                                      chart_data=chart_data,
                                      labels=CLUSTER_LABELS)
            else:
                flash('Models are not loaded on the server.')
                return redirect(url_for('index'))
                
        except Exception as e:
            flash(f'Error processing file: {str(e)}')
            return redirect(url_for('index'))
            
    flash('Invalid file type. Please upload a CSV.')
    return redirect(url_for('index'))

def open_browser():
    webbrowser.open_new('http://127.0.0.1:5000/')

if __name__ == '__main__':
    # Auto-open browser using threading so it happens after server starts
    threading.Timer(1.25, open_browser).start()
    app.run(debug=True, use_reloader=False) # Important: disable reloader when using threading to open browser
