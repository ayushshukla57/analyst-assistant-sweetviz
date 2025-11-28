import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sweetviz as sv # Replaced pandas_profiling
from flask import Flask, request, jsonify, render_template_string
import io
import base64
import re
import traceback

app = Flask(__name__)
current_df: pd.DataFrame = None

# --- CORE FUNCTIONS ---

def generate_eda_report(df: pd.DataFrame) -> str:
    """Generates an interactive HTML profiling report using Sweetviz."""
    # Sweetviz generates a file, we need to read its content back
    report = sv.analyze(df, pairwise_analysis='off')
    
    # Save the report to a string buffer instead of a file
    html_buffer = io.StringIO()
    report.show_html(filepath=None, open_browser=False, layout='vertical', resource_mode='inline', output=html_buffer)
    
    return html_buffer.getvalue()

def execute_plot_command(df: pd.DataFrame, plot_type: str, cols: list) -> str:
    """Generates a plot based on type and column(s) and returns a Base64 image string."""
    plt.ioff()
    plt.figure(figsize=(8, 6))
    
    try:
        # Check if column(s) exist and are numeric
        if not all(col in df.columns for col in cols):
             return None, f"Error: Column(s) {', '.join(cols)} not found."
             
        if plot_type == 'histogram' and len(cols) == 1 and df[cols[0]].dtype.kind in 'fi':
            sns.histplot(df[cols[0]].dropna(), kde=True)
            plt.title(f'Histogram of {cols[0]}')
        elif plot_type == 'boxplot' and len(cols) == 1 and df[cols[0]].dtype.kind in 'fi':
            sns.boxplot(y=df[cols[0]].dropna())
            plt.title(f'Box Plot of {cols[0]}')
        elif plot_type == 'scatter' and len(cols) == 2 and all(df[c].dtype.kind in 'fi' for c in cols):
            sns.scatterplot(x=df[cols[0]], y=df[cols[1]])
            plt.title(f'Scatter Plot: {cols[0]} vs {cols[1]}')
        else:
            return None, "Error: Invalid plot type or non-numeric column(s) selected."
        
        # Save plot to buffer
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        plt.close()
        buffer.seek(0)
        
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return image_base64, f"Plot of type '{plot_type}' generated successfully."
        
    except Exception as e:
        plt.close()
        return None, f"Plotting Error: {e}"

def parse_filter_command(query: str, df: pd.DataFrame) -> (bool, str, pd.DataFrame):
    """Parses a filter command (e.g., 'filter Age > 30') and returns a filtered DataFrame."""
    global current_df

    match = re.search(r'(?i)filter.*?\s([a-zA-Z0-9_]+)\s*([<>=!]+)\s*([0-9.]+)', query)
    
    if not match:
        return False, "Filter command format not recognized. Try: 'Filter [Column] [Operator] [Value]'", df
    
    col, op, val = match.groups()
    col = col.strip()
    
    if col not in df.columns:
        return False, f"Column '{col}' not found.", df
    
    try:
        if df[col].dtype.kind in 'fi':
            val = float(val)
        else:
            val = str(val)
    except ValueError:
        return False, f"Could not convert value '{val}' for column '{col}'.", df

    try:
        if op == '>':
            new_df = df[df[col] > val]
        elif op == '<':
            new_df = df[df[col] < val]
        elif op == '>=':
            new_df = df[df[col] >= val]
        elif op == '<=':
            new_df = df[df[col] <= val]
        elif op == '==' or op == '=':
            new_df = df[df[col] == val]
        elif op == '!=':
            new_df = df[df[col] != val]
        else:
            return False, f"Operator '{op}' not supported.", df

        current_df = new_df
        return True, f"Data filtered successfully! New shape: {new_df.shape}", new_df
        
    except Exception as e:
        return False, f"Failed to apply filter: {e}", df


# --- FLASK ENDPOINTS ---

@app.route("/")
def index():
    return render_template_string(FRONTEND_HTML)

@app.route("/upload", methods=["POST"])
def upload_data():
    global current_df
    
    if 'file' not in request.files:
        return jsonify({"message": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"message": "No selected file"}), 400
    
    if file and file.filename.endswith('.csv'):
        try:
            stream = io.StringIO(file.read().decode("utf-8"))
            current_df = pd.read_csv(stream)
            report_html = generate_eda_report(current_df)

            return jsonify({
                "message": "Data loaded and initial EDA report generated successfully!",
                "shape": f"{current_df.shape[0]} rows, {current_df.shape[1]} columns",
                "columns": list(current_df.columns),
                "report_html": report_html
            })
        except Exception as e:
            current_df = None
            return jsonify({"message": f"Error processing file: {e}"}), 500
    
    return jsonify({"message": "Invalid file type. Only CSV allowed."}), 400

@app.route("/get_report")
def get_report():
    global current_df
    if current_df is None:
         return "<h1>Please upload a CSV file first.</h1>", 400
    
    return generate_eda_report(current_df)

@app.route("/query", methods=["POST"])
def process_query():
    global current_df
    if current_df is None:
        return jsonify({"success": False, "text_output": "No dataset loaded. Please upload a CSV first."}), 400

    data = request.get_json()
    query = data.get("query", "").lower().strip()
    output = None
    image_base64 = None
    success = True

    # --- ENHANCED RULE-BASED QUERY MAPPING ---
    
    # 1. Visualization Commands (Histogram, Boxplot, Scatter)
    
    match_scatter = re.search(r'(?i)(scatter|plot|relationship)\s+of\s+([a-zA-Z0-9_]+)\s+vs\s+([a-zA-Z0-9_]+)', query)
    if match_scatter:
        col1, col2 = match_scatter.group(2).strip(), match_scatter.group(3).strip()
        image_base64, output = execute_plot_command(current_df, 'scatter', [col1, col2])
        if not image_base64: success = False

    elif 'histogram' in query or 'hist' in query or 'distribution' in query or 'boxplot' in query or 'box plot' in query:
        match_col = re.search(r'(?i)(histogram|hist|boxplot|box\s+plot|distribution)\s+of\s+([a-zA-Z0-9_]+)', query)
        if match_col:
            plot_type = 'boxplot' if 'box' in match_col.group(1) else 'histogram'
            col = match_col.group(2).strip()
            image_base64, output = execute_plot_command(current_df, plot_type, [col])
            if not image_base64: success = False
        else:
            output = "Please specify a column for the plot (e.g., 'histogram of Age')."
            success = False

    # 2. Data Filtering Command
    elif query.startswith('filter'):
        is_filtered, output, _ = parse_filter_command(query, current_df)
        success = is_filtered

    # 3. Data Cleaning/Info Commands
    elif "drop null" in query or "drop missing" in query:
        original_shape = current_df.shape
        current_df = current_df.dropna()
        output = f"Rows with any missing values were dropped. Dataset size changed from {original_shape} to {current_df.shape}."
        
    elif "data types" in query or "dtypes" in query:
        output = current_df.dtypes.to_string()
        
    # 4. Standard Info Commands
    elif "columns" in query or "variables" in query:
        output = f"Your dataset has {current_df.shape[1]} columns: {', '.join(current_df.columns)}."
    elif "shape" in query or "size" in query:
        output = f"The dataset has {current_df.shape[0]} rows and {current_df.shape[1]} columns."
    elif "missing" in query or "null" in query:
        missing_info = current_df.isnull().sum().to_string()
        output = f"Missing values per column:\n{missing_info}"
    elif "report" in query or "full analysis" in query:
        output = "The full interactive EDA report is displayed in the panel below, covering all statistics and visualizations."
        
    # 5. Fallback
    else:
        output = "I'm a rule-based assistant. I currently support: plotting (histogram, scatter), filtering (e.g., 'filter Age > 30'), showing data types, dropping nulls, and standard info ('columns', 'shape', 'missing')."
        success = False

    return jsonify({
        "success": success,
        "text_output": output,
        "image_base64": image_base64,
        "generated_code": "// Rule-based function executed."
    })


# --- SIMPLE HTML FRONTEND (Embedded) ---

FRONTEND_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Analyst's Assistant (Sweetviz)</title>
    <link rel="stylesheet" href="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css">
    <style>
        body { background-color: #f8f9fa; }
        .container-fluid { max-width: 1200px; margin-top: 30px; }
        #chatWindow { height: 300px; overflow-y: scroll; border: 1px solid #dee2e6; border-radius: .25rem; background-color: white; padding: 10px; margin-bottom: 15px; }
        .user-msg { text-align: right; margin-bottom: 10px; }
        .assistant-msg { background-color: #e9ecef; padding: 10px; border-radius: 8px; margin-bottom: 10px; max-width: 90%; }
        .plot-output { max-width: 100%; height: auto; border: 1px solid #ccc; margin-top: 10px; }
        #reportFrame { border: none; width: 100%; height: 80vh; }
        #dataStatus { margin-top: 20px; padding: 10px; border: 1px solid #c3e6cb; background-color: #d4edda; border-radius: .25rem; }
    </style>
</head>
<body>
    <div class="container-fluid">
        <h1 class="text-center mb-4">✨ Analyst's Assistant (Sweetviz EDA)</h1>
        
        <div class="row">
            <div class="col-md-5">
                <div class="card p-3 mb-4">
                    <h5 class="card-title">1. Upload Data (CSV) 📂</h5>
                    <input type="file" class="form-control mb-3" id="csvFile" accept=".csv">
                    <button class="btn btn-primary btn-block" onclick="uploadFile()">Upload & Analyze</button>
                    <div id="dataStatus" class="data-status">Awaiting data upload...</div>
                </div>

                <div class="card p-3">
                    <h5 class="card-title">2. Interactive Analysis 💬</h5>
                    <div id="chatWindow">
                        <div class="assistant-msg">Welcome! Upload a CSV to get a full analysis report. Try 'histogram of Age' or 'filter Salary > 50000'.</div>
                    </div>
                    <div class="input-group">
                        <input type="text" class="form-control" id="userInput" placeholder="Ask your question or command...">
                        <div class="input-group-append">
                            <button class="btn btn-success" type="button" onclick="sendQuery()">Send</button>
                        </div>
                    </div>
                    <small class="mt-2 text-muted">Commands: 'histogram of Col', 'scatter of Col1 vs Col2', 'filter Col > Val', 'drop nulls', 'dtypes', 'shape', 'columns'.</small>
                </div>
            </div>

            <div class="col-md-7">
                <div class="card p-3">
                    <h5 class="card-title">3. Interactive EDA Report (Sweetviz) 📊</h5>
                    <iframe id="reportFrame" src=""></iframe>
                </div>
            </div>
        </div>
    </div>

    <script>
        const BACKEND_URL = ''; 

        function appendMessage(sender, content, type = 'text') {
            const container = document.createElement('div');
            container.className = sender === 'You' ? 'user-msg' : 'assistant-msg';
            
            if (sender === 'You') {
                container.textContent = content;
            } else if (type === 'image' && content) {
                const img = document.createElement('img');
                img.src = `data:image/png;base64,${content}`;
                img.className = 'plot-output';
                container.innerHTML = '<strong>Assistant (Viz):</strong>';
                container.appendChild(img);
            } else {
                 container.innerHTML = `<strong>Assistant:</strong> ${content.replace(/\\n/g, '<br>')}`;
            }

            document.getElementById('chatWindow').appendChild(container);
            document.getElementById('chatWindow').scrollTop = document.getElementById('chatWindow').scrollHeight;
        }

        async function uploadFile() {
            const fileInput = document.getElementById('csvFile');
            const file = fileInput.files[0];
            if (!file) { return; }

            document.getElementById('dataStatus').innerHTML = '⏳ **Processing...** Generating full EDA report.';
            const formData = new FormData();
            formData.append('file', file);

            try {
                const response = await fetch(`${BACKEND_URL}/upload`, {
                    method: 'POST',
                    body: formData
                });
                const result = await response.json();
                
                if (response.ok) {
                    document.getElementById('dataStatus').innerHTML = `✅ ${result.message} Shape: ${result.shape}.`;
                    document.getElementById('reportFrame').src = `${BACKEND_URL}/get_report`;
                    appendMessage('Assistant', 'The full interactive analysis report is ready. You can now use specific commands!');
                } else {
                    document.getElementById('dataStatus').innerHTML = `❌ **Error:** ${result.message}`;
                    appendMessage('Assistant', `Error during upload: ${result.message}`);
                }
            } catch (error) {
                document.getElementById('dataStatus').innerHTML = `❌ **Network Error:** Could not connect to the backend.`;
            }
        }

        async function sendQuery() {
            const userInput = document.getElementById('userInput');
            const query = userInput.value.trim();
            userInput.value = '';

            if (!query) return;
            appendMessage('You', query);

            try {
                const response = await fetch(`${BACKEND_URL}/query`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query: query })
                });

                const result = await response.json();
                
                if (response.ok && result.success) {
                    if (result.image_base64) {
                        appendMessage('Assistant', result.image_base64, 'image');
                        appendMessage('Assistant', result.text_output);
                    } else {
                        appendMessage('Assistant', result.text_output);
                    }
                } else {
                    appendMessage('Assistant', `Could not execute command: ${result.text_output}`);
                }

            } catch (error) {
                appendMessage('Assistant', `Network or server issue.`);
            }
        }
    </script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=True)
