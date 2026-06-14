import re
import os
import pandas as pd
import gradio as gr
from llm_helper import get_openai_suggestions

# Define the custom styling CSS for a premium, modern interface
css = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

/* Apply modern font family and background styling */
.gradio-container {
    font-family: 'Plus Jakarta Sans', -apple-system, sans-serif !important;
    background: #f8fafc;
    max-width: 1200px !important;
    margin: 0 auto !important;
}

/* Beautiful gradient header card */
.header-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #3b82f6 100%);
    color: white;
    padding: 3rem 2rem;
    border-radius: 24px;
    margin-bottom: 2rem;
    box-shadow: 0 10px 30px -10px rgba(15, 23, 42, 0.3);
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.08);
}

.header-card h1 {
    font-size: 2.75rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    margin-bottom: 0.75rem !important;
    background: linear-gradient(to right, #ffffff, #93c5fd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.header-card p {
    font-size: 1.15rem !important;
    font-weight: 300 !important;
    color: #cbd5e1 !important;
    max-width: 700px;
    margin: 0 auto !important;
}

/* Info boxes / Instructions panel */
.info-panel {
    background-color: #ffffff;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    padding: 1.5rem;
    height: 100%;
}

.info-title {
    font-size: 1.25rem !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    margin-bottom: 1rem !important;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.info-list {
    margin-left: 1.25rem;
    color: #475569;
    font-size: 0.95rem;
    line-height: 1.6;
}

.info-list li {
    margin-bottom: 0.5rem;
}

/* Custom cards for upload & dataframe view */
.section-card {
    background: white;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
}

/* Style the textboxes to look modern and spacious */
.textarea-custom textarea {
    font-family: 'Consolas', 'Courier New', monospace !important;
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    border-radius: 8px !important;
}

/* Clean button styling */
.action-btn {
    background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
    color: white !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
}

.action-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3) !important;
}
"""

def detect_dataset_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyzes any DataFrame and infers metadata and attributes of all columns.
    Returns a Summary DataFrame.
    """
    summary_data = []
    email_regex = r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$'

    for col in df.columns:
        col_series = df[col]
        total_count = len(col_series)
        null_count = col_series.isna().sum()
        null_pct = (null_count / total_count) * 100 if total_count > 0 else 0
        unique_count = col_series.nunique()
        
        # Inferred Type identification
        if pd.api.types.is_numeric_dtype(col_series):
            # Check if boolean represented as 0/1
            if unique_count <= 2 and col_series.dropna().isin([0, 1, 0.0, 1.0]).all():
                inferred_type = "Boolean (0/1)"
            elif pd.api.types.is_integer_dtype(col_series) or (col_series.dropna() % 1 == 0).all():
                inferred_type = "Numeric (Integer)"
            else:
                inferred_type = "Numeric (Float)"
        elif pd.api.types.is_bool_dtype(col_series):
            inferred_type = "Boolean"
        else:
            # Check if Date/Time
            try:
                test_vals = col_series.dropna().head(10).astype(str)
                if not test_vals.empty:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pd.to_datetime(test_vals, errors='raise')
                    inferred_type = "Datetime"
                else:
                    inferred_type = "Text/String"
            except (ValueError, TypeError):
                # Check if Email
                non_null_vals = col_series.dropna().astype(str).str.strip()
                if not non_null_vals.empty:
                    email_matches = non_null_vals.str.match(email_regex).sum()
                    if email_matches / len(non_null_vals) >= 0.5:
                        inferred_type = "Email Address"
                    elif unique_count / len(non_null_vals) <= 0.3 or unique_count <= 10:
                        inferred_type = "Categorical"
                    else:
                        inferred_type = "Text/String"
                else:
                    inferred_type = "Empty Column"
        
        # Count anomalies for this column
        column_anomalies = []
        if null_count > 0:
            column_anomalies.append(f"{null_count} nulls")
            
        # Mixed types check
        non_null_vals = col_series.dropna()
        if not non_null_vals.empty:
            types = non_null_vals.map(type).unique()
            if len(types) > 1:
                type_names = [t.__name__ for t in types]
                column_anomalies.append(f"Mixed types ({', '.join(type_names)})")
        
        # Email format issues
        if inferred_type == "Email Address" or "email" in str(col).lower() or "mail" in str(col).lower():
            invalid_emails = 0
            for val in col_series.dropna():
                if not re.match(email_regex, str(val).strip()):
                    invalid_emails += 1
            if invalid_emails > 0:
                column_anomalies.append(f"{invalid_emails} invalid emails")
                
        # Numeric checks
        if pd.api.types.is_numeric_dtype(col_series):
            numeric_vals = col_series.dropna()
            # Age bounds check [0, 30]
            if str(col).lower().strip() == 'age':
                out_of_bounds = numeric_vals[(numeric_vals < 0) | (numeric_vals > 30)].count()
                if out_of_bounds > 0:
                    column_anomalies.append(f"{out_of_bounds} values out of [0, 30] limit")
            else:
                positive_keywords = ['count', 'score', 'total', 'price', 'salary', 'quantity', 'amount', 'id', 'roll', 'rooll']
                if any(kw in str(col).lower() for kw in positive_keywords):
                    neg_count = (numeric_vals < 0).sum()
                    if neg_count > 0:
                        column_anomalies.append(f"{neg_count} negative values")
                        
                # Outlier detection
                if len(numeric_vals) >= 3:
                    q1 = numeric_vals.quantile(0.25)
                    q3 = numeric_vals.quantile(0.75)
                    iqr = q3 - q1
                    if iqr > 0:
                        lower_bound = q1 - 1.5 * iqr
                        upper_bound = q3 + 1.5 * iqr
                        outliers = numeric_vals[(numeric_vals < lower_bound) | (numeric_vals > upper_bound)].count()
                        if outliers > 0:
                            column_anomalies.append(f"{outliers} outliers")
                            
        # Whitespace checking
        if not pd.api.types.is_numeric_dtype(col_series) and inferred_type not in ["Empty Column", "Boolean"]:
            whitespace_count = sum(1 for val in col_series.dropna() if str(val) != str(val).strip())
            if whitespace_count > 0:
                column_anomalies.append(f"{whitespace_count} values with outer whitespaces")

        status = "✅ Clean" if not column_anomalies else "⚠️ " + ", ".join(column_anomalies)
        
        summary_data.append({
            "Column Name": col,
            "Inferred Type": inferred_type,
            "Completeness (%)": f"{100 - null_pct:.1f}%",
            "Unique Values": unique_count,
            "Quality Status": status
        })
        
    return pd.DataFrame(summary_data)


def validate_csv(file_path: str):
    """
    Validates any uploaded CSV file dynamically.
    Checks for:
      - Duplicate rows
      - Missing or null values per column
      - Mixed data types in a column
      - Out-of-bounds metrics (e.g. Age [0-30])
      - Negative values in positive numeric fields
      - Outliers (IQR) in numerical fields
      - Invalid format for email columns
      - Trailing or leading whitespaces in values
    """
    if not file_path:
        return None, "Error: No file uploaded.", ""

    try:
        # Robust CSV decoding
        try:
            df = pd.read_csv(file_path)
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(file_path, encoding='latin-1')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='cp1252')
    except pd.errors.EmptyDataError:
        return None, "Error: The uploaded CSV file is empty.", ""
    except pd.errors.ParserError:
        return None, "Error: Could not parse CSV. Please ensure it is a valid comma-separated values file.", ""
    except Exception as e:
        return None, f"Error reading CSV file: {str(e)}", ""

    if df.empty:
        return df, "Error: The CSV contains headers but has no data rows.", ""

    errors = []

    # 1. Check for Duplicate Rows
    duplicates = df.duplicated()
    if duplicates.any():
        dup_rows = df[duplicates].index + 1
        errors.append(f"⚠️ Duplicate rows found at: Row(s) {', '.join(map(str, dup_rows))}")

    # Regex patterns
    email_regex = r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$'

    # Normalization of headers for identifying standard columns
    normalized_cols = {str(col).strip().lower(): col for col in df.columns}
    name_col = normalized_cols.get('name')
    roll_col = normalized_cols.get('rooll number') or normalized_cols.get('roll number')
    age_col = normalized_cols.get('age')
    email_col = normalized_cols.get('email')

    # Iterate through columns to perform checks
    for col in df.columns:
        col_series = df[col]
        col_lower = str(col).strip().lower()
        
        # A. Missing/Null values check
        null_indices = col_series[col_series.isna()].index + 1
        if not null_indices.empty:
            # Custom alerts for standard columns
            if col == name_col:
                errors.append(f"• Row(s) {', '.join(map(str, null_indices))}: Missing name")
            elif col == roll_col:
                errors.append(f"• Row(s) {', '.join(map(str, null_indices))}: Missing roll number")
            elif col == age_col:
                errors.append(f"• Row(s) {', '.join(map(str, null_indices))}: Missing Age")
            elif col == email_col:
                errors.append(f"• Row(s) {', '.join(map(str, null_indices))}: Missing email")
            else:
                errors.append(f"• Column '{col}': Missing values at Row(s) {', '.join(map(str, null_indices))}")

        # B. Mixed types check
        non_null_vals = col_series.dropna()
        if not non_null_vals.empty:
            types = non_null_vals.map(type).unique()
            if len(types) > 1:
                type_names = [t.__name__ for t in types]
                errors.append(f"• Column '{col}': Mixed data types found ({', '.join(type_names)})")

        # C. Age / Numerical checks
        if pd.api.types.is_numeric_dtype(col_series):
            numeric_vals = col_series.dropna()
            if not numeric_vals.empty:
                # If specific Age column is detected, apply bounds: [0, 30]
                if col == age_col:
                    out_of_bounds = numeric_vals[(numeric_vals < 0) | (numeric_vals > 30)]
                    if not out_of_bounds.empty:
                        for idx, val in out_of_bounds.items():
                            errors.append(f"• Row {idx + 1}: Age is {val} (must be between 0 and 30)")
                else:
                    # Generic positive-checking for common columns
                    positive_keywords = ['count', 'score', 'total', 'price', 'salary', 'quantity', 'amount', 'id', 'roll', 'rooll']
                    if any(kw in col_lower for kw in positive_keywords):
                        neg_indices = numeric_vals[numeric_vals < 0].index + 1
                        if not neg_indices.empty:
                            errors.append(f"• Column '{col}': Negative value(s) found at Row(s) {', '.join(map(str, neg_indices))} (expected non-negative)")

                    # IQR Outlier check
                    if len(numeric_vals) >= 3:
                        q1 = numeric_vals.quantile(0.25)
                        q3 = numeric_vals.quantile(0.75)
                        iqr = q3 - q1
                        if iqr > 0:
                            lower_bound = q1 - 1.5 * iqr
                            upper_bound = q3 + 1.5 * iqr
                            outliers = numeric_vals[(numeric_vals < lower_bound) | (numeric_vals > upper_bound)]
                            if not outliers.empty:
                                outlier_details = []
                                for idx, val in outliers.items():
                                    outlier_details.append(f"Row {idx + 1} (value: {val})")
                                errors.append(f"• Column '{col}': Statistical outlier(s) detected: {', '.join(outlier_details)}")
        else:
            # If the Age column contains string elements, check bounds
            if col == age_col:
                for idx, val in col_series.items():
                    if pd.notna(val):
                        try:
                            val_num = float(val)
                            if val_num < 0 or val_num > 30:
                                errors.append(f"• Row {idx + 1}: Age is {val_num} (must be between 0 and 30)")
                        except ValueError:
                            errors.append(f"• Row {idx + 1}: Age '{val}' is not a valid number")

        # D. Email Format Check
        is_email_col = False
        if col == email_col:
            is_email_col = True
        elif "email" in col_lower or "mail" in col_lower:
            is_email_col = True
        elif not non_null_vals.empty and pd.api.types.is_string_dtype(col_series):
            email_like_count = non_null_vals.astype(str).str.contains('@').sum()
            if email_like_count / len(non_null_vals) >= 0.5:
                is_email_col = True

        if is_email_col:
            for idx, val in col_series.items():
                if pd.notna(val) and str(val).strip() != "":
                    val_str = str(val).strip()
                    if not re.match(email_regex, val_str):
                        if col == email_col:
                            errors.append(f"• Row {idx + 1}: Invalid email format '{val_str}'")
                        else:
                            errors.append(f"• Column '{col}': Invalid email format '{val_str}' at Row {idx + 1}")

        # E. Formatting issues (leading/trailing whitespace)
        if not pd.api.types.is_numeric_dtype(col_series):
            for idx, val in col_series.items():
                if pd.notna(val) and str(val) != str(val).strip():
                    errors.append(f"• Column '{col}', Row {idx + 1}: Value contains leading/trailing whitespaces ('{val}')")

    if not errors:
        errors_output = "✅ No data quality issues or anomalies detected! The dataset is clean."
    else:
        errors_output = f"⚠️ Detected {len(errors)} data quality warning(s)/anomaly(ies) in dataset:\n\n" + "\n".join(errors)

    # Create a string preview of the dataset (first 5 rows) for the LLM
    preview_df = df.head(5)
    preview_text = preview_df.to_csv(index=False)

    return df, errors_output, preview_text


def process_csv_and_get_suggestions(file):
    """
    Called when a file is uploaded.
    1. Validates the CSV for quality issues.
    2. Displays the parsed dataframe and column attributes.
    3. Triggers the Gemini 2.5 Flash model for recovery options.
    """
    if file is None:
        # Reset everything to empty states
        return None, None, "No file uploaded. Please upload a CSV file.", "OpenAI suggestions will appear here once a CSV file is successfully analyzed."

    # Validate the CSV
    df, errors_text, preview_text = validate_csv(file.name)

    if df is None:
        # Handle parse/read failure
        empty_attr_df = pd.DataFrame(columns=["Column Name", "Inferred Type", "Completeness (%)", "Unique Values", "Quality Status"])
        return None, empty_attr_df, errors_text, "Cannot generate AI suggestions because the CSV could not be parsed."

    # Generate attributes table
    attributes_df = detect_dataset_attributes(df)
    attributes_text = attributes_df.to_string(index=False)

    # Call LLM helper for AI assistance
    ai_suggestions = get_openai_suggestions(errors_text, preview_text, attributes_text)

    return df, attributes_df, errors_text, ai_suggestions


# Build the Gradio UI using Blocks
with gr.Blocks() as app:
    
    # Header Section
    with gr.Group(elem_classes="header-card"):
        gr.Markdown("# 🔍 AI Data Quality Agent")
        gr.Markdown(
            "Upload any CSV dataset to scan for data quality issues and anomalies. "
            "Our automated rule engine dynamically checks for missing values, duplicates, mixed types, email formats, and numeric outliers, "
            "while **OpenAI GPT** diagnoses patterns and writes custom Python clean-up scripts!"
        )

    # Main Layout
    with gr.Row():
        # Left Panel - Upload & Info
        with gr.Column(scale=1):
            with gr.Group(elem_classes="info-panel"):
                gr.Markdown("### 📄 Upload CSV", elem_classes="info-title")
                file_input = gr.File(
                    label="Choose CSV File", 
                    file_types=[".csv"], 
                    type="filepath"
                )
                
                gr.Markdown("### 🔍 Rule Engine Specification", elem_classes="info-title")
                gr.Markdown(
                    """
                    The agent dynamically performs checks on any dataset:
                    
                    1. **Universal Checks**:
                       - Detects duplicate rows.
                       - Identifies missing or null cells in any column.
                       - Flags columns containing mixed types (e.g., numbers mixed with text).
                    2. **Formatting & Text Checks**:
                       - Flags leading/trailing whitespaces.
                    3. **Numeric Outliers**:
                       - Automatically detects numerical columns.
                       - Identifies outliers using the Interquartile Range (IQR) method.
                       - Flags negative numbers in columns that should be positive.
                    4. **Standard Constraints (If Present)**:
                       - If `Age` is found: Flags values outside the `0 - 30` range.
                       - If `email` (or email-like column) is found: Matches format checks.
                       - Checks missing fields in `name` and `roll number`/`rooll number`.
                    """,
                    elem_classes="info-list"
                )
                
                gr.Markdown("### 🔑 API Setup Configuration", elem_classes="info-title")
                gr.Markdown(
                    """
                    Ensure you have configured your OpenAI API key:
                    - Place a `.env` file in the project directory.
                    - Add the entry: `OPENAI_API_KEY="your_api_key"`
                    - The app will load it automatically.
                    """,
                    elem_classes="info-list"
                )

        # Right Panel - Preview & Results
        with gr.Column(scale=2):
            with gr.Group(elem_classes="section-card"):
                gr.Markdown("### 📊 Dataset Preview")
                dataframe_output = gr.DataFrame(
                    label="Loaded CSV Data Preview", 
                    interactive=False, 
                    wrap=True
                )
                
            with gr.Group(elem_classes="section-card"):
                gr.Markdown("### ⚙️ Detected Column Attributes")
                attributes_output = gr.DataFrame(
                    label="Inferred Column Properties",
                    interactive=False,
                    wrap=True
                )

            with gr.Row():
                with gr.Column(scale=1):
                    detected_errors = gr.Textbox(
                        label="Detected Errors",
                        placeholder="Errors detected in the CSV will be listed here...",
                        lines=14,
                        elem_classes="textarea-custom"
                    )
                with gr.Column(scale=1):
                    ai_suggestions = gr.Textbox(
                        label="AI Suggestions",
                        placeholder="OpenAI GPT's recommendations and correction code will be displayed here...",
                        lines=14,
                        elem_classes="textarea-custom"
                    )

    # Event binding: when a file is uploaded, validate and request suggestions automatically
    file_input.change(
        fn=process_csv_and_get_suggestions,
        inputs=[file_input],
        outputs=[dataframe_output, attributes_output, detected_errors, ai_suggestions]
    )

if __name__ == "__main__":
    # Launch the Gradio app with share=True to create a public URL, passing theme
    app.launch(share=True, theme=gr.themes.Soft(), css=css)
