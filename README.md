# AI Data Quality Agent

A complete Python project featuring a premium **Gradio** web interface that scans uploaded CSV files for typical data quality issues, automatically detects column attributes (inferred types, completeness, and unique counts), and uses the **OpenAI API** to generate intelligent suggestions and fully executable Python pandas clean-up scripts.

---

## Key Features

1. **Inferred Column Attributes**:
   - Analyzes columns to detect data types dynamically (Numeric, Categorical, Boolean, Email, Datetime, or Text/String).
   - Reports unique value counts and completeness percentages per column.
2. **Rule-Based Validation Engine**:
   - Detects duplicate rows.
   - Flags missing or null values in any column (with customized notices for standard columns: `name`, `roll number`/`rooll number`, `Age`, `email`).
   - Identifies mixed data types within the same column.
   - Validates `email` formatting for email-like columns.
   - Flags negative numbers in columns that should only be positive.
   - Identifies outliers in numerical columns using the Interquartile Range (IQR) method.
   - Detects leading or trailing whitespaces in values.
3. **AI-Powered Recommendations**:
   - Sends the validation errors and column attributes summary to OpenAI.
   - Uses the `gpt-4o-mini` model.
   - Generates detailed diagnosis, manual clean-up guidelines, and a ready-to-run Python script.
4. **Premium Responsive User Interface**:
   - Styled using customized fonts (`Plus Jakarta Sans`), subtle layout gradients, side-by-side textbox views for "Detected Errors" and "AI Suggestions", and interactive pandas grids for data and attributes.
   - Generates a temporary public Gradio link on startup (`share=True`).

---

## Folder Structure

```text
ai_data_quality_agent/
├── app.py              # Main Gradio application containing UI layout & validation engine
├── llm_helper.py       # API client wrapper for OpenAI GPT
├── requirements.txt    # Python dependencies list
├── sample_data.csv     # Mock CSV file with typical data errors for testing
├── .env.template       # Environment variables template
└── README.md           # Documentation & instructions
```

---

## Installation & Setup Instructions

### 1. Prerequisites
- **Python 3.8** or higher installed.

### 2. Copy the Files
Ensure all project files are in a folder named `ai_data_quality_agent`.

### 3. Setup Virtual Environment & Install Dependencies
Open a terminal (PowerShell or Command Prompt) and run:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Windows (Command Prompt):
.\venv\Scripts\activate.bat
# On Linux/macOS:
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 4. Configure OpenAI API Key
1. Create a file named `.env` in the root folder of the project.
2. Add your OpenAI API key to the `.env` file:
   ```env
   OPENAI_API_KEY="sk-proj-YourActualAPIKeyHere"
   ```

---

## How to Run the App

With your virtual environment activated, run:
```bash
python app.py
```

The application will launch and print the following in your console:
1. **Local URL**: `http://127.0.0.1:7860` (open this in your browser to view the interface).
2. **Public URL**: A temporary public Gradio link (e.g., `https://xxxx.gradio.live`). You can share this link to allow external users to access the app!

---

## Testing with Sample Data

1. Launch the application.
2. Click the file upload box and choose `sample_data.csv` (located in the project folder).
3. The app will:
   - Preview the dataset in an interactive grid.
   - List the column types, completeness, and status in the **Detected Column Attributes** grid.
   - Display duplicate rows, missing names/emails, negative ages, and outliers in the **Detected Errors** textbox.
   - Request suggestions from OpenAI and print the clean-up plan and Python script in the **AI Suggestions** textbox.
