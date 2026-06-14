import os
from dotenv import load_dotenv
import openai

# Load environment variables from the specific .env file in the script's folder
project_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(project_dir, '.env')
load_dotenv(dotenv_path=env_path)

def get_openai_suggestions(errors_text: str, data_preview: str, attributes_summary: str = "") -> str:
    """
    Sends the validation error reports, column attributes summary, and a preview of the data 
    to OpenAI GPT model to generate actionable data cleaning suggestions and python pandas scripts.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    
    # Check if the API key is not configured or still holds default template value
    if not api_key or api_key.strip() == "" or api_key == "your_openai_api_key_here":
        return (
            "⚠️ OpenAI API Key not configured!\n\n"
            "Please follow these steps to set up your API Key:\n"
            "1. Create a file named '.env' in the project root folder.\n"
            "2. Add your key like this:\n"
            "   OPENAI_API_KEY=\"your_actual_api_key\"\n"
            "3. Restart the application."
        )

    try:
        # Initialize client with specified API key
        client = openai.OpenAI(api_key=api_key)
        
        prompt = f"""
You are an expert AI Data Quality Engineer.
A user has uploaded a CSV file, and we have scanned it for data quality issues and anomalies.

### CSV Dataset Preview (First few rows):
```csv
{data_preview}
```
"""

        if attributes_summary:
            prompt += f"""
### Inferred Dataset Column Attributes:
```text
{attributes_summary}
```
"""

        prompt += f"""
### Detected Data Quality Errors/Anomalies:
{errors_text}

Please analyze these errors and provide:
1. **Diagnosis Summary**: Explain why these anomalies occurred, notice any patterns (e.g. data type mismatches, out-of-bounds metrics, potential typos, structural issues).
2. **Actionable Suggestions**: Step-by-step guidance on how to fix these anomalies manually or programmatically.
3. **Python Cleanup Script**: Provide a clean and ready-to-run Python script using Pandas that reads the dataset, cleans up these exact errors, and saves the cleaned dataset. Ensure the script uses the correct column names as shown in the preview.

Format your response nicely with clean Markdown headers, bullet points, and syntax-highlighted Python code blocks.
"""
        
        # Call the gpt-4o-mini model
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a professional Data Quality Engineer."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        
        if response.choices and response.choices[0].message.content:
            return response.choices[0].message.content
        else:
            return "❌ OpenAI returned an empty response."
            
    except openai.OpenAIError as api_err:
        return (
            f"❌ OpenAI API Error: {str(api_err)}\n\n"
            "Troubleshooting Steps:\n"
            "1. Verify that your API key in the '.env' file is correct.\n"
            "2. Ensure you have network connectivity.\n"
            "3. Check if your API usage has exceeded quota limits."
        )
    except Exception as e:
        return f"❌ An unexpected error occurred while calling the OpenAI API: {str(e)}"
