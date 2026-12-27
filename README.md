# JalRakshak – AI-Powered Water Complaint Management System

A simple, beginner-friendly prototype aligned with **UN SDG 6: Clean Water and Sanitation**.

## Features
- **Water Complaint Submission:** Enter area and problem details, or test instantly with one-click example buttons.
- **AI Complaint Classification:** Uses **TF-IDF + Logistic Regression** (`scikit-learn`) trained on 48 balanced examples to classify issues into:
  - `Leakage`
  - `Water Quality`
  - `Water Shortage`
  - `Drainage`
- **Explainable AI Output:** Displays prediction confidence (%), a probability chart across all categories, and the key words that influenced the result.
- **Smart Priority Detection:** Assigns `High`, `Medium`, or `Normal` priority with a clear human-readable reason.
- **Duplicate Complaint Detection:** Uses TF-IDF cosine similarity to warn when a similar complaint already exists in the session.
- **Suggested Corrective Actions:** Provides a practical next step for the detected issue.
- **AI Water Conservation Recommendations:** Suggests short, practical, context-aware water-saving actions based on the detected problem and complaint keywords.
- **Improved Analytics Dashboard:**
  - KPI cards for **Total**, **Pending**, **Resolved**, and **High-Priority** complaints.
  - **Bar chart** of complaints by category.
  - **Pie chart** of complaint status distribution.
  - Filters by category, status, and priority.
  - Editable **Status** column (`Pending`, `In Progress`, `Resolved`) that updates metrics and charts live.
  - **CSV export**, sample data reset, and clear-all controls.

## Run locally
1. Install Python 3.9 or later.
2. Open a terminal in this folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the application:
   ```bash
   streamlit run app.py
   ```

## Project Structure
- `app.py` – Streamlit user interface, submission workflow, and analytics dashboard.
- `model.py` – TF-IDF + Logistic Regression classifier, priority rules, duplicate check, and water conservation tips.
- `requirements.txt` – Python dependencies.
- `README.md` – Setup and feature guide.

## Important note
The model is trained on a small illustrative dataset for demonstration only. It is not suitable for official emergency triage or determining whether water is safe to drink. Real deployment requires local verified data, testing, human review, and privacy safeguards.
