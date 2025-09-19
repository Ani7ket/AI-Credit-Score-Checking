# app_definitive_final.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pdfplumber
import re
import json
import plotly.express as px
import plotly.graph_objects as go
import google.generativeai as genai

# --- Configure Gemini API using Streamlit Secrets ---
try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    GEMINI_ENABLED = True
except (KeyError, AttributeError):
    GEMINI_ENABLED = False

# --- Core ML Model and Feature Engineering Logic ---

@st.cache_resource
def load_model():
    """Loads the pre-trained model from disk."""
    try:
        model = joblib.load('models/credit_scoring_model.joblib')
        return model
    except FileNotFoundError:
        st.error("Model file 'models/credit_scoring_model.joblib' not found. Please run the training script.")
        return None

def feature_engineering(df):
    """Processes the raw transaction DataFrame to create model features."""
    df['date'] = pd.to_datetime(df['date'], errors='coerce', dayfirst=True)
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
    df.dropna(subset=['date', 'amount'], inplace=True)

    if df.empty:
        return pd.DataFrame(), {}, 0, pd.DataFrame()

    df_indexed = df.set_index('date')
    monthly_income = df_indexed[df_indexed['type'] == 'CREDIT']['amount'].resample('M').sum()

    avg_monthly_income = monthly_income.mean() if not monthly_income.empty else 0
    income_stability_score = 1 - (monthly_income.std() / monthly_income.mean()) if avg_monthly_income > 0 else 0

    utility_payments = df[df['description'].str.contains("Bill|Utility|Recharge", case=False, na=False)]

    date_range_days = (df['date'].max() - df['date'].min()).days if len(df['date']) > 1 else 1
    num_months = date_range_days / 30.44 if date_range_days > 1 else 1
    num_months = max(1, num_months)

    utility_bill_payment_ratio = len(utility_payments) / num_months if num_months > 0 else 0
    total_transactions = len(df)

    features = {
        'avg_monthly_income': avg_monthly_income,
        'income_stability_score': np.nan_to_num(income_stability_score),
        'utility_bill_payment_ratio': utility_bill_payment_ratio
    }

    raw_metrics = {
        'total_credit': df[df['type'] == 'CREDIT']['amount'].sum(),
        'total_debit': df[df['type'] == 'DEBIT']['amount'].sum(),
        'income_stability_score': income_stability_score,
        'avg_monthly_income': avg_monthly_income,
        'num_months_data': round(num_months, 1)
    }

    return pd.DataFrame([features]), raw_metrics, total_transactions, df

def extract_transactions_from_pdf(pdf_file, password):
    # (Existing function, unchanged)
    transactions = []
    try:
        with pdfplumber.open(pdf_file, password=password) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    for row in table:
                        if len(row) >= 5 and row[0] and re.match(r'\d{2}\s+[A-Za-z]{3},\s+\d{4}', str(row[0])):
                            try:
                                date_str, desc, _, debit, credit = row[:5]
                                if debit and str(debit).strip():
                                    transactions.append({"date": date_str, "description": desc, "amount": float(str(debit).replace(',','')), "type": "DEBIT"})
                                elif credit and str(credit).strip():
                                    transactions.append({"date": date_str, "description": desc, "amount": float(str(credit).replace(',','')), "type": "CREDIT"})
                            except (ValueError, TypeError, IndexError): continue
    except pdfplumber.pdfminer.pdfdocument.PDFPasswordIncorrect:
        st.error("The PDF password you entered is incorrect.")
        return None
    return transactions

def process_smart_csv(df):
    # (Existing function, unchanged)
    transactions = []
    df.columns = [str(col).strip().lower() for col in df.columns]
    date_col = next((col for col in df.columns if 'date' in col), None)
    narration_col = next((col for col in df.columns if 'narration' in col or 'description' in col), None)
    debit_col = next((col for col in df.columns if 'debit' in col or 'withdrawal' in col), None)
    credit_col = next((col for col in df.columns if 'credit' in col or 'deposit' in col), None)
    amount_col = next((col for col in df.columns if 'amount' in col), None)
    type_col = next((col for col in df.columns if 'type' in col), None)
    if not date_col or not narration_col:
        st.error("Could not automatically detect 'Date' and 'Narration'/'Description' columns.")
        return []
    if debit_col and credit_col:
        for _, row in df.iterrows():
            debit_val = pd.to_numeric(str(row[debit_col]).replace(',',''), errors='coerce')
            credit_val = pd.to_numeric(str(row[credit_col]).replace(',',''), errors='coerce')
            if pd.notna(debit_val) and debit_val > 0:
                transactions.append({"date": row[date_col], "description": row[narration_col], "amount": debit_val, "type": 'DEBIT'})
            elif pd.notna(credit_val) and credit_val > 0:
                transactions.append({"date": row[date_col], "description": row[narration_col], "amount": credit_val, "type": 'CREDIT'})
    elif amount_col and type_col:
        for _, row in df.iterrows():
            amount_val = pd.to_numeric(row[amount_col], errors='coerce')
            trans_type = str(row[type_col]).upper()
            if pd.notna(amount_val) and trans_type in ['CREDIT', 'DEBIT']:
                transactions.append({"date": row[date_col], "description": row[narration_col], "amount": amount_val, "type": trans_type})
    else:
        st.error("Could not find recognizable Debit/Credit/Amount columns.")
        return []
    return transactions

def calculate_advanced_fis(base_score, metrics, transaction_count):
    # (Existing function, unchanged - already implements desired profit/loss logic)
    adjustments = {}
    net_profit = metrics.get('net_profit', 0)
    total_credit = metrics.get('total_credit', 0)
    if total_credit > 0:
        savings_rate = net_profit / total_credit
        if savings_rate > 0.4:
            bonus = 50
            adjustments["Profitability Bonus"] = (f"+{bonus}", "Excellent savings rate (>40%) rewarded.")
        elif savings_rate > 0.2:
            bonus = 25
            adjustments["Profitability Bonus"] = (f"+{bonus}", "Good savings rate (>20%) rewarded.")
        elif savings_rate < 0: # This handles the 'lower for loss' part
            bonus = -40
            adjustments["Profitability Penalty"] = (bonus, "Expenses exceed income, indicating high risk.")
        else:
            bonus = 0
    else:
        bonus = 0
    adjusted_score = base_score + bonus
    activity_penalty = 0
    if transaction_count < 15:
        activity_penalty = -30
        adjustments["Activity Penalty"] = (activity_penalty, f"Low transaction volume ({transaction_count} transactions) makes financial health difficult to assess.")
    final_score = adjusted_score + activity_penalty
    final_score = int(max(300, min(900, final_score)))
    return final_score, adjustments

# --- AI Engines (Categorization and Recommendation) ---
def categorize_transactions_with_gemini(df_debit):
    # (Existing function, unchanged)
    if not GEMINI_ENABLED or df_debit.empty: return df_debit.assign(category="Uncategorized")
    unique_descriptions = df_debit['description'].unique().tolist()
    descriptions_str = "\n".join([f"- {desc}" for desc in unique_descriptions])
    prompt = f"""You are a financial analyst. Categorize the following transaction descriptions into one of these categories: Food & Dining, Groceries, Transport, Bills & Utilities, Shopping, Entertainment, Health & Wellness, EMI, Transfers, Cash Withdrawal, Other. Return your response as a single, valid JSON object where keys are the descriptions and values are the categories. Descriptions: {descriptions_str}"""
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        response = model.generate_content(prompt)
        json_response_str = response.text.strip().replace("```json", "").replace("```", "")
        category_map = json.loads(json_response_str)
        df_debit['category'] = df_debit['description'].map(category_map).fillna("Other")
        return df_debit
    except Exception:
        return df_debit.assign(category="Uncategorized")

def get_gemini_recommendations(metrics, user_info, score):
    # (Existing function, unchanged)
    if not GEMINI_ENABLED: return "Gemini API is not configured.", ""
    prompt = f"""You are a friendly financial advisor. Analyze the summary for {user_info['name']}. Metrics: FIS: {score}/900, Net Savings: ₹{metrics['net_profit']:,.2f}, Income Stability: {metrics['income_stability_score']:.2f}. Task: Provide two sets of recommendations in markdown: '### To Improve Your Financial Score' and '### To Improve Your Savings'."""
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        response = model.generate_content(prompt)
        parts = re.split(r'###\s*', response.text.strip())
        score_tips, savings_tips = "", ""
        for part in parts:
            if "To Improve Your Financial Score" in part: score_tips = part.replace("To Improve Your Financial Score", "").strip()
            elif "To Improve Your Savings" in part: savings_tips = part.replace("To Improve Your Savings", "").strip()
        return score_tips, savings_tips
    except Exception as e:
        st.error(f"Error contacting Gemini: {e}")
        return "Could not generate recommendations.", ""

# --- Visualization Helper Functions ---
def create_score_gauge(score, name):
    # (Existing function, unchanged)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Financial Score for {name}", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [300, 900], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "cornflowerblue", 'thickness': 0.3},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [300, 580], 'color': '#FF9999'},
                {'range': [580, 670], 'color': '#FFD199'},
                {'range': [670, 740], 'color': '#FFFF99'},
                {'range': [740, 800], 'color': '#D1FF99'},
                {'range': [800, 900], 'color': '#99FF99'}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': score}
        }))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=50, b=10))
    return fig

def create_income_expense_chart(df):
    # (Existing function, unchanged)
    df['month'] = df['date'].dt.to_period('M').astype(str)
    monthly_summary = df.groupby(['month', 'type'])['amount'].sum().unstack(fill_value=0)
    monthly_summary['net_savings'] = monthly_summary.get('CREDIT', 0) - monthly_summary.get('DEBIT', 0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=monthly_summary.index, y=monthly_summary['CREDIT'], name='Income (Credit)', marker_color='mediumseagreen'))
    fig.add_trace(go.Bar(x=monthly_summary.index, y=monthly_summary['DEBIT'], name='Expenses (Debit)', marker_color='indianred'))
    fig.add_trace(go.Scatter(x=monthly_summary.index, y=monthly_summary['net_savings'], name='Net Savings', mode='lines+markers', line=dict(color='royalblue', width=3)))
    fig.update_layout(barmode='group', title='Monthly Income vs. Expenses', xaxis_title='Month', yaxis_title='Amount (₹)', legend_title='Transaction Type', height=400)
    return fig

def create_spending_donut_chart(spending_summary):
    """Creates the donut chart for spending categories."""
    fig = px.pie(
        spending_summary,
        values='amount',
        names=spending_summary.index,
        title='Spending Proportions',
        hole=0.4,
        color_discrete_sequence=px.colors.sequential.RdBu
    )
    fig.update_traces(textposition='inside', textinfo='percent+label', pull=[0.05]*len(spending_summary))
    fig.update_layout(showlegend=False, margin=dict(t=50, l=10, r=10, b=10))
    return fig

def create_spending_bar_chart(spending_summary):
    """Creates a horizontal bar chart to rank spending."""
    sorted_summary = spending_summary.sort_values(ascending=True)
    fig = px.bar(
        sorted_summary,
        x='amount',
        y=sorted_summary.index,
        orientation='h',
        title='Spending by Category (Ranked)',
        labels={'amount': 'Total Amount Spent (₹)', 'y': 'Category'},
        text='amount'
    )
    fig.update_traces(texttemplate='₹%{text:,.0f}', textposition='outside', marker_color='indianred')
    fig.update_layout(yaxis_title=None, margin=dict(t=50, l=10, r=10, b=10))
    return fig


# --- Streamlit User Interface ---
st.set_page_config(page_title="AI Credit Score Checker", page_icon="💸", layout="wide")

model = load_model()

# --- Sidebar for User Input ---
with st.sidebar:
    # Removed the broken image link
    st.header("👤 Your Information")
    name = st.text_input("Full Name", value="Aniket Shrishailappa Hadalagi")
    age = st.number_input("Age", min_value=18, max_value=100, value=25, step=1)
    job = st.text_input("Job Title", placeholder="e.g., Software Engineer", value="Software Engineer")

    st.header("📄 Upload History")
    uploaded_file = st.file_uploader("Upload your bank statement (PDF or CSV).", type=["pdf", "csv"])
    pdf_password = None
    if uploaded_file and uploaded_file.type == "application/pdf":
        pdf_password = st.text_input("🔑 Enter PDF Password", type="password")
    
    st.markdown("---")
    analyze_button = st.button("🚀 Generate My Financial Portfolio", type="primary", use_container_width=True)
    if st.button("Clear Results"):
        st.session_state.clear()
        st.rerun()

# --- Main App Logic ---
if analyze_button and uploaded_file:
    if model is None:
        st.error("The scoring model is not loaded. Cannot proceed.")
    else:
        with st.spinner('Analyzing your financial data... This may take a moment. 🤖'):
            transactions = []
            if uploaded_file.type == "application/pdf":
                transactions = extract_transactions_from_pdf(uploaded_file, pdf_password)
            else:
                try:
                    uploaded_file.seek(0)
                    df_peek = pd.read_csv(uploaded_file, header=None, nrows=20, encoding='latin1')
                    header_row_index = df_peek[df_peek.iloc[:, 0].astype(str).str.contains("Date|Transaction Date", na=False, case=False)].index.min()
                    uploaded_file.seek(0)
                    if pd.notna(header_row_index): df_for_processing = pd.read_csv(uploaded_file, header=int(header_row_index), encoding='latin1')
                    else: df_for_processing = pd.read_csv(uploaded_file, encoding='latin1')
                    transactions = process_smart_csv(df_for_processing)
                except Exception as e:
                    st.error(f"Could not read the CSV file. Error: {e}")
                    transactions = []

            if transactions:
                df_processed = pd.DataFrame(transactions)
                features_df, raw_metrics, transaction_count, df_processed = feature_engineering(df_processed)

                if not features_df.empty:
                    probability_of_default = model.predict_proba(features_df)[0][1]
                    base_score = 300 + (1 - probability_of_default) * 600
                    raw_metrics['net_profit'] = raw_metrics['total_credit'] - raw_metrics['total_debit']
                    final_fis, adjustments = calculate_advanced_fis(base_score, raw_metrics, transaction_count)

                    st.session_state['results'] = {
                        "name": name, "age": age, "job": job, "final_fis": final_fis,
                        "base_score": base_score, "adjustments": adjustments,
                        "raw_metrics": raw_metrics, "df_processed": df_processed
                    }
                    st.rerun()
                else:
                    st.error("Could not calculate financial features from the provided data.")
            else:
                st.error("No valid transactions could be extracted. Please check the file format and content.")

# --- Display Results from Session State ---
if 'results' in st.session_state:
    results = st.session_state['results']
    name = results['name']
    final_fis = results['final_fis']
    base_score = results['base_score']
    adjustments = results['adjustments']
    raw_metrics = results['raw_metrics']
    df_processed = results['df_processed']
    user_info = {'name': results['name'], 'age': results['age'], 'job': results['job']}

    st.success("✅ Analysis Complete! Here is your Financial Portfolio.")

    tab1, tab2, tab3 = st.tabs(["📊 Portfolio Summary", "💳 Spending Breakdown", "💡 AI Recommendations"])

    with tab1:
        # (This tab remains unchanged)
        st.header(f"Portfolio Summary for {name}")
        col_score, col_loan = st.columns([2, 1])
        with col_score:
            with st.container(border=True):
               st.plotly_chart(create_score_gauge(final_fis, name), use_container_width=True)
               with st.expander("How was this score calculated?"):
                   st.markdown(f"**Base Score (from AI model):** `{int(base_score)}`")
                   for key, (value, reason) in adjustments.items():
                       st.markdown(f"**{key}:** `{value}`")
                       st.caption(f"Reason: {reason}")
        with col_loan:
             with st.container(border=True):
                if final_fis >= 700 and raw_metrics['net_profit'] > 0:
                    st.metric("Loan Status", "✅ Eligible")
                    eligible_loan = raw_metrics['avg_monthly_income'] * 2.5
                    st.metric("Est. Eligible Loan", f"₹{eligible_loan:,.0f}", help="Based on 2.5x your average monthly income.")
                else:
                    st.metric("Loan Status", "❌ Not Recommended")
                    reason = "Expenses exceed income." if raw_metrics['net_profit'] <= 0 else f"Score ({final_fis}) is below the 700 threshold."
                    st.error(f"**Reason:** {reason}")
        st.markdown("---")
        st.subheader("Financial Snapshot")
        snap1, snap2, snap3 = st.columns(3)
        snap1.metric("Total Income", f"₹{raw_metrics['total_credit']:,.2f}")
        snap2.metric("Total Expenses", f"₹{raw_metrics['total_debit']:,.2f}")
        snap3.metric("Net Savings", f"₹{raw_metrics['net_profit']:,.2f}", delta=f"{raw_metrics['net_profit']:,.0f}")
        st.plotly_chart(create_income_expense_chart(df_processed), use_container_width=True)
        
    with tab2:
        # --- This section is MODIFIED for more attractive KPI Cards ---
        st.header("Spending Analysis")
        df_debit = df_processed[df_processed['type'] == 'DEBIT'].copy()
        with st.spinner("🤖 Categorizing expenses with AI..."):
            df_categorized = categorize_transactions_with_gemini(df_debit)
        
        if 'category' in df_categorized.columns and not df_categorized.empty:
            # First, calculate the summary data
            spending_summary = df_categorized.groupby('category')['amount'].sum()
            
            # --- MODIFICATION START ---
            # KPI Cards for Top 3 Categories with better styling
            st.subheader("Top Spending Categories")
            top_spends = spending_summary.sort_values(ascending=False).head(3)
            
            # Define icons for categories for a better visual appeal
            CATEGORY_ICONS = {
                "Bills & Utilities": "💡", "Shopping": "🛍️", "Entertainment": "🎬",
                "Food & Dining": "🍔", "Groceries": "🛒", "Transport": "🚗",
                "Health & Wellness": "💊", "EMI": "📄", "Transfers": "💸",
                "Cash Withdrawal": "🏧", "Other": "❓"
            }

            kpi_cols = st.columns(len(top_spends))
            for i, (category, amount) in enumerate(top_spends.items()):
                with kpi_cols[i]:
                    with st.container(border=True):
                        icon = CATEGORY_ICONS.get(category, "💰") # Default icon
                        st.metric(label=f"{icon} {category}", value=f"₹{amount:,.0f}")
            # --- MODIFICATION END ---
            
            st.markdown("---") # Visual separator
            
            # Existing Charts
            chart1, chart2 = st.columns(2)
            with chart1:
                st.plotly_chart(create_spending_donut_chart(spending_summary), use_container_width=True)
            with chart2:
                st.plotly_chart(create_spending_bar_chart(spending_summary), use_container_width=True)
        else:
            st.info("Could not generate spending analysis. This may happen if there are no debit transactions or the AI categorizer failed.")

    with tab3:
        # (This tab remains unchanged)
        st.header("💡 AI-Powered Financial Recommendations")
        if GEMINI_ENABLED:
            score_tips, savings_tips = get_gemini_recommendations(raw_metrics, user_info, final_fis)
            rec1, rec2 = st.columns(2)
            with rec1:
                with st.container(border=True):
                    st.markdown("#### 🔹 Improve Your Financial Score")
                    st.markdown(score_tips if score_tips else "No specific tips generated.")
            with rec2:
                with st.container(border=True):
                    st.markdown("#### 🔹 Improve Your Savings")
                    st.markdown(savings_tips if savings_tips else "No specific tips generated.")
        else:
            st.warning("AI Recommendations are disabled as the Gemini API key is not configured in your Streamlit secrets.", icon="🔒")

# --- Initial Welcome Screen ---
else:
    # (This section remains unchanged)
    st.title("💸 AI-Powered Financial Inclusion Score Checker")
    if not GEMINI_ENABLED:
        st.warning("⚠️ Gemini API key not found. AI features will be disabled.", icon="🔒")

    st.markdown("""
    Welcome to your personal financial portfolio generator! This tool analyzes your bank statement to provide you with:
    - A **Financial Inclusion Score (FIS)**, an alternative credit score based on your cash flow.
    - A detailed **breakdown of your spending habits**.
    - **Personalized recommendations** from our AI to improve your financial health.

    **To get started:**
    1.  Enter your details in the sidebar on the left.
    2.  Upload a bank statement in either **CSV** or **PDF** format.
    3.  If your PDF is password-protected, enter the password.
    4.  Click the **"Generate My Financial Portfolio"** button!
    """)
    st.info("Your data is processed in memory and never stored.", icon="🛡️")