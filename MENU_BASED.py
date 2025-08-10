import streamlit as st
import pandas as pd
import numpy as np
import psutil
from PIL import Image
from twilio.rest import Client
import smtplib
from email.message import EmailMessage
from sklearn.linear_model import LinearRegression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import urllib.parse
import joblib
import fitz  # for PDF reading (PyMuPDF)
from wordcloud import WordCloud
from fuzzywuzzy import fuzz
import matplotlib.pyplot as plt
import os
from datetime import date
from textblob import TextBlob
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from googleapiclient.discovery import build
import urllib.parse

# Load Laptop Price Prediction model
model = joblib.load("rf_Model.pkl")


# ✅ Your API Key & Custom Search Engine ID
API_KEY = "AIzaSyAnLJtMcrN6U4Gvi9s2FiJMZYD0YFiuXHw"
CSE_ID = "a68169be9bfc64608"


# Twilio credentials
TWILIO_ACCOUNT_SID = "AC773e65ab8a1aa2bad0bd90e04c0bb3c5"
TWILIO_AUTH_TOKEN = "88409a426a2e2ec442369d37e21bbf37"
TWILIO_PHONE = "+16067087601"
TWILIO_WHATSAPP_SANDBOX_NUMBER = "whatsapp:+14155238886"

st.set_page_config(page_title="MenuBased Automation ML Toolbox", layout="centered")
st.title("🚀 MenuBased Automation & ML Project")

menu = [
    "WhatsApp", "WhatsApp via Web", "Send Email", "Send SMS via Twilio", "Make Call via Twilio",
    "Read RAM Usage", "Google Search (simulated)", "Post Tweet via Twitter" ,
    "Create Digital Image", "ML: Impute Missing Values in Y", "ML: Titanic Prediction",
    "AI-Powered Resume Analyzer & Job Matcher", "Laptop Price Prediction","Student Result Predictor",
    "Electricity Usage Tracker","Text Sentiment Analyzer","Salary Predictor","List vs Tuple","Data Imputation","dropped weight",
    "initializers blog","optimizers blog","activation pooling relation","LLm model","mini llm model"
]
choice = st.sidebar.selectbox("Select a module", menu)


# -----------Google Search -----------

# Function to call Google Search API
def google_search(query, api_key, cse_id, num=10, site=None, filetype=None):
    full_query = query
    if site:
        full_query += f" site:{site}"
    if filetype:
        full_query += f" filetype:{filetype}"
    
    service = build("customsearch", "v1", developerKey=api_key)
    res = service.cse().list(q=full_query, cx=cse_id, num=num).execute()
    results = []
    for item in res.get("items", []):
        parsed_url = urllib.parse.urlparse(item.get("link"))
        favicon = f"{parsed_url.scheme}://{parsed_url.netloc}/favicon.ico"
        results.append({
            "title": item.get("title"),
            "link": item.get("link"),
            "snippet": item.get("snippet"),
            "favicon": favicon
        })
    return results

# -----------------------------------------
# 📦 Main Function to Run the Search Tool
# -----------------------------------------
def run_google_search_tool():
    st.title("🔍 AI-Powered Google Search with Export")

       # 📝 Input fields
    query = st.text_input("Search Google for:", placeholder="e.g. AI tools for resume analysis")
    site = st.text_input("Restrict to site (optional)", placeholder="e.g. geeksforgeeks.org")
    filetype = st.text_input("Filter by filetype (optional)", placeholder="e.g. pdf, docx")
    num_results = st.slider("Number of results", 1, 20, 10)

    # 🔍 Start Search
    if st.button("Search") and query:
        with st.spinner("Searching..."):
            try:
                results = google_search(query, API_KEY, CSE_ID, num_results, site, filetype)
                st.success(f"Found {len(results)} results")

                # Display results
                df = pd.DataFrame(results)
                for i, row in df.iterrows():
                    col1, col2 = st.columns([1, 10])
                    with col1:
                        st.image(row["favicon"], width=32)
                    with col2:
                        st.markdown(f"### {i+1}. [{row['title']}]({row['link']})")
                        st.write(row["snippet"])
                    st.markdown("---")

                # 📄 Export as CSV
                csv = df[["title", "link", "snippet"]].to_csv(index=False)
                st.download_button("📥 Download Results as CSV", csv, "google_results.csv", "text/csv")

            except Exception as e:
                st.error(f"❌ Error: {e}")


# -----------Salary Predictor -----------

def salary_predictor():
    # -------------------------
    # Page Setup
    # -------------------------
    st.title("💼 Advanced Salary Predictor")
    st.header("💼 AI-Powered Salary Prediction App")
    st.write("🔍 Estimate your salary based on experience, education, and skills!")

    # -------------------------
    # Model Training
    # -------------------------
    MODEL_PATH = "updated_salary_model.pkl"

    if not os.path.exists(MODEL_PATH):
        # Create dummy dataset
        np.random.seed(42)
        n_samples = 200

        data = pd.DataFrame({
            "experience": np.random.randint(0, 31, n_samples),
            "education": np.random.choice(["High School", "Bachelor's", "Master's", "PhD"], n_samples),
            "skill_score": np.random.randint(0, 11, n_samples),
            "company_size": np.random.choice(["Small", "Medium", "Large"], n_samples),
        })

        # Salary logic
        base_salary = 100000  # ₹1L base

        education_map = {
            "High School": 0,
            "Bachelor's": 1,
            "Master's": 2,
            "PhD": 3
        }

        company_map = {
            "Small": 0,
            "Medium": 1,
            "Large": 2
        }

        data["salary"] = (
            base_salary +
            data["experience"] * 100000 +
            data["skill_score"] * 200000 +
            data["education"].map(education_map) * 300000 +
            data["company_size"].map(company_map) * 300000 +
            np.random.randint(-20000, 20000, size=n_samples)  # random noise
        )

        # Train model
        X = data.drop("salary", axis=1)
        y = data["salary"]

        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(drop='first'), ["education", "company_size"])
        ], remainder='passthrough')

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", LinearRegression())
        ])

        pipeline.fit(X, y)
        joblib.dump(pipeline, MODEL_PATH)

    # -------------------------
    # Load Model
    # -------------------------
    model = joblib.load(MODEL_PATH)

    # -------------------------
    # User Input
    # -------------------------
    st.subheader("📥 Input your profile")

    experience = st.slider("Years of Experience", 0, 30, 1)
    education = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's", "PhD"])
    skill_score = st.slider("Technical Skill Score (0–10)", 0, 10, 5)
    company_size = st.selectbox("Company Size", ["Small", "Medium", "Large"])

    user_input = pd.DataFrame([{
        "experience": experience,
        "education": education,
        "skill_score": skill_score,
        "company_size": company_size
    }])

    # -------------------------
    # Predict & Output
    # -------------------------
    if st.button("💰 Predict My Salary"):
        predicted_salary = model.predict(user_input)[0]
        monthly_salary = predicted_salary / 12

        st.success(
            f"🧾 **Estimated Salary:** ₹ {int(predicted_salary):,} / year "
            f"(₹ {int(monthly_salary):,} / month)"
        )
        st.balloons()



# -----------Sentiment Analyze -----------


def analyze_sentiment(text):
    st.header("🧠 Advanced Text Sentiment Analyzer")
    blob = TextBlob(text)
    sentiment = blob.sentiment.polarity

    st.write(f"**Sentiment Polarity Score:** `{sentiment:.2f}`")

    # Classify into 6 emotional categories
    if sentiment >= 0.7:
        st.success("🥳 **Very Happy**")
        st.image("https://media.giphy.com/media/5GoVLqeAOo6PK/giphy.gif", caption="So Joyful!")
    elif 0.3 <= sentiment < 0.7:
        st.success("😊 **Happy**")
        st.image("https://media.giphy.com/media/yoJC2Olx0ekMy2nX7W/giphy.gif", caption="Feeling Positive!")
    elif 0.05 <= sentiment < 0.3:
        st.info("🙂 **Slightly Positive**")
        st.image("https://media.giphy.com/media/xT0xeJpnrWC4XWblEk/giphy.gif", caption="Optimistic")
    elif -0.05 < sentiment < 0.05:
        st.warning("😐 **Neutral**")
        st.image("https://media.giphy.com/media/l0MYt5jPR6QX5pnqM/giphy.gif", caption="Just Neutral...")
    elif -0.3 <= sentiment <= -0.05:
        st.error("🙁 **Slightly Negative**")
        st.image("https://media.giphy.com/media/3og0IPxMM0erATueVW/giphy.gif", caption="A little down.")
    elif -0.7 <= sentiment < -0.3:
        st.error("😠 **Angry / Negative**")
        st.image("https://media.giphy.com/media/26ufdipQqU2lhNA4g/giphy.gif", caption="Frustrated!")
    else:
        st.error("😭 **Very Negative / Upset**")
        st.image("https://media.giphy.com/media/9Y5BbDSkSTiY8/giphy.gif", caption="Deeply Sad")

    st.balloons()



# -----------electricity_bill_predictor -----------


def electricity_bill_predictor():
    
    st.header("⚡ Smart Electricity Bill Predictor (From Appliance Hours)")


    # -----------------------------
    # Appliance Power Ratings (kW)
    # -----------------------------
    appliance_power = {
        "AC": 1.5,
        "Fridge": 0.2,
        "Washing Machine": 0.5,
        "TV": 0.1,
        "Fan": 0.07,
        "Light (LED)": 0.01
    }

    COST_PER_KWH = 10

    # -----------------------------
    # Session state to store data
    # -----------------------------
    if "usage_data" not in st.session_state:
        st.session_state.usage_data = []

    # -----------------------------
    # Daily Input Form
    # -----------------------------
    st.subheader("📝 Enter Appliance Usage for Today")

    with st.form("usage_form"):
        usage_date = st.date_input("Select Date", date.today())

        hours = {}
        for app in appliance_power:
            hours[app] = st.number_input(f"{app} - Hours Used", min_value=0.0, max_value=24.0, step=0.5, key=app)

        submitted = st.form_submit_button("Add Today's Usage")
        if submitted:
            total_kwh = sum(hours[app] * appliance_power[app] for app in appliance_power)
            total_cost = total_kwh * COST_PER_KWH

            st.session_state.usage_data.append({
                "Date": str(usage_date),
                "TotalEnergy": total_kwh,
                "DailyBill": total_cost
            })
            st.success(f"✅ Added {usage_date}: {total_kwh:.2f} kWh → ₹{total_cost:.2f}")

    # -----------------------------
    # Show Entered Data
    # -----------------------------
    if st.session_state.usage_data:
        df = pd.DataFrame(st.session_state.usage_data)
        df = df.drop_duplicates(subset="Date").sort_values("Date")
        df["DayIndex"] = range(len(df))

        st.subheader("📊 Usage History")
        st.dataframe(df[["Date", "TotalEnergy", "DailyBill"]])

        # -----------------------------
        # Train and Predict
        # -----------------------------
        if len(df) >= 5:
            st.subheader("🔮 Predicted Bill (Next 30 Days)")
            model = LinearRegression()
            X = df[["DayIndex"]]
            y = df["DailyBill"]
            model.fit(X, y)

            future_days = pd.DataFrame({"DayIndex": list(range(len(df), len(df) + 30))})
            predicted = model.predict(future_days)
            total_predicted = predicted.sum()

            st.metric("📅 Predicted Monthly Bill", f"₹{total_predicted:.2f}")

            # Chart
            pred_df = pd.DataFrame({
                "Day": [f"Day {i+1}" for i in range(30)],
                "Predicted ₹": predicted
            })
            st.bar_chart(pred_df.set_index("Day"))
            st.balloons()

        else:
            st.info("ℹ️ Enter at least 5 days of data to see predictions.")



   


# ----------- student_result_predictor -----------

def student_result_predictor():
    

    st.title("🎓 Student Pass / Fail Predictor (Subject-wise)")
    st.write("Enter marks and attendance to check subject-wise and overall result. 🧠📊")

    # Form for student inputs
    with st.form("student_form"):
        st.subheader("📚 Subject Marks (out of 100)")
        maths = st.slider("Maths", 0, 100, 50)
        english = st.slider("English", 0, 100, 50)
        science = st.slider("Science", 0, 100, 50)
        sst = st.slider("SST", 0, 100, 50)
        hindi = st.slider("Hindi", 0, 100, 50)
        computer = st.slider("Computer", 0, 100, 50)

        st.subheader("📅 Attendance")
        attendance = st.slider("Attendance (%)", 0, 100, 80)

        submitted = st.form_submit_button("Predict Result 🎯")

    if submitted:
        subjects = {
            "Maths": maths,
            "English": english,
            "Science": science,
            "SST": sst,
            "Hindi": hindi,
            "Computer": computer
        }

        st.divider()
        st.subheader("📋 Subject-wise Result")

        passed_all_subjects = True
        for subject, mark in subjects.items():
            if mark >= 36:
                st.success(f"{subject}: ✅ Pass")
            else:
                st.error(f"{subject}: ❌ Fail")
                passed_all_subjects = False

        # Attendance Check
        st.divider()
        st.subheader("📅 Attendance Result")
        if attendance >= 40:
            st.success(f"Attendance: ✅ {attendance}% (Sufficient)")
            attendance_pass = True
        else:
            st.error(f"Attendance: ❌ {attendance}% (Insufficient)")
            attendance_pass = False

        # Total & Overall
        total = sum(subjects.values())
        percentage = total / 6

        st.divider()
        st.subheader("📊 Overall Result")

        st.write(f"**Total Marks**: {total}/600")
        st.write(f"**Percentage**: {percentage:.2f}%")

        if passed_all_subjects and attendance_pass:
            st.balloons()
            st.success("🎉 Final Result: ✅ Passed!")
            st.image("https://media.giphy.com/media/3oz8xKaR836UJOYeOc/giphy.gif", width=300)
            st.balloons()
        else:
            st.error("🚫 Final Result: ❌ Failed")
            st.image("https://media.giphy.com/media/3og0IPxMM0erATueVW/giphy.gif", width=300)


# ----------- WhatsApp via Web -----------
def whatsapp_module():
    st.header("📱 Send WhatsApp Message (via Web Redirect)")
    phone = st.text_input("Recipient Phone Number (with country code)", placeholder="+91XXXXXXXXXX")
    message = st.text_area("Message to Send")
    if st.button("Send WhatsApp Message"):
        if phone and message:
            phone_formatted = phone.replace("+", "").replace(" ", "")
            message_encoded = urllib.parse.quote(message)
            wa_url = f"https://wa.me/{phone_formatted}?text={message_encoded}"
            st.markdown(f"📲 [Click here to open WhatsApp chat and send message]({wa_url})", unsafe_allow_html=True)
            js = f"window.open('{wa_url}')"
            st.components.v1.html(f"<script>{js}</script>", height=0)
            st.success("WhatsApp message prepared! Check your browser.")
            st.balloons()
        else:
            st.warning("⚠️ Please enter both the phone number and the message.")

# ----------- Resume Analyzer -----------
def extract_text_from_pdf(uploaded_file):
    text = ""
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

def extract_skills(resume_text, skill_set):
    resume_text = resume_text.lower()
    return [skill for skill in skill_set if skill.lower() in resume_text]

def match_jobs(candidate_skills, jobs_df):
    matches = []
    for _, row in jobs_df.iterrows():
        job_skills = row["Skills"].split(", ")
        score = fuzz.token_set_ratio(candidate_skills, job_skills)
        matches.append((row["Job Title"], score, job_skills))
    return sorted(matches, key=lambda x: x[1], reverse=True)[:3]

def generate_wordcloud(text):
    return WordCloud(width=800, height=400, background_color="white").generate(text)

def resume_analyzer():
    st.header("📄 AI Resume Analyzer & Job Matcher")
    uploaded_file = st.file_uploader("Upload your resume (PDF only)", type=["pdf"])
    if uploaded_file:
        resume_text = extract_text_from_pdf(uploaded_file)
        st.subheader("Resume Text Preview")
        st.text_area("", resume_text[:1000] + "...", height=200)

        skill_db = ["Python", "Java", "Machine Learning", "Deep Learning", "SQL", "Data Analysis",
                    "Communication", "Leadership", "C++", "AWS", "Excel"]
        candidate_skills = extract_skills(resume_text, skill_db)
        st.subheader("🧠 Extracted Skills")
        st.write(candidate_skills)

        jobs_df = pd.DataFrame({
            "Job Title": ["Data Scientist", "Software Engineer", "ML Engineer"],
            "Skills": [
                "Python, SQL, Machine Learning, Data Analysis",
                "Java, C++, AWS, Communication",
                "Python, Deep Learning, TensorFlow, Leadership"
            ]
        })

        st.subheader("🔍 Top Job Matches")
        top_matches = match_jobs(candidate_skills, jobs_df)
        for title, score, skills in top_matches:
            st.markdown(f"**{title}** - Match Score: `{score}%`")
            st.markdown(f"_Required Skills_: {', '.join(skills)}")
            missing = set(skills) - set(candidate_skills)
            if missing:
                st.warning(f"Missing Skills: {', '.join(missing)}")
            else:
                st.success("You match all required skills!")

        st.subheader("📊 Skill Match Visualization")
        labels = ['Matched Skills', 'Missing Skills']
        values = [len(candidate_skills), len(set(skill_db) - set(candidate_skills))]
        fig, ax = plt.subplots()
        ax.pie(values, labels=labels, autopct='%1.1f%%')
        ax.axis('equal')
        st.pyplot(fig)

        st.subheader("☁️ Resume Word Cloud")
        wc = generate_wordcloud(resume_text)
        st.image(wc.to_array(), use_column_width=True)
        st.balloons()

# ----------- Laptop Price Prediction -----------
def laptop_price_predictor():
    st.title("💻 Laptop Price Prediction")
    st.write("Estimate price based on specs.")
    processor_speed = st.number_input("Processor Speed (GHz):", value=2.50, step=0.1)
    ram_size = st.number_input("RAM Size (GB):", value=8, step=4)
    storage_capacity = st.number_input("Storage (GB):", value=512, step=128)

    x = np.array([[processor_speed, ram_size, storage_capacity]])
    if st.button("Predict Price"):
        price = model.predict(x)[0]
        st.success(f"💰 Estimated Price: ₹{price:,.2f}")
        st.balloons()


# -----------Post Tweet via Twitter -----------


def twitter_module():
    st.header("🐦 Post to Twitter")

    tweet = st.text_area("Write your tweet (max 280 characters):", max_chars=280)

    if st.button("🚀 Send Tweet"):
        if tweet.strip():
            encoded = urllib.parse.quote(tweet)
            twitter_url = f"https://twitter.com/intent/tweet?text={encoded}"

            # ✅ Optional visible link
            st.markdown(f"📲 [Click here to open Twitter and post your tweet]({twitter_url})", unsafe_allow_html=True)

            # ✅ JavaScript auto-open in new tab
            js = f"window.open('{twitter_url}', '_blank')"
            st.components.v1.html(f"<script>{js}</script>", height=0)

            st.success("✅ Tweet prepared! Check your browser.")
            st.balloons()
        else:
            st.warning("⚠️ Please enter tweet text.")

# -----------tuple vs list ------------
def show_tuple_vs_list_comparison():
    st.header("📊 Tuple vs List in Python")

    st.markdown("""
    This table shows the **technical differences** between Python's `list` and `tuple`.
    """)

    data = {
        "Feature": [
            "Mutability",
            "Syntax",
            "Methods Available",
            "Performance (Speed)",
            "Memory Usage",
            "Hashable (can be dictionary key?)",
            "Use Case"
        ],
        "List": [
            "✅ Mutable – elements can be changed",
            "`[1, 2, 3]`",
            "`append()`, `remove()`, etc.",
            "Slower (due to mutability)",
            "More memory usage",
            "❌ Not hashable",
            "For dynamic data"
        ],
        "Tuple": [
            "❌ Immutable – elements cannot be changed",
            "`(1, 2, 3)`",
            "`count()`, `index()`",
            "Faster (due to immutability)",
            "Less memory usage",
            "✅ Hashable (if elements are hashable)",
            "For fixed/constant data"
        ]
    }

    df = pd.DataFrame(data)
    st.dataframe(df, use_container_width=True)

    st.markdown("### 🧪 Example Code")
    code = '''# List Example
my_list = [1, 2, 3]
my_list.append(4)  # ✅ Works

# Tuple Example
my_tuple = (1, 2, 3)
# my_tuple.append(4)  # ❌ Error: 'tuple' object has no attribute 'append'
'''
    st.code(code, language="python")


#--------Data Imputation Techniques---------


def data_imputation_section():
    import pandas as pd
    import numpy as np
    from sklearn.impute import SimpleImputer, KNNImputer
    import streamlit as st

    st.header("🧹 Data Imputation Techniques")

    uploaded_file = st.file_uploader("📤 Upload a CSV file for Imputation", type=["csv"], key="impute_csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("📋 Original Dataset with Missing Values")
        st.dataframe(df)

        st.write("🔍 Missing Value Summary:")
        st.dataframe(df.isnull().sum())

        impute_option = st.selectbox("🔧 Choose Imputation Technique", [
            "Drop rows with missing values",
            "Fill with Mean (numeric only)",
            "Fill with Median (numeric only)",
            "Fill with Mode",
            "KNN Imputation (numeric only)"
        ])

        df_copy = df.copy()

        try:
            if impute_option == "Drop rows with missing values":
                imputed_df = df_copy.dropna()

            elif impute_option == "Fill with Mean (numeric only)":
                num_cols = df_copy.select_dtypes(include=np.number).columns
                imputer = SimpleImputer(strategy='mean')
                df_copy[num_cols] = imputer.fit_transform(df_copy[num_cols])
                imputed_df = df_copy

            elif impute_option == "Fill with Median (numeric only)":
                num_cols = df_copy.select_dtypes(include=np.number).columns
                imputer = SimpleImputer(strategy='median')
                df_copy[num_cols] = imputer.fit_transform(df_copy[num_cols])
                imputed_df = df_copy

            elif impute_option == "Fill with Mode":
                imputer = SimpleImputer(strategy='most_frequent')
                imputed_df = pd.DataFrame(imputer.fit_transform(df_copy), columns=df_copy.columns)

            elif impute_option == "KNN Imputation (numeric only)":
                num_cols = df_copy.select_dtypes(include=np.number).columns
                knn_imputer = KNNImputer(n_neighbors=3)
                df_copy[num_cols] = knn_imputer.fit_transform(df_copy[num_cols])
                imputed_df = df_copy

            st.subheader("✅ Imputed Dataset")
            st.dataframe(imputed_df)

            # Download option
            csv = imputed_df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Cleaned CSV", csv, file_name="imputed_data.csv", mime='text/csv')

        except Exception as e:
            st.error(f"⚠️ Error during imputation: {e}")


#-------------weight---------------

def dropped_category_effect_section():
    
    import streamlit as st
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    st.header("🏷️ Effect of Dropped Category in One-Hot Encoding")

    uploaded_file = st.file_uploader("📤 Upload a CSV file with categorical data", type=["csv"], key="drop_cat")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("📋 Original Data")
        st.dataframe(df)

        # Select categorical column
        cat_cols = df.select_dtypes(include='object').columns.tolist()

        if not cat_cols:
            st.warning("⚠️ No categorical columns found.")
            return

        cat_column = st.selectbox("🔽 Select a categorical column for encoding", cat_cols)
        target_column = st.selectbox("🎯 Select target column (numeric)", df.select_dtypes(include='number').columns.tolist())

        if st.button("🚀 Analyze Effect"):
            # One-hot encoding with drop='first'
            ohe = OneHotEncoder(drop='first', sparse_output=False)
            transformed = ohe.fit_transform(df[[cat_column]])
            encoded_df = pd.DataFrame(transformed, columns=ohe.get_feature_names_out([cat_column]))

            # Combine with target column
            combined_df = pd.concat([encoded_df, df[[target_column]]], axis=1)

            st.subheader("🔄 One-Hot Encoded Data (First Category Dropped)")
            st.dataframe(combined_df)

            dropped_category = list(set(df[cat_column]) - set([c.split("_")[1] for c in encoded_df.columns]))
            st.info(f"📌 Dropped Category: **{dropped_category[0]}** (used as baseline)")

            # Linear Regression model to show weights
            X = encoded_df
            y = df[target_column]
            model = LinearRegression()
            model.fit(X, y)
            weights = model.coef_

            weight_df = pd.DataFrame({
                "Encoded Feature": encoded_df.columns,
                "Weight": weights
            })

            st.subheader("📊 Linear Regression Weights for Encoded Features")
            st.dataframe(weight_df)

            st.markdown(f"""
                > ℹ️ **Note:** The dropped category ('{dropped_category[0]}') acts as the **baseline**.  
                Its impact is absorbed in the model's intercept. Other weights are relative to this category.
            """)



#-----------------ml_initializers_blog-----------

def ml_initializers_blog():
    import streamlit as st

    st.title("🔢 Neural Network Weight Initializers - Explained")
    st.write("Weight initialization is a critical part of training deep neural networks. The right initialization speeds up training and leads to better models.")

    st.header("🤖 Why Initialization Matters?")
    st.markdown("""
    - Prevents vanishing or exploding gradients.
    - Speeds up convergence.
    - Gives a good starting point for optimization.
    """)

    st.header("🧠 Common Initializers and Their Use Cases")

    st.subheader("1. **Zeros Initialization**")
    st.code("W = np.zeros((input_dim, output_dim))", language="python")
    st.markdown("- All weights start at zero.\n- 🚫 Not used in practice for hidden layers (makes all neurons learn same thing).")

    st.subheader("2. **Random Initialization**")
    st.code("W = np.random.randn(input_dim, output_dim) * 0.01", language="python")
    st.markdown("- Adds randomness, but can still lead to vanishing/exploding gradients.\n- ✅ Better than zeros, but not ideal.")

    st.subheader("3. **Xavier/Glorot Initialization**")
    st.code("W ~ N(0, 1 / n_in)", language="python")
    st.markdown("- Best for **sigmoid** or **tanh** activations.\n- Balances weights to prevent vanishing gradients.\n- `torch.nn.init.xavier_uniform_`")

    st.subheader("4. **He Initialization**")
    st.code("W ~ N(0, 2 / n_in)", language="python")
    st.markdown("- Ideal for **ReLU** and its variants.\n- Prevents dying ReLU problem.\n- `torch.nn.init.kaiming_normal_`")

    st.subheader("5. **LeCun Initialization**")
    st.markdown("- Designed for **selu** activation functions.\n- Helps with self-normalizing networks.")

    st.header("🎯 Summary Table")

    st.markdown("""
    | Initializer       | Best For         | Use With Activation |
    |-------------------|------------------|----------------------|
    | Zeros             | Not Recommended  | -                    |
    | Random            | Simple Networks  | sigmoid, tanh        |
    | Xavier / Glorot   | Deep Networks    | sigmoid, tanh        |
    | He Initialization | Deep, ReLU       | ReLU, LeakyReLU      |
    | LeCun             | Self-normalizing | SELU                 |
    """)

    st.success("ℹ Tip: Use `He` for ReLU and `Xavier` for Sigmoid/Tanh for best results.")

    st.header("📚 References")
    st.markdown("""
    - [Deep Learning Book by Ian Goodfellow](https://www.deeplearningbook.org/)
    - [PyTorch Weight Init Docs](https://pytorch.org/docs/stable/nn.init.html)
    - [Keras Initializers](https://keras.io/api/layers/initializers/)
    """)

#---------ml_optimizers_blog-----------

def ml_optimizers_blog():
    import streamlit as st

    st.title("⚙️ Optimizers in Machine Learning - Explained")
    st.write("Optimizers adjust weights during training to reduce error. They control how your model learns.")

    st.header("🤔 Why Are Optimizers Important?")
    st.markdown("""
    - Optimize loss function efficiently
    - Speed up training time
    - Improve model accuracy
    - Prevent overfitting or underfitting
    """)

    st.header("🚀 Common Optimizers & Use Cases")

    st.subheader("1. **Gradient Descent (Batch GD)**")
    st.markdown("""
    - Updates weights after looking at **entire dataset**
    - ✅ Best when data is small
    - ❌ Slow for large datasets
    """)

    st.subheader("2. **Stochastic Gradient Descent (SGD)**")
    st.markdown("""
    - Updates weights after **each data point**
    - ✅ Good for large datasets
    - ❌ High variance in updates (zig-zag path)
    """)

    st.subheader("3. **Mini-Batch Gradient Descent**")
    st.markdown("""
    - Hybrid of Batch + SGD
    - ✅ Faster and more stable than SGD
    """)

    st.subheader("4. **Momentum Optimizer**")
    st.markdown("""
    - Remembers past gradients for smoother updates
    - ✅ Avoids local minima
    - 🔧 `optimizer = SGD(momentum=0.9)`
    """)

    st.subheader("5. **AdaGrad**")
    st.markdown("""
    - Adapts learning rate based on parameters
    - ✅ Great for sparse data (NLP, recommendation)
    - ❌ Learning rate decreases too much
    """)

    st.subheader("6. **RMSProp**")
    st.markdown("""
    - Fixes AdaGrad’s decaying learning rate
    - ✅ Best for **RNNs** and non-stationary data
    """)

    st.subheader("7. **Adam (Adaptive Moment Estimation)**")
    st.markdown("""
    - Combines Momentum + RMSProp
    - ✅ Most commonly used optimizer
    - 🔧 Use in almost all DL models
    - 🔥 Best for: CNNs, RNNs, Transformers, etc.
    """)

    st.subheader("8. **AdamW**")
    st.markdown("""
    - Version of Adam with correct weight decay
    - ✅ Used in modern models like BERT
    """)

    st.header("📊 Comparison Table")

    st.markdown("""
    | Optimizer   | Best For              | Pros                      | Cons                     |
    |-------------|-----------------------|----------------------------|--------------------------|
    | GD          | Small datasets        | Simple                    | Very slow on big data    |
    | SGD         | Large datasets        | Faster than GD            | Noisy updates            |
    | Mini-Batch  | General use           | Balanced                  | Needs tuning batch size  |
    | Momentum    | Local minima problems | Smooth convergence        | Needs momentum param     |
    | AdaGrad     | Sparse data           | Adapts learning rate      | Too aggressive decay     |
    | RMSProp     | RNNs, online data     | Stabilizes learning rate  | Needs tuning             |
    | Adam        | General DL models     | Fast & stable             | Slightly complex math    |
    | AdamW       | Transformers          | Proper weight decay       | Relatively new           |
    """)

    st.success("📌 Tip: Use **Adam** by default for most deep learning tasks. Use **SGD + Momentum** for high control.")

    st.header("📚 References")
    st.markdown("""
    - [CS231n: Optimization](http://cs231n.github.io/neural-networks-3/)
    - [PyTorch Optimizers](https://pytorch.org/docs/stable/optim.html)
    - [Keras Optimizers](https://keras.io/api/optimizers/)
    """)
#--------------activation_pooling_relation---------
def activation_pooling_relation():
    import streamlit as st

    st.title("⚡ Activation Function vs Pooling Techniques")
    st.write("Understand which activation functions work best with which pooling methods in deep learning models.")

    st.header("🔢 Common Activation Functions")

    st.markdown("""
    - **ReLU (Rectified Linear Unit)**: Most common, works well in CNNs.
    - **Leaky ReLU**: Fixes dying ReLU problem by allowing small gradient for negative inputs.
    - **Sigmoid**: Used in binary classification, outputs between 0 and 1.
    - **Tanh**: Outputs between -1 and 1, better than sigmoid sometimes.
    - **Softmax**: Used in the final layer of multi-class classification.
    """)

    st.header("📥 Common Pooling Methods")

    st.markdown("""
    - **Max Pooling**: Takes the maximum value in a region. Keeps strongest activation.
    - **Average Pooling**: Takes average of values in a region. Smoother representation.
    - **Global Max/Average Pooling**: Pool entire feature map into one value.
    """)

    st.header("🔗 Which Activation Works With Which Pooling?")

    st.markdown("""
    | Activation Function | Works Well With | Why? |
    |---------------------|----------------|------|
    | **ReLU**            | Max Pooling    | Keeps strong positive activations |
    | **Leaky ReLU**      | Max Pooling    | Keeps more info, handles negatives |
    | **Sigmoid**         | Avg Pooling    | Smooth outputs, avoids losing information |
    | **Tanh**            | Avg Pooling    | Similar to sigmoid, better gradient flow |
    | **Softmax**         | Global Avg     | Used after final conv layer before prediction |
    """)

    st.success("📌 Tip: In CNNs, use **ReLU + Max Pooling** by default. For smoother features, **Tanh + Avg Pooling** also works.")

    st.header("📚 Real Use Cases")

    st.markdown("""
    - 🧠 **Image Classification** (e.g., ResNet): ReLU + Max Pooling
    - 🤖 **Autoencoders**: Tanh + Avg Pooling
    - 🎞️ **Video Classification**: Leaky ReLU + Max Pooling
    - 🩺 **Medical Imaging**: Sigmoid/Tanh + Avg Pooling for smooth grad flow
    """)

    st.header("🔬 Experiment Hint")
    st.markdown("Try building a small CNN and compare `ReLU+Max` vs `Tanh+Avg` on the same data.")

    st.header("📎 References")
    st.markdown("""
    - [Stanford CS231n](http://cs231n.github.io/convolutional-networks/)
    - [Keras Docs - Pooling Layers](https://keras.io/api/layers/pooling_layers/)
    - [Activation Functions Explained](https://machinelearningmastery.com/choose-an-activation-function-for-deep-learning/)
    """)

#---------llm model----------

def explore_llm_models():
    import streamlit as st

    st.title("🧠 Explore & Simulate Your Own LLM (Large Language Model)")

    st.header("🔍 1. Example LLM: Meta's LLaMA 3")

    st.markdown("""
    - **Name**: LLaMA 3 (Meta)
    - **Architecture**: Transformer Decoder
    - **Model Sizes**:
        - LLaMA 3-8B: 8 Billion Parameters
        - LLaMA 3-70B: 70 Billion Parameters
    - **Layers**: 80 Transformer decoder layers (for 70B)
    - **Hidden Size**: 8192
    - **Attention Heads**: 64
    - **Context Length**: 8K (can go to 32K)
    - **Activation Function**: SwiGLU (Swish + GLU)
    - **Tokenizer**: Byte Pair Encoding (BPE)

    📎 [LLaMA 3 Paper](https://arxiv.org/abs/2403.12643)
    """)

    st.header("🌐 2. Try an LLM API (like DeepSeek, OpenAI, Mistral)")

    st.markdown("""
    - **OpenAI GPT API**: https://platform.openai.com/docs/api-reference
    - **DeepSeek LLM**: https://platform.deepseek.com
    - **Mistral AI**: https://docs.mistral.ai
    - **Anthropic Claude**: https://docs.anthropic.com
    - **Google Gemini**: https://ai.google.dev/

    👉 You can connect these APIs using `requests` module in Python to send prompts and receive responses.
    """)

    st.header("🛠️ 3. Simulate Your Own LLM Architecture")

    st.markdown("Here is a toy LLM structure for education/demo purposes:")

    st.code("""
Layers = 4
Neurons per Layer = 128
Activation = GELU
Embedding Dim = 256
Output = Softmax (Vocabulary prediction)
    """, language="python")

    st.success("📌 You can build a small LLM using PyTorch or TensorFlow by stacking Transformer blocks.")

    st.header("🧪 Bonus: Simple Transformer Block Structure")

    st.code('''
class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x
    ''', language="python")

    st.info("This is the core structure of LLMs like GPT, LLaMA, DeepSeek, etc.")

    st.header("📎 Useful Links")
    st.markdown("""
    - [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
    - [HuggingFace Transformers](https://huggingface.co/docs/transformers/index)
    - [Build GPT from Scratch (YouTube - Andrej Karpathy)](https://www.youtube.com/watch?v=kCc8FmEb1nY)
    """)

    st.balloons()

#-------------small llm model-------
def mini_llm_generator():
    import streamlit as st
    import torch
    import torch.nn as nn
    from transformers import BertTokenizer

    class MiniLLM(nn.Module):
        def __init__(self, vocab_size, embedding_dim, hidden_dim):
            super(MiniLLM, self).__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
            self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
            self.fc = nn.Linear(hidden_dim, vocab_size)

        def forward(self, input_ids):
            x = self.embedding(input_ids)
            x, _ = self.lstm(x)
            x = self.fc(x)
            return x

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    vocab_size = tokenizer.vocab_size
    embedding_dim = 64
    hidden_dim = 128
    model = MiniLLM(vocab_size, embedding_dim, hidden_dim)
    model.eval()

    def generate_text(prompt, model, tokenizer, max_length=20):
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        for _ in range(max_length):
            with torch.no_grad():
                outputs = model(input_ids)
            next_token_logits = outputs[:, -1, :]
            next_token_id = torch.argmax(next_token_logits, dim=-1)
            input_ids = torch.cat([input_ids, next_token_id.unsqueeze(0)], dim=1)
        return tokenizer.decode(input_ids[0], skip_special_tokens=True)

    st.subheader("🧠 Mini LLM Text Generator")
    prompt = st.text_input("✍️ Enter your prompt", value="India is a")
    max_len = st.slider("🔢 Max tokens to generate", 5, 50, 20)

    if st.button("🚀 Generate Text"):
        with st.spinner("Generating..."):
            output = generate_text(prompt, model, tokenizer, max_length=max_len)
            st.success("✅ Text Generated Successfully!")
            st.markdown("### 📄 Output:")
            st.write(output)




# ----------- Conditional Logic -----------
if choice == "WhatsApp":
    st.header("📲 Send WhatsApp Message via Twilio Sandbox")
    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    to_number = st.text_input("Enter recipient WhatsApp number (joined Sandbox)", placeholder="+91XXXXXXXXXX")
    message_text = st.text_area("Enter your message here")
    if st.button("Send WhatsApp Message"):
        if to_number and message_text:
            try:
                message = client.messages.create(
                    from_=TWILIO_WHATSAPP_SANDBOX_NUMBER,
                    body=message_text,
                    to=f"whatsapp:{to_number}"
                )
                st.success(f"✅ Message sent successfully! SID: {message.sid}")
                st.balloons()
            except Exception as e:
                st.error(f"❌ Failed: {e}")







elif choice == "WhatsApp via Web":
    whatsapp_module()

elif choice == "Send Email":
    st.header("📧 Send Email")
    sender = st.text_input("Your Gmail")
    password = st.text_input("App Password", type="password")
    receiver = st.text_input("To Email")
    subject = st.text_input("Subject")
    body = st.text_area("Body")
    if st.button("Send Email"):
        try:
            msg = EmailMessage()
            msg["From"] = sender
            msg["To"] = receiver
            msg["Subject"] = subject
            msg.set_content(body)
            server = smtplib.SMTP("smtp.gmail.com", 587)
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)
            server.quit()
            st.success("Email sent!")
            st.balloons()
        except Exception as e:
            st.error(f"Email Error: {e}")

elif choice == "Send SMS via Twilio":
    st.header("Send SMS via Twilio")
    sms_to = st.text_input("Recipient Number")
    sms_msg = st.text_area("Message")
    if st.button("Send SMS"):
        try:
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            message = client.messages.create(body=sms_msg, from_=TWILIO_PHONE, to=sms_to)
            st.success(f"SMS sent! SID: {message.sid}")
            st.balloons()
        except Exception as e:
            st.error(f"Error: {e}")

elif choice == "Make Call via Twilio":
    st.header("Make Call via Twilio")
    call_to = st.text_input("Phone Number")
    if st.button("Make Call"):
        try:
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            call = client.calls.create(
                twiml='<Response><Say>This is a call from your app.</Say></Response>',
                from_=TWILIO_PHONE,
                to=call_to
            )
            st.success(f"Call initiated. SID: {call.sid}")
            st.balloons()
        except Exception as e:
            st.error(f"Error: {e}")

elif choice == "Read RAM Usage":
    if st.button("Check RAM"):
        mem = psutil.virtual_memory()
        st.write(f"Total: {mem.total // (1024**2)} MB")
        st.write(f"Used: {mem.used // (1024**2)} MB")
        st.write(f"Free: {mem.available // (1024**2)} MB")
        st.write(f"Usage: {mem.percent}%")
        st.balloons()

elif choice == "Google Search (simulated)":
    run_google_search_tool()

elif choice == "Create Digital Image":
    width = st.slider("Width", 64, 512, 256)
    height = st.slider("Height", 64, 512, 256)
    if st.button("Generate"):
        img_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        st.image(img, caption="Generated Image")
        st.balloons()

elif choice == "ML: Impute Missing Values in Y":
    uploaded = st.file_uploader("Upload CSV with 'Y'", type="csv")
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df)
        method = st.selectbox("Method", ["Mean", "Median", "Most Frequent", "KNN", "Linear Regression"])
        if st.button("Impute"):
            X = df.drop("Y", axis=1)
            y = df["Y"]
            df_new = df.copy()
            if method in ["Mean", "Median", "Most Frequent"]:
                imp = SimpleImputer(strategy=method.lower() if method != "Most Frequent" else "most_frequent")
                df_new["Y"] = imp.fit_transform(y.values.reshape(-1, 1))
            elif method == "KNN":
                df_new = pd.DataFrame(KNNImputer(n_neighbors=3).fit_transform(df), columns=df.columns)
            elif method == "Linear Regression":
                not_null = df["Y"].notnull()
                model_lr = LinearRegression()
                model_lr.fit(X[not_null], y[not_null])
                df_new.loc[~not_null, "Y"] = model_lr.predict(X[~not_null])
            st.dataframe(df_new)

elif choice == "ML: Titanic Prediction":
    file = st.file_uploader("Upload Titanic CSV", type="csv")
    if file:
        df = pd.read_csv(file)
        df_num = df.select_dtypes(include=np.number)
        if "Survived" in df_num.columns:
            X = df_num.drop("Survived", axis=1)
            y = df_num["Survived"]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
            model = RandomForestClassifier().fit(X_train, y_train)
            st.write("Accuracy:", model.score(X_test, y_test))
            st.write("Prediction on test:", model.predict(X_test.head()))
        else:
            st.warning("Column 'Survived' missing.")

elif choice == "AI-Powered Resume Analyzer & Job Matcher":
    resume_analyzer()

elif choice == "Laptop Price Prediction":
    laptop_price_predictor()

elif choice == "Student Result Predictor":
    student_result_predictor()


elif choice == "Electricity Usage Tracker":
    electricity_bill_predictor()

elif choice == "Text Sentiment Analyzer":
    # Text input
    text_input = st.text_area("Enter your text here:")

    # Button logic
    if st.button("Analyze Sentiment"):
        if text_input:
            analyze_sentiment(text_input)
        else:
            st.warning("⚠️ Please enter some text first!")

elif choice == "Salary Predictor":
    salary_predictor()

elif choice == "Post Tweet via Twitter":
    twitter_module()


elif choice == "List vs Tuple":
    show_tuple_vs_list_comparison()


elif choice == "Data Imputation":
    data_imputation_section()

elif choice == "dropped weight":
    dropped_category_effect_section()

elif choice == "initializers blog":
     ml_initializers_blog()

elif choice == "optimizers blog":
      ml_optimizers_blog()

elif choice == "activation pooling relation":
      activation_pooling_relation()

elif choice == "LLm model":
      explore_llm_models()
elif choice == "mini llm model":
     mini_llm_generator()

st.markdown("---")
st.caption("Built with ❤️ by Shivam Sharma| Modules: WhatsApp, Email, SMS, Resume, Laptop ML & More")
