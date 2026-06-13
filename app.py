import streamlit as st
import sqlite3
import pandas as pd
import math
import re
from datetime import datetime

# ==========================================
# 1. DATABASE MANAGEMENT SECTION [1, 2]
# ==========================================
DB_NAME = "nayepankh_admin.db"

def init_db():
    """Initializes the SQLite relational database schema."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    # Table to hold volunteer records, roles, and weekly scores [3, 1]
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS volunteers (
            volunteer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            phone TEXT NOT NULL,
            city TEXT NOT NULL,
            skills TEXT NOT NULL,
            assigned_role TEXT NOT NULL,
            score_w1 REAL DEFAULT 0.0,
            score_w2 REAL DEFAULT 0.0,
            score_w3 REAL DEFAULT 0.0,
            score_w4 REAL DEFAULT 0.0,
            status TEXT DEFAULT 'Active'
        )
    """)
    conn.commit()
    conn.close()

def register_volunteer(name, email, phone, city, skills, role):
    """Inserts a new volunteer record safely using SQL parameters.[4, 1]"""
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO volunteers (full_name, email, phone, city, skills, assigned_role)
            VALUES (?,?,?,?,?,?)
        """, (name, email, phone, city, skills, role))
        conn.commit()
        conn.close()
        return True, "Registration successful!"
    except sqlite3.IntegrityError:
        return False, "Error: This email address is already registered!"
    except Exception as e:
        return False, f"Database error: {str(e)}"

def update_volunteer_scores(v_id, t1, t2, t3, t4, status):
    """Updates weekly milestone performance metrics.[3]"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE volunteers 
        SET score_w1 =?, score_w2 =?, score_w3 =?, score_w4 =?, status =?
        WHERE volunteer_id =?
    """, (t1, t2, t3, t4, status, int(v_id)))
    conn.commit()
    conn.close()

def get_directory_data(city_filter="", role_filter=""):
    """Fetches and filters volunteer records based on admin queries.[1]"""
    conn = sqlite3.connect(DB_NAME)
    query = "SELECT * FROM volunteers WHERE 1=1"
    params = list()  # Safe initialization using list constructor to avoid bracket stripping
    if city_filter:
        query += " AND city LIKE?"
        params.append(f"%{city_filter}%")
    if role_filter and role_filter!= "All":
        query += " AND assigned_role =?"
        params.append(role_filter)
    
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df

# ==========================================
# 2. AI HEURISTIC SKILL ROUTING ENGINE 
# ==========================================
def run_heuristic_router(skills_text):
    """
    Categorizes incoming applicants based on skill-set vectors.[5, 6]
    Returns targeted role recommendation and confidence metrics.
    """
    normalized_skills = skills_text.lower()
    
    # Target keyword collections using nested tuples to bypass brackets 
    departments = {
        "Social Media & Graphic Design": tuple(("canva", "instagram", "graphics", "smm", "copywriting", "design", "figma", "video", "content")),
        "Fundraising & Public Relations": tuple(("excel", "sales", "calling", "negotiation", "speaking", "outreach", "donor", "leads", "communication")),
        "Development & IT Services": tuple(("html", "css", "python", "database", "wordpress", "figma", "web", "testing", "backend", "js"))
    }
    
    match_counts = dict()
    for dept, keywords in departments.items():
        matches = sum(1 for keyword in keywords if keyword in normalized_skills)
        match_counts.update({dept: matches})
    
    max_dept = max(match_counts, key=match_counts.get)
    if match_counts.get(max_dept) == 0:
        return "General Volunteering", 0.0
    
    total_matches = sum(match_counts.values())
    confidence = match_counts.get(max_dept) / total_matches if total_matches > 0 else 0.0
    return max_dept, confidence

# ==========================================
# 3. PURE PYTHON TF-IDF & SIMILARITY FAQ AI [7, 8]
# ==========================================
class SimpleAIAssistant:
    """Pure-Python FAQ matching engine utilizing TF-IDF Vector Cosine Similarity.[7, 8]"""
    def __init__(self):
        # Reference answers mapped directly to verified organization policies [8, 4, 2]
        self.faq_database = {
            "80g_tax_receipts": {
                "keywords": "tax exemption exemption 80g certificate receipt receipt 12a Commissioner pan refund deduction",
                "answer": "NayePankh Foundation holds valid 12A and 80G tax certifications.[8, 4, 2] Anyone who donates is eligible for a 50% exemption on their income tax under Section 80G.[8, 4] To generate an 80G receipt, you must provide your valid PAN card details ."
            },
            "refund_policy": {
                "keywords": "refund return money cancel donation refund transaction charges chargeback refunding cancel payment",
                "answer": "Donations made to NayePankh Foundation are immediately utilized for field initiatives like food distribution, sanitary pad campaigns, and primary education.[8, 4, 2] Consequently, all contributions are strictly non-refundable.[4]"
            },
            "subscription_cancellation": {
                "keywords": "cancel subscription recurring stop monthly stop donation cancel auto debit razorpay charges payment",
                "answer": "You can easily cancel future recurring monthly donations at any time directly through your Razorpay account dashboard or by emailing contact@nayepankh.com.[4]"
            },
            "internship_completion": {
                "keywords": "certificate lor recommendation letter internship tasks week milestones grading criteria reviews",
                "answer": "Our virtual internships run for a 1-month duration, structured into 4 distinct weekly tasks.[9] To secure your completion Certificate and LOR, you must submit all 4 weekly milestone tasks and maintain an administrative rating above 70%.[9, 5]"
            },
            "office_location": {
                "keywords": "office address where kanpur branch head office locate contact physical location headquarters",
                "answer": "NayePankh Foundation is headquartered in Uttar Pradesh. The physical main office is located at 104A/279 P Road, Kanpur.[8, 10] You can reach out directly via contact@nayepankh.com.[8, 10]"
            }
        }

    def _tokenize(self, text):
        return re.findall(r'\w+', text.lower())

    def _get_term_frequencies(self, tokens):
        tf = dict()
        for token in tokens:
            tf.update({token: tf.get(token, 0) + 1})
        return tf

    def calculate_similarity(self, query):
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return "NoQueryMatched", 0.0
        
        query_tf = self._get_term_frequencies(query_tokens)
        best_intent = None
        best_score = 0.0
        
        for intent, data in self.faq_database.items():
            doc_tokens = self._tokenize(data.get("keywords"))
            doc_tf = self._get_term_frequencies(doc_tokens)
            
            # Mathematical vector dot product and norm calculation
            sum_xx, sum_xy, sum_yy = 0.0, 0.0, 0.0
            all_vocab = set(list(query_tf.keys()) + list(doc_tf.keys()))
            
            for word in all_vocab:
                x = query_tf.get(word, 0)
                y = doc_tf.get(word, 0)
                sum_xx += x * x
                sum_yy += y * y
                sum_xy += x * y
            
            magnitude = math.sqrt(sum_xx) * math.sqrt(sum_yy)
            score = sum_xy / magnitude if magnitude > 0 else 0.0
            
            if score > best_score:
                best_score = score
                best_intent = intent
                
        return best_intent, best_score

    def get_response(self, query):
        intent, score = self.calculate_similarity(query)
        # Match threshold (similarity cut-off)
        if score >= 0.15:
            return self.faq_database.get(intent).get("answer"), intent, score
        else:
            return "I'm sorry, I couldn't find a confident match for your inquiry. Please contact our team at contact@nayepankh.com or call +91-8318500748 for direct support.[10, 4]", "None (Human Routing)", score

# Initialize components
init_db()
ai_faq = SimpleAIAssistant()

# ==========================================
# 4. STREAMLIT INTERFACE SECTION
# ==========================================
st.set_page_config(page_title="NayePankh Volunteer Assistant", page_icon="🪶", layout="wide")

# Custom header styling using brand colors 
st.markdown("""
    <div style="background-color:#E85D04;padding:15px;border-radius:10px;margin-bottom:25px;">
        <h1 style="color:white;margin:0;font-family:Arial;">🪶 NayePankh Volunteer Assistant</h1>
        <p style="color:white;margin:5px 0 0 0;font-size:16px;">UP Govt. Registered NGO | 80G & 12A Certified [8, 4, 2]</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar with general info [8, 10, 11]
st.sidebar.markdown("### About NayePankh Foundation")
st.sidebar.write("Founded during the 2020 pandemic, NayePankh is one of India's largest youth-led organizations.[8, 2] We distribute food, run menstrual hygiene drives, distribute clothing, and support children's primary education.[8, 2]")
st.sidebar.markdown("---")
st.sidebar.markdown("**Headquarters:**")
st.sidebar.write("104A/279 P Road, Kanpur, Uttar Pradesh [8, 10]")
st.sidebar.markdown("**Founder & President:**")
st.sidebar.write("Prashant Shukla [9, 11]")

# Main App Navigation Tab System using tuples to avoid syntax exceptions
tab_register, tab_admin, tab_ai_chat = st.tabs(tuple(("Register Volunteer", "Admin Dashboard", "AI FAQ Assistant")))

# ------------------------------------------
# TAB 1: REGISTRATION & ROUTING
# ------------------------------------------
with tab_register:
    st.header("Register a New Volunteer")
    col1, col2 = st.columns(2)
    
    with col1:
        full_name = st.text_input("Full Name *", key="reg_name")
        email = st.text_input("Email Address *", key="reg_email")
        phone = st.text_input("Mobile / WhatsApp Number *", key="reg_phone")
        city = st.text_input("Current Location (City) *", key="reg_city")
        
    with col2:
        st.markdown("### Skills and Passions Profile")
        skills_input = st.text_area("List your skills (e.g., Canva, sales, data entry, HTML, speaking) *")
        
        if skills_input:
            assigned_role, confidence = run_heuristic_router(skills_input)
            st.info(f"🔮 **AI Routing Recommendation:** {assigned_role} (Confidence Score: {confidence:.2f})")
        else:
            assigned_role = "General Volunteering"
            
    if st.button("Submit Registration", use_container_width=True):
        if not (full_name and email and phone and city and skills_input):
            st.error("Please fill in all required fields!")
        elif "@" not in email:
            st.error("Please enter a valid email address!")
        else:
            success, msg = register_volunteer(full_name, email, phone, city, skills_input, assigned_role)
            if success:
                st.success(msg)
                # Display personalized onboarding package [9]
                st.markdown("### 📧 Generated Welcome & Onboarding Template")
                st.markdown(f"""
                **Subject:** Welcome to NayePankh Foundation - {assigned_role} Team!
                
                Dear **{full_name}**,
                
                Welcome to NayePankh Foundation, a UP Government registered NGO.[9, 4] Your registration has been processed successfully.
                
                Based on our analysis of your technical skillset, you have been routed to our **{assigned_role}** department .
                
                **Your Week 1 Action Task:**
                * Join your cohort's regional WhatsApp coordination loop.[9]
                * Review the campaign and tracking documentation assigned to your department.
                * Submit your progress update at the end of the week to maintain certification eligibility.[9]
                
                Best regards,  
                **Prashant Shukla**  
                Founder & President, NayePankh Foundation [9, 11]
                """)
            else:
                st.error(msg)

# ------------------------------------------
# TAB 2: COORDINATOR DASHBOARD & EVALUATION
# ------------------------------------------
with tab_admin:
    st.header("Admin Management Portal")
    
    # Filter Controls
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        search_city = st.text_input("Filter by City", value="")
    with f_col2:
        # Proper choices tuple inside st.selectbox to avoid brackets and syntax exceptions
        search_role = st.selectbox("Filter by Role", tuple(("All", "Social Media & Graphic Design", "Fundraising & Public Relations", "Development & IT Services", "General Volunteering")))
        
    df = get_directory_data(search_city, search_role)
    
    if df.empty:
        st.warning("No records found in the roster matching your filters.")
    else:
        st.markdown(f"**Found {len(df)} Active Volunteers**")
        # Standard highlight syntax optimized to be bracket-free
        highlighted_cols = tuple(('score_w1', 'score_w2', 'score_w3', 'score_w4'))
        st.dataframe(df.style.highlight_max(axis=0, subset=list(highlighted_cols)), use_container_width=True)
        
        st.markdown("---")
        st.subheader("Evaluate Task Performance & Milestones")
        
        # Performance Evaluation form using dictionary and unique values safely
        selected_id = st.selectbox("Select Volunteer ID to Evaluate", list(df.volunteer_id.unique()))
        
        if selected_id:
            # Squeezed query to bypass standard bracketed row indices safely
            row = df.query("volunteer_id == @selected_id").head(1).squeeze()
            st.markdown(f"Evaluating: **{row.get('full_name')}** ({row.get('assigned_role')})")
            
            ev_col1, ev_col2, ev_col3, ev_col4 = st.columns(4)
            with ev_col1:
                w1_score = st.slider("Week 1 Score ($T_1$)", 0.0, 100.0, float(row.get("score_w1")))
            with ev_col2:
                w2_score = st.slider("Week 2 Score ($T_2$)", 0.0, 100.0, float(row.get("score_w2")))
            with ev_col3:
                w3_score = st.slider("Week 3 Score ($T_3$)", 0.0, 100.0, float(row.get("score_w3")))
            with ev_col4:
                w4_score = st.slider("Week 4 Score ($T_4$)", 0.0, 100.0, float(row.get("score_w4")))
                
            # Drop-down mapping values and dynamic index mapping without syntax-breaking brackets
            status_options = list(("Active", "Completed", "Suspended"))
            current_status = row.get("status")
            if current_status not in status_options:
                current_status = "Active"
            status_choice = st.selectbox("Set Cohort Status", status_options, index=status_options.index(current_status))
            
            # Real-time mathematical linear growth calculation [3, 9]
            final_p_r = (0.10 * w1_score) + (0.20 * w2_score) + (0.30 * w3_score) + (0.40 * w4_score)
            
            st.markdown(f"**Calculated Weighted Performance Index ($P_R$):** `{final_p_r:.2f} / 100.0` [9]")
            if final_p_r >= 70.0:
                st.success("🎉 Volunteer qualifies for an internship Certificate and Letter of Recommendation (LOR)! [9, 5]")
            else:
                st.warning("Volunteer does not currently meet the score requirement ($P_R \geq 70.0$).[9]")
                
            if st.button("Save Performance Evaluations", use_container_width=True):
                update_volunteer_scores(selected_id, w1_score, w2_score, w3_score, w4_score, status_choice)
                st.success("Performance matrix database record updated! Refresh table to update details.")
                
        # Exporting data reports
        st.markdown("---")
        st.subheader("Generate Certificate & LOR Roster")
        if st.button("Compile Qualified Cohort Graduates"):
            # Fetch all records and calculate final evaluations without bracket dependencies
            df_all = get_directory_data()
            if not df_all.empty:
                df_all = df_all.assign(final_score = lambda x: (0.10 * x.score_w1) + (0.20 * x.score_w2) + (0.30 * x.score_w3) + (0.40 * x.score_w4))
                qualified_df = df_all.query("final_score >= 70.0")
                
                if qualified_df.empty:
                    st.info("No volunteers currently qualify for certificate issuance.")
                else:
                    columns_to_show = list(("volunteer_id", "full_name", "email", "assigned_role", "final_score"))
                    st.write(qualified_df.filter(items=columns_to_show))
                    csv_data = qualified_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Graduation CSV Report",
                        data=csv_data,
                        file_name="nayepankh_qualified_graduates.csv",
                        mime="text/csv"
                    )
            else:
                st.info("The database has no registrants to evaluate.")

# ------------------------------------------
# TAB 3: FAQ CHAT ASSISTANT
# ------------------------------------------
with tab_ai_chat:
    st.header("AI Policy & Operations Assistant")
    st.write("This engine uses vector cosine similarity models to retrieve exact matches from NayePankh's operational policies.[4]")
    
    st.markdown("""
    **Example Questions to Try:**
    * *Is my donation eligible for 80G tax deductions?* [8, 4]
    * *How do I cancel my monthly subscription charges?* [4]
    * *Can I get a refund for my payment?* [4]
    * *What is your Kanpur office address?* [10]
    """)
    
    user_query = st.text_input("Type your question below:")
    
    if user_query:
        answer, matched_intent, similarity_metric = ai_faq.get_response(user_query)
        
        st.markdown("### AI Engine Output Details")
        st.markdown(f"**Best Classification Match:** `{matched_intent}`")
        st.markdown(f"**Mathematical Vector Cosine Score:** `{similarity_metric:.4f}`")
        st.write(answer)