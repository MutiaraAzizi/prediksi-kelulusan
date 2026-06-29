# Project_UAS_PembelajaranMesin_Kelompok7
# Dashboard Prediksi Kelulusan Siswa - Muted Slate & Teal Theme
# Kelompok 7 - Sistem Informasi ITPLN 2026

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Prediksi Kelulusan Siswa - Kelompok 7",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif !important;
}

/* Background utama */
.stApp {
    background: #f4f6f5;
}

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #2c4a52 0%, #3a6363 55%, #4a7a78 100%) !important;
    border-right: none !important;
}
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stSidebar"] .stMarkdown p { color: rgba(255,255,255,0.85) !important; }

.sidebar-logo {
    text-align: center;
    padding: 24px 10px 14px;
}
.logo-mark {
    width: 46px;
    height: 46px;
    margin: 0 auto 12px;
    border-radius: 50%;
    border: 1.5px solid rgba(255,255,255,0.4);
    background: rgba(255,255,255,0.1);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
    font-weight: 700;
    color: white;
    letter-spacing: 0.5px;
}
.sidebar-logo h2 {
    font-size: 15px !important;
    font-weight: 700 !important;
    color: white !important;
    margin: 0 !important;
    line-height: 1.4;
}
.sidebar-logo p {
    font-size: 11px !important;
    color: rgba(255,255,255,0.65) !important;
    margin: 4px 0 0 !important;
}
.sidebar-divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.18);
    margin: 14px 0;
}
.sidebar-section-label {
    font-size: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    color: rgba(255,255,255,0.5) !important;
    padding: 0 4px;
    margin-bottom: 8px !important;
}
.sidebar-stat {
    background: rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 12px;
    margin: 5px 0;
    border: 1px solid rgba(255,255,255,0.18);
    text-align: center;
}
.sidebar-stat .stat-val {
    font-size: 20px;
    font-weight: 700;
    color: white !important;
}
.sidebar-stat .stat-lbl {
    font-size: 10px;
    color: rgba(255,255,255,0.65) !important;
    margin-top: 2px;
}
.grade-legend-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 10px;
    border-radius: 8px;
    margin: 3px 0;
}
.grade-badge {
    width: 22px;
    height: 22px;
    flex-shrink: 0;
    border-radius: 6px;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.25);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 700;
    color: white;
}
.grade-range {
    font-size: 11px;
    color: rgba(255,255,255,0.75);
}
.sidebar-footer {
    font-size: 10px;
    text-align: center;
    color: rgba(255,255,255,0.45);
    line-height: 1.6;
    margin-top: 4px;
}

/* ===== HEADER ===== */
.main-header {
    background: linear-gradient(135deg, #2c4a52, #3f6c6a, #5a8b85);
    border-radius: 20px;
    padding: 28px 36px;
    margin-bottom: 24px;
    box-shadow: 0 4px 20px rgba(44,74,82,0.2);
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: rgba(255,255,255,0.06);
    border-radius: 50%;
}
.header-eyebrow {
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    color: rgba(255,255,255,0.65) !important;
    margin: 0 0 8px !important;
}
.main-header h1 {
    font-size: 26px !important;
    font-weight: 700 !important;
    color: white !important;
    margin: 0 !important;
}
.header-badges {
    display: flex;
    gap: 8px;
    margin-top: 16px;
    flex-wrap: wrap;
}
.header-badge {
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.26);
    color: white;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
}

/* ===== SECTION TITLE ===== */
.sec-title {
    font-size: 16px;
    font-weight: 600;
    color: #2c4a52;
    margin: 18px 0 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.sec-title::before {
    content: '';
    width: 4px;
    height: 16px;
    background: #4a7a78;
    border-radius: 2px;
    display: inline-block;
}
.sec-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #d3deda;
    border-radius: 2px;
}

/* ===== INFO BOX ===== */
.info-box {
    background: #eef2f1;
    border-radius: 12px;
    padding: 13px 16px;
    border: 1px solid #c8d8d4;
    font-size: 13px;
    color: #2c4a52;
    margin: 12px 0;
    line-height: 1.6;
}

/* ===== METRIC BOX ===== */
.metric-box {
    background: white;
    border-radius: 16px;
    padding: 20px 14px;
    text-align: center;
    border: 1px solid #dde6e3;
    box-shadow: 0 2px 10px rgba(44,74,82,0.06);
    transition: transform 0.2s;
    margin-bottom: 12px;
}
.metric-box:hover { transform: translateY(-2px); }
.metric-box .m-val { font-size: 26px; font-weight: 700; }
.metric-box .m-lbl { font-size: 11px; color: #80968f; margin-top: 4px; font-weight: 500; letter-spacing: 0.3px; }
.metric-box .m-sub { font-size: 11px; margin-top: 5px; font-weight: 500; }
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}

/* ===== RESULT ===== */
.result-eyebrow {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.result-lulus {
    background: linear-gradient(135deg, #e9f0ec, #d7e8de);
    border-radius: 18px;
    padding: 26px;
    text-align: center;
    border: 1.5px solid #aecbb9;
    box-shadow: 0 4px 16px rgba(44,74,82,0.1);
    margin: 14px 0;
}
.result-tidak {
    background: linear-gradient(135deg, #f6ece9, #ecd6cd);
    border-radius: 18px;
    padding: 26px;
    text-align: center;
    border: 1.5px solid #d4b0a3;
    box-shadow: 0 4px 16px rgba(138,74,58,0.1);
    margin: 14px 0;
}

/* ===== REC CARDS ===== */
.rec-item {
    border-radius: 0 12px 12px 0;
    padding: 11px 16px;
    margin: 7px 0;
    font-size: 13px;
    line-height: 1.6;
    display: flex;
    align-items: baseline;
    gap: 10px;
}
.rec-warn {
    background: #f8f4ea;
    border-left: 4px solid #c9a857;
    color: #6b5320;
    box-shadow: 0 2px 6px rgba(201,168,87,0.07);
}
.rec-ok {
    background: #edf2f0;
    border-left: 4px solid #5b8c78;
    color: #2f5040;
    box-shadow: 0 2px 6px rgba(44,74,82,0.07);
}
.rec-tag {
    flex-shrink: 0;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    padding: 2px 9px;
    border-radius: 6px;
    color: white;
}
.rec-tag.warn { background: #c9a857; }
.rec-tag.ok { background: #5b8c78; }

/* ===== BUTTON ===== */
.stButton > button {
    background: linear-gradient(135deg, #2c4a52, #4a7a78) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    font-family: 'Poppins', sans-serif !important;
    padding: 13px !important;
    box-shadow: 0 4px 16px rgba(44,74,82,0.28) !important;
    letter-spacing: 0.3px !important;
    transition: all 0.3s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 22px rgba(44,74,82,0.36) !important;
}

/* ===== SELECT & SLIDER ===== */
.stSelectbox [data-baseweb="select"] > div {
    border-radius: 10px !important;
    border-color: #c8d8d4 !important;
    background: white !important;
}
.stSlider > div > div > div > div {
    background: #4a7a78 !important;
}

/* Hide streamlit UI */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =============================================
# LOAD DAN TRAIN MODEL
# =============================================
@st.cache_resource
def load_and_train():
    df = pd.read_csv('Student_performance_data _.csv')
    df.columns = df.columns.str.strip()
    df['GPA'] = df['GPA'].round(2)
    X = df.drop(['StudentID', 'GradeClass'], axis=1)
    y = df['GradeClass']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    acc_rf = round(accuracy_score(y_test, rf.predict(X_test)) * 100, 2)
    acc_dt = round(accuracy_score(y_test, dt.predict(X_test)) * 100, 2)
    acc_knn = round(accuracy_score(y_test, knn.predict(X_test)) * 100, 2)
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)
    return rf, df, acc_rf, acc_dt, acc_knn, importance, X_test, y_test

rf_model, df, acc_rf, acc_dt, acc_knn, importance, X_test, y_test = load_and_train()

# =============================================
# SIDEBAR
# =============================================
with st.sidebar:
    st.markdown("""
        <div class="sidebar-logo">
            <div class="logo-mark">K7</div>
            <h2>Prediksi Kelulusan Siswa</h2>
            <p>Sistem Informasi · ITPLN 2026</p>
        </div>
        <hr class="sidebar-divider">
    """, unsafe_allow_html=True)

    st.markdown('<p class="sidebar-section-label">Menu Navigasi</p>', unsafe_allow_html=True)

    page = st.radio(
        label="",
        options=["Prediksi Siswa", "Hasil Pengujian Model", "Visualisasi Data"],
        label_visibility="collapsed"
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-section-label">Info Model</p>', unsafe_allow_html=True)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown(f"""
            <div class="sidebar-stat">
                <div class="stat-val">{acc_rf}%</div>
                <div class="stat-lbl">RF Akurasi</div>
            </div>""", unsafe_allow_html=True)
    with col_s2:
        st.markdown("""
            <div class="sidebar-stat">
                <div class="stat-val">2.392</div>
                <div class="stat-lbl">Total Data</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-section-label">Skala Grade</p>', unsafe_allow_html=True)

    grade_legend = [
        ("A", "GPA ≥ 3.5"),
        ("B", "GPA 3.0 – 3.5"),
        ("C", "GPA 2.5 – 3.0"),
        ("D", "GPA 2.0 – 2.5"),
        ("F", "GPA < 2.0"),
    ]
    for grade, gpa_range in grade_legend:
        st.markdown(f"""
            <div class="grade-legend-item">
                <span class="grade-badge">{grade}</span>
                <span class="grade-range">{gpa_range}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown("""
        <p class="sidebar-footer">Program Studi Sistem Informasi<br>Institut Teknologi PLN</p>
    """, unsafe_allow_html=True)

# =============================================
# HEADER
# =============================================
st.markdown("""
    <div class="main-header">
        <p class="header-eyebrow">Program Studi Sistem Informasi · Fakultas Telematika Energi · ITPLN</p>
        <h1>Dashboard Prediksi Kelulusan Siswa</h1>
        <div class="header-badges">
            <span class="header-badge">Random Forest</span>
            <span class="header-badge">Akurasi 91.02%</span>
            <span class="header-badge">2.392 Data Siswa</span>
        </div>
    </div>
""", unsafe_allow_html=True)

# =============================================
# PAGE: PREDIKSI SISWA
# =============================================
if page == "Prediksi Siswa":
    st.markdown('<div class="info-box">Isi seluruh data siswa di bawah ini, kemudian klik tombol <b>Prediksi Sekarang</b> untuk melihat hasil prediksi kelulusan berdasarkan model Random Forest.</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="sec-title">Data Pribadi</div>', unsafe_allow_html=True)
        age = st.slider("Usia Siswa", min_value=15, max_value=18, value=16)
        gender = st.selectbox("Jenis Kelamin", options=[0, 1],
            format_func=lambda x: "Laki-laki" if x == 0 else "Perempuan")
        ethnicity = st.selectbox("Latar Belakang Etnis", options=[0, 1, 2, 3],
            format_func=lambda x: ["Kaukasia", "Afrika Amerika", "Asia", "Lainnya"][x])
        parental_education = st.selectbox("Pendidikan Orang Tua", options=[0, 1, 2, 3],
            format_func=lambda x: ["Tidak Lulus SMA", "Lulus SMA", "Kuliah (D3/S1)", "Pasca Sarjana"][x])

    with col2:
        st.markdown('<div class="sec-title">Kebiasaan Belajar</div>', unsafe_allow_html=True)
        study_time = st.slider("Jam Belajar per Minggu", min_value=0.0, max_value=20.0, value=10.0, step=0.5,
            help="Total jam belajar dalam satu minggu")
        absences = st.slider("Jumlah Ketidakhadiran (per tahun)", min_value=0, max_value=29, value=5,
            help="Total hari tidak hadir dalam satu tahun")
        gpa = st.slider("GPA Saat Ini", min_value=0.0, max_value=4.0, value=2.5, step=0.01,
            help="Nilai GPA skala 0.0 - 4.0")
        tutoring = st.selectbox("Mengikuti Les/Bimbel", options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya")

    with col3:
        st.markdown('<div class="sec-title">Dukungan & Aktivitas</div>', unsafe_allow_html=True)
        parental_support = st.selectbox("Dukungan Orang Tua", options=[0, 1, 2, 3, 4],
            format_func=lambda x: ["Tidak Ada", "Rendah", "Sedang", "Tinggi", "Sangat Tinggi"][x])
        extracurricular = st.selectbox("Ekstrakurikuler", options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya")
        sports = st.selectbox("Kegiatan Olahraga", options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya")
        music = st.selectbox("Kegiatan Musik", options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya")
        volunteering = st.selectbox("Kegiatan Volunteering", options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya")

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("Prediksi Kelulusan Siswa Sekarang", use_container_width=True)

    if predict_btn:
        input_data = pd.DataFrame([[
            age, gender, ethnicity, parental_education,
            study_time, absences, tutoring, parental_support,
            extracurricular, sports, music, volunteering, gpa
        ]], columns=[
            'Age','Gender','Ethnicity','ParentalEducation',
            'StudyTimeWeekly','Absences','Tutoring','ParentalSupport',
            'Extracurricular','Sports','Music','Volunteering','GPA'
        ])

        prediction = rf_model.predict(input_data)[0]
        grade_map  = {0:'A', 1:'B', 2:'C', 3:'D', 4:'F'}
        grade_desc = {0:'Sangat Baik', 1:'Baik', 2:'Cukup', 3:'Kurang', 4:'Tidak Lulus'}
        grade_gpa  = {0:'GPA ≥ 3.5', 1:'GPA 3.0–3.5', 2:'GPA 2.5–3.0', 3:'GPA 2.0–2.5', 4:'GPA < 2.0'}
        grade_color= {0:'#2f6e52', 1:'#2f5d72', 2:'#9c8a3f', 3:'#9c6a45', 4:'#8a3f5a'}

        st.markdown('<div class="sec-title">Hasil Prediksi</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(f"""
                <div class="metric-box">
                    <div class="m-val" style="color:{grade_color[int(prediction)]}">{grade_map[int(prediction)]}</div>
                    <div class="m-lbl">GRADE PREDIKSI</div>
                    <div class="m-sub" style="color:{grade_color[int(prediction)]}">{grade_gpa[int(prediction)]}</div>
                </div>""", unsafe_allow_html=True)
        with r2:
            st.markdown(f"""
                <div class="metric-box">
                    <div class="m-val" style="color:#2c4a52;font-size:18px">{grade_desc[int(prediction)]}</div>
                    <div class="m-lbl">KETERANGAN GRADE</div>
                </div>""", unsafe_allow_html=True)
        with r3:
            if prediction < 4:
                st.markdown("""
                    <div class="metric-box">
                        <div class="m-val" style="color:#2f6e52"><span class="status-dot" style="background:#2f6e52"></span>LULUS</div>
                        <div class="m-lbl">STATUS KELULUSAN</div>
                    </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                    <div class="metric-box">
                        <div class="m-val" style="color:#9c4a3a"><span class="status-dot" style="background:#9c4a3a"></span>TIDAK LULUS</div>
                        <div class="m-lbl">STATUS KELULUSAN</div>
                    </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if prediction < 4:
            st.markdown(f"""
                <div class="result-lulus">
                    <div class="result-eyebrow" style="color:#3a6e52">Hasil Prediksi</div>
                    <div style="font-size:20px;font-weight:700;color:#2f5d45">
                        Siswa diprediksi LULUS dengan Grade {grade_map[int(prediction)]}
                    </div>
                    <div style="font-size:13px;color:#4a7a63;margin-top:6px">
                        {grade_desc[int(prediction)]} · {grade_gpa[int(prediction)]}
                    </div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="result-tidak">
                    <div class="result-eyebrow" style="color:#8a5040">Hasil Prediksi</div>
                    <div style="font-size:20px;font-weight:700;color:#7a4030">
                        Siswa diprediksi TIDAK LULUS
                    </div>
                    <div style="font-size:13px;color:#9c5b46;margin-top:6px">
                        Grade F · GPA di bawah 2.0 · Perlu perhatian khusus
                    </div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec-title">Rekomendasi</div>', unsafe_allow_html=True)
        recs, good = [], []
        if absences > 15:
            recs.append(f"Ketidakhadiran sangat tinggi ({absences} hari). Perlu perhatian wali kelas segera.")
        else:
            good.append(f"Kehadiran baik ({absences} hari absen). Pertahankan.")
        if study_time < 5:
            recs.append(f"Jam belajar kurang ({study_time} jam/minggu). Disarankan minimal 10 jam/minggu.")
        else:
            good.append(f"Jam belajar cukup ({study_time} jam/minggu).")
        if gpa < 2.0:
            recs.append("GPA di bawah 2.0 sangat berisiko. Pertimbangkan program remedial segera.")
        elif gpa < 3.0:
            recs.append(f"GPA {gpa} masih bisa ditingkatkan. Fokus pada mata pelajaran yang lemah.")
        else:
            good.append(f"GPA {gpa} sudah baik. Pertahankan prestasi.")
        if tutoring == 0 and prediction >= 3:
            recs.append("Disarankan mengikuti bimbingan belajar untuk meningkatkan performa.")
        elif tutoring == 1:
            good.append("Sudah mengikuti les/bimbel — terus semangat.")
        if parental_support <= 1:
            recs.append("Dukungan orang tua masih rendah. Perlu komunikasi lebih intensif.")
        else:
            good.append("Dukungan orang tua baik — faktor penting keberhasilan belajar.")
        if not recs:
            good.append("Semua indikator baik. Terus pertahankan performa.")
        for rec in recs:
            st.markdown(f'<div class="rec-item rec-warn"><span class="rec-tag warn">Perhatian</span><span>{rec}</span></div>', unsafe_allow_html=True)
        for g in good:
            st.markdown(f'<div class="rec-item rec-ok"><span class="rec-tag ok">Baik</span><span>{g}</span></div>', unsafe_allow_html=True)

# =============================================
# PAGE: HASIL PENGUJIAN MODEL
# =============================================
elif page == "Hasil Pengujian Model":
    st.markdown('<div class="sec-title">Perbandingan Akurasi Model</div>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
            <div class="metric-box">
                <div class="m-val" style="color:#2c4a52">{acc_rf}%</div>
                <div class="m-lbl">RANDOM FOREST</div>
                <div class="m-sub" style="color:#2c4a52">Model Terbaik</div>
            </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
            <div class="metric-box">
                <div class="m-val" style="color:#3a6363">{acc_dt}%</div>
                <div class="m-lbl">DECISION TREE</div>
                <div class="m-sub" style="color:#80968f">Pembanding</div>
            </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
            <div class="metric-box">
                <div class="m-val" style="color:#5b8c87">{acc_knn}%</div>
                <div class="m-lbl">KNN</div>
                <div class="m-sub" style="color:#80968f">Pembanding</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="sec-title">Grafik Perbandingan Akurasi</div>', unsafe_allow_html=True)
        hasil = pd.DataFrame({
            'Metode': ['KNN', 'Decision Tree', 'Random Forest'],
            'Accuracy (%)': [acc_knn, acc_dt, acc_rf]
        })
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig1.patch.set_facecolor('#f4f6f5')
        ax1.set_facecolor('#f4f6f5')
        bar_colors = ['#c7d6d4', '#9fbdb8', '#4a7a78']
        bars = ax1.bar(hasil['Metode'], hasil['Accuracy (%)'],
            color=bar_colors, edgecolor='white', linewidth=2, width=0.5)
        ax1.set_ylim(0, 110)
        ax1.set_ylabel('Accuracy (%)', color='#2c4a52', fontsize=11)
        ax1.set_title('Perbandingan Akurasi Model', color='#2c4a52',
            fontweight='bold', fontsize=13, pad=15)
        ax1.tick_params(colors='#5f7a76', labelsize=10)
        for spine in ['top', 'right']:
            ax1.spines[spine].set_visible(False)
        ax1.spines['left'].set_color('#c3d6d3')
        ax1.spines['bottom'].set_color('#c3d6d3')
        for bar, val in zip(bars, hasil['Accuracy (%)']):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f'{val}%', ha='center', va='bottom', fontweight='bold',
                color='#2c4a52', fontsize=11)
        st.pyplot(fig1)
        plt.close()

    with col_b:
        st.markdown('<div class="sec-title">Confusion Matrix</div>', unsafe_allow_html=True)
        y_pred_rf = rf_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred_rf)
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_facecolor('#f4f6f5')
        ax2.set_facecolor('#f4f6f5')
        sns.heatmap(cm, annot=True, fmt='d',
            cmap=sns.light_palette('#2c4a52', as_cmap=True),
            ax=ax2, linewidths=1, linecolor='white',
            annot_kws={'size': 11, 'weight': 'bold', 'color': '#243b3f'})
        ax2.set_title('Confusion Matrix — Random Forest', color='#2c4a52',
            fontweight='bold', fontsize=13, pad=15)
        ax2.set_xlabel('Prediksi', color='#2c4a52', fontsize=11)
        ax2.set_ylabel('Aktual', color='#2c4a52', fontsize=11)
        ax2.tick_params(colors='#5f7a76', labelsize=10)
        st.pyplot(fig2)
        plt.close()

    st.markdown('<div class="sec-title">Classification Report</div>', unsafe_allow_html=True)
    report = classification_report(y_test, y_pred_rf, output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(2)
    st.dataframe(report_df, use_container_width=True)

# =============================================
# PAGE: VISUALISASI DATA
# =============================================
elif page == "Visualisasi Data":
    st.markdown('<div class="sec-title">Visualisasi Dataset Student Performance</div>', unsafe_allow_html=True)

    chart_bars = ['#9fbdb8', '#aec6c3', '#c1d4d1', '#d4e2e0', '#e7f0ee']

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.markdown('<div class="sec-title">Distribusi GradeClass</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        fig3.patch.set_facecolor('#f4f6f5')
        ax3.set_facecolor('#f4f6f5')
        grade_counts = df['GradeClass'].value_counts().sort_index()
        grade_labels = ['A (≥3.5)', 'B (3.0-3.5)', 'C (2.5-3.0)', 'D (2.0-2.5)', 'F (<2.0)']
        bars3 = ax3.bar(grade_labels, grade_counts.values, color=chart_bars,
            edgecolor='white', linewidth=2, width=0.6)
        ax3.set_title('Distribusi GradeClass', color='#2c4a52', fontweight='bold', fontsize=13, pad=15)
        ax3.set_ylabel('Jumlah Siswa', color='#2c4a52', fontsize=11)
        ax3.tick_params(colors='#5f7a76', labelsize=9)
        for spine in ['top','right']:
            ax3.spines[spine].set_visible(False)
        ax3.spines['left'].set_color('#c3d6d3')
        ax3.spines['bottom'].set_color('#c3d6d3')
        plt.xticks(rotation=15)
        for bar, val in zip(bars3, grade_counts.values):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(val), ha='center', va='bottom', fontsize=10,
                color='#2c4a52', fontweight='bold')
        st.pyplot(fig3)
        plt.close()

    with col_v2:
        st.markdown('<div class="sec-title">Distribusi GPA</div>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        fig4.patch.set_facecolor('#f4f6f5')
        ax4.set_facecolor('#f4f6f5')
        ax4.hist(df['GPA'], bins=20, color='#7a9c98',
            edgecolor='white', linewidth=1.5, alpha=0.9)
        ax4.set_title('Distribusi GPA Siswa', color='#2c4a52', fontweight='bold', fontsize=13, pad=15)
        ax4.set_xlabel('GPA', color='#2c4a52', fontsize=11)
        ax4.set_ylabel('Frekuensi', color='#2c4a52', fontsize=11)
        ax4.tick_params(colors='#5f7a76', labelsize=10)
        for spine in ['top','right']:
            ax4.spines[spine].set_visible(False)
        ax4.spines['left'].set_color('#c3d6d3')
        ax4.spines['bottom'].set_color('#c3d6d3')
        st.pyplot(fig4)
        plt.close()

    col_v3, col_v4 = st.columns(2)
    with col_v3:
        st.markdown('<div class="sec-title">GPA per GradeClass</div>', unsafe_allow_html=True)
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        fig5.patch.set_facecolor('#f4f6f5')
        ax5.set_facecolor('#f4f6f5')
        sns.boxplot(data=df, x='GradeClass', y='GPA', ax=ax5, palette=chart_bars)
        ax5.set_title('GPA Berdasarkan GradeClass', color='#2c4a52', fontweight='bold', fontsize=13, pad=15)
        ax5.tick_params(colors='#5f7a76', labelsize=10)
        ax5.set_xlabel('GradeClass', color='#2c4a52', fontsize=11)
        ax5.set_ylabel('GPA', color='#2c4a52', fontsize=11)
        for spine in ['top','right']:
            ax5.spines[spine].set_visible(False)
        ax5.spines['left'].set_color('#c3d6d3')
        ax5.spines['bottom'].set_color('#c3d6d3')
        st.pyplot(fig5)
        plt.close()

    with col_v4:
        st.markdown('<div class="sec-title">10 Fitur Paling Berpengaruh</div>', unsafe_allow_html=True)
        fig6, ax6 = plt.subplots(figsize=(6, 4))
        fig6.patch.set_facecolor('#f4f6f5')
        ax6.set_facecolor('#f4f6f5')
        top10 = importance.head(10)
        feat_palette = sns.light_palette('#2c4a52', n_colors=10, reverse=True)
        sns.barplot(data=top10, x='Importance', y='Feature', ax=ax6, palette=feat_palette)
        ax6.set_title('10 Fitur Paling Berpengaruh', color='#2c4a52', fontweight='bold', fontsize=13, pad=15)
        ax6.tick_params(colors='#5f7a76', labelsize=10)
        ax6.set_xlabel('Importance', color='#2c4a52', fontsize=11)
        ax6.set_ylabel('', fontsize=11)
        for spine in ['top','right']:
            ax6.spines[spine].set_visible(False)
        ax6.spines['left'].set_color('#c3d6d3')
        ax6.spines['bottom'].set_color('#c3d6d3')
        st.pyplot(fig6)
        plt.close()