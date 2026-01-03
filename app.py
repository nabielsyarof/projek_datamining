import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import NearMiss

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(page_title="Prediksi Churn Spotify", layout="centered")

st.markdown("""
<style>
.main-title {
    font-size:2.5rem;
    font-weight:bold;
    color:#1DB954;
    text-align:center;
    margin-bottom:0.5em;
}
.subtitle {
    color:#555;
    text-align:center;
    margin-bottom:1.5em;
}
.stButton>button {
    background-color: #1DB954;
    color: white;
    font-weight: bold;
    border-radius: 8px;
    border: none;
    padding: 0.5em 2em;
}
.stButton>button:hover {
    background-color: #14833b;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title"> Prediksi Churn Pengguna Spotify</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analisis perilaku pengguna dan prediksi churn dengan Machine Learning</div>', unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("spotify_churn_dataset.csv")

data = load_data()

# Mapping kolom dataset ke fitur yang diinginkan
# 1. Tipe_Subskripsi (dari subscription_type)
subs_map = {'Free': 0, 'Student': 1, 'Family': 1, 'Premium': 1}
data['Tipe_Subskripsi'] = data['subscription_type'].map(subs_map)

# 2. Waktu_Dengar (dari listening_time)
data['Waktu_Dengar'] = data['listening_time']

# 3. Lagu_per_Hari (dari songs_played_per_day)
data['Lagu_per_Hari'] = data['songs_played_per_day']

# 4. Tingkat_Skip (dari skip_rate)
data['Tingkat_Skip'] = data['skip_rate']

# 5. Tipe_Perangkat (dari device_type)
device_map = {'Desktop': 0, 'Mobile': 1, 'Web': 2}
data['Tipe_Perangkat'] = data['device_type'].map(device_map)

# 6. Iklan_per_Minggu (dari ads_listened_per_week)
data['Iklan_per_Minggu'] = data['ads_listened_per_week']

# 7. Dengar_Offline (dari offline_listening)
data['Dengar_Offline'] = data['offline_listening']

# 8. Status_Churn (dari is_churned)
data['Status_Churn'] = data['is_churned']

# =========================
# FEATURE ENGINEERING
# =========================
# 1. Engagement Score - skor gabungan dari berbagai aktivitas
from sklearn.preprocessing import MinMaxScaler
temp_scaler = MinMaxScaler()
listening_norm = temp_scaler.fit_transform(data[['listening_time']]).flatten()
songs_norm = temp_scaler.fit_transform(data[['songs_played_per_day']]).flatten()

data['Engagement_Score'] = (
    0.30 * listening_norm +
    0.25 * songs_norm +
    0.20 * (1 - data['skip_rate']) +
    0.15 * data['offline_listening'] +
    0.10 * data['Tipe_Subskripsi']
)

# 2. Konsistensi - proxy untuk seberapa rutin pengguna menggunakan Spotify
data['Konsistensi'] = (
    data['Tipe_Subskripsi'] * 0.4 +
    data['offline_listening'] * 0.3 +
    (1 - data['skip_rate']) * 0.3
).clip(0, 1)

# 3. Tren Penggunaan - simulasi apakah engagement naik/turun
data['Tren_Penggunaan'] = (
    data['Engagement_Score'] - 0.5
).clip(-1, 1)

# 4. Beban Iklan - untuk user free, seberapa banyak iklan relatif terhadap usage
data['Beban_Iklan'] = np.where(
    data['Tipe_Subskripsi'] == 0,
    data['ads_listened_per_week'] / (data['listening_time'] + 1),
    0
)

# 5. Utilisasi Premium - seberapa banyak fitur premium dipakai (untuk user berbayar)
data['Utilisasi_Premium'] = np.where(
    data['Tipe_Subskripsi'] == 1,
    data['offline_listening'] * 0.5 + (1 - data['skip_rate']) * 0.5,
    0
)

# Ambil hanya kolom yang dibutuhkan (termasuk fitur baru)
data = data[[
    'Tipe_Subskripsi',
    'Waktu_Dengar',
    'Lagu_per_Hari',
    'Tingkat_Skip',
    'Tipe_Perangkat',
    'Iklan_per_Minggu',
    'Dengar_Offline',
    'Engagement_Score',
    'Konsistensi',
    'Tren_Penggunaan',
    'Beban_Iklan',
    'Utilisasi_Premium',
    'Status_Churn'
]]

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.image("https://storage.googleapis.com/pr-newsroom-wp/1/2018/11/Spotify_Logo_CMYK_Green.png", width=180)
    st.markdown("<h2 style='color:#1DB954;text-align:center;margin-bottom:0.2em;'>Spotify Churn</h2>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center;color:#888;font-size:0.95em;margin-bottom:1em;'>Prediksi & Analisis Pengguna</div>", unsafe_allow_html=True)
    menu = st.radio(
        "Menu",
        ["EDA Dataset",
        "Prediksi Churn",
        "Evaluasi Model",
        "Statistik Lain",
        "SMOTE vs NearMiss",
        "Decision Tree",
        "Random Forest",
        "Tentang"]
    )
    st.markdown("---")
    st.markdown("<div style='font-size:0.9em;color:#555;'>\n<b>NABIEL SYAROF AZZAKY dan ACHMAD VARIS ABDUSSALAM</b><br>UNIVERESITAS ARY GINANJAR<br>2025</div>", unsafe_allow_html=True)

# =========================
# PREPROCESSING
# =========================
X = data.drop(columns=['Status_Churn'])
y = data['Status_Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = MinMaxScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# =========================
# TRAIN MODEL
# =========================
rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X_train_sc, y_train)
y_pred = rf.predict(X_test_sc)

# =========================
# MENU 1: EDA
# =========================
if menu == "EDA Dataset":
    st.header("Exploratory Data Analysis (EDA)")

    st.subheader("Tampilan Data")
    st.dataframe(data.head())

    st.subheader("Distribusi Status Churn")
    fig, ax = plt.subplots()
    data['Status_Churn'].value_counts().plot(
        kind='pie',
        autopct='%1.1f%%',
        labels=['Tidak Churn', 'Churn'],
        colors=['lightgreen', 'salmon'],
        ax=ax
    )
    ax.set_ylabel("")
    st.pyplot(fig)

    st.subheader("Korelasi Antar Fitur")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# =========================
# MENU 2: PREDIKSI CHURN
# =========================
elif menu == "Prediksi Churn":
    st.header("Prediksi Churn Pengguna")
    st.markdown("Masukkan data pengguna untuk menganalisis risiko berhenti berlangganan.")
    
    # ====== SECTION 1: INFORMASI LANGGANAN ======
    st.subheader("Informasi Langganan")
    col1, col2 = st.columns(2)
    
    with col1:
        Tipe_Subskripsi = st.selectbox(
            "Tipe Subskripsi",
            options=[0, 1],
            format_func=lambda x: "Gratis (Free)" if x == 0 else "Berbayar (Premium/Family/Student)",
            help="Pengguna berbayar cenderung lebih loyal"
        )
    
    with col2:
        Dengar_Offline = st.selectbox(
            "Menggunakan Fitur Offline?",
            options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya",
            help="Penggunaan offline menunjukkan engagement tinggi"
        )
    
    # ====== SECTION 2: POLA PENGGUNAAN ======
    st.subheader("Pola Penggunaan")
    
    # Kolom berbeda tergantung tipe subskripsi
    if Tipe_Subskripsi == 0:  # Gratis - tampilkan input iklan
        col1, col2, col3 = st.columns(3)
        
        with col1:
            Waktu_Dengar = st.slider(
                "Waktu Dengar (menit/minggu)",
                min_value=0,
                max_value=2000,
                value=500,
                step=50,
                help="Rata-rata waktu mendengarkan per minggu"
            )
        
        with col2:
            Lagu_per_Hari = st.slider(
                "Lagu per Hari",
                min_value=0,
                max_value=100,
                value=20,
                step=1,
                help="Jumlah lagu yang diputar per hari"
            )
        
        with col3:
            Iklan_per_Minggu = st.slider(
                "Iklan per Minggu",
                min_value=0,
                max_value=100,
                value=20,
                step=1,
                help="Jumlah iklan yang didengarkan (khusus pengguna gratis)"
            )
    else:  # Berbayar - tidak ada input iklan
        col1, col2 = st.columns(2)
        
        with col1:
            Waktu_Dengar = st.slider(
                "Waktu Dengar (menit/minggu)",
                min_value=0,
                max_value=2000,
                value=500,
                step=50,
                help="Rata-rata waktu mendengarkan per minggu"
            )
        
        with col2:
            Lagu_per_Hari = st.slider(
                "Lagu per Hari",
                min_value=0,
                max_value=100,
                value=20,
                step=1,
                help="Jumlah lagu yang diputar per hari"
            )
        
        Iklan_per_Minggu = 0  # Set 0 untuk pengguna berbayar
    
    # ====== SECTION 3: METRIK ENGAGEMENT ======
    st.subheader("Metrik Engagement")
    col1, col2 = st.columns(2)
    
    with col1:
        Tingkat_Skip = st.slider(
            "Tingkat Skip Lagu",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Persentase lagu yang di-skip (0 = tidak pernah skip, 1 = selalu skip)"
        )
        # Visual indicator untuk skip rate
        if Tingkat_Skip < 0.3:
            st.success("Skip rate rendah - Pengguna menikmati lagu-lagunya")
        elif Tingkat_Skip < 0.6:
            st.warning("Skip rate sedang - Perlu perhatian")
        else:
            st.error("Skip rate tinggi - Pengguna sering melewati lagu")
    
    with col2:
        Tipe_Perangkat = st.selectbox(
            "Perangkat Utama",
            options=[0, 1, 2],
            format_func=lambda x: ["Desktop", "Mobile", "Web Browser"][x],
            help="Perangkat yang paling sering digunakan"
        )
    
    # ====== SUBMIT BUTTON ======
    st.markdown("---")
    if st.button("Prediksi Risiko Churn", use_container_width=True, type="primary"):
        # Hitung fitur engineering untuk input
        # Engagement Score
        listening_norm_input = Waktu_Dengar / 2000  # Normalize berdasarkan max slider
        songs_norm_input = Lagu_per_Hari / 100
        engagement_score = (
            0.30 * listening_norm_input +
            0.25 * songs_norm_input +
            0.20 * (1 - Tingkat_Skip) +
            0.15 * Dengar_Offline +
            0.10 * Tipe_Subskripsi
        )
        
        # Konsistensi
        konsistensi = min(1.0, max(0.0,
            Tipe_Subskripsi * 0.4 +
            Dengar_Offline * 0.3 +
            (1 - Tingkat_Skip) * 0.3
        ))
        
        # Tren Penggunaan
        tren_penggunaan = min(1.0, max(-1.0, engagement_score - 0.5))
        
        # Beban Iklan
        beban_iklan = Iklan_per_Minggu / (Waktu_Dengar + 1) if Tipe_Subskripsi == 0 else 0
        
        # Utilisasi Premium
        utilisasi_premium = (Dengar_Offline * 0.5 + (1 - Tingkat_Skip) * 0.5) if Tipe_Subskripsi == 1 else 0
        
        input_data = pd.DataFrame({
            'Tipe_Subskripsi': [Tipe_Subskripsi],
            'Waktu_Dengar': [Waktu_Dengar],
            'Lagu_per_Hari': [Lagu_per_Hari],
            'Tingkat_Skip': [Tingkat_Skip],
            'Tipe_Perangkat': [Tipe_Perangkat],
            'Iklan_per_Minggu': [Iklan_per_Minggu],
            'Dengar_Offline': [Dengar_Offline],
            'Engagement_Score': [engagement_score],
            'Konsistensi': [konsistensi],
            'Tren_Penggunaan': [tren_penggunaan],
            'Beban_Iklan': [beban_iklan],
            'Utilisasi_Premium': [utilisasi_premium]
        })
        input_sc = scaler.transform(input_data)
        pred = rf.predict(input_sc)[0]
        prob = rf.predict_proba(input_sc)[0]
        
        # ====== TAMPILKAN HASIL ======
        st.markdown("---")
        st.subheader("Hasil Analisis Risiko Churn")
        
        # Progress bars untuk probabilitas
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Kemungkinan Berhenti (Churn)**")
            st.progress(prob[1])
            st.markdown(f"### {prob[1]*100:.1f}%")
        
        with col2:
            st.markdown("**Kemungkinan Bertahan**")
            st.progress(prob[0])
            st.markdown(f"### {prob[0]*100:.1f}%")
        
        # Interpretasi risiko dengan bahasa sederhana
        st.markdown("---")
        st.subheader("Apa Artinya?")
        
        churn_prob = prob[1]
        
        if churn_prob <= 0.2:
            st.success("""
            ### RISIKO RENDAH (0-20%)
            
            **Artinya:** Pengguna ini kemungkinan besar akan tetap menggunakan Spotify. 
            Mereka terlihat puas dan aktif menggunakan aplikasi.
            
            **Saran:**
            - Pertahankan kualitas layanan seperti biasa
            - Berikan reward atau bonus sebagai apresiasi
            - Ajak mereka untuk merekomendasikan Spotify ke teman
            """)
        
        elif churn_prob <= 0.4:
            st.info("""
            ### RISIKO SEDANG-RENDAH (21-40%)
            
            **Artinya:** Pengguna ini cukup stabil, tapi ada baiknya tetap dipantau.
            Mereka tidak menunjukkan tanda-tanda akan berhenti, namun belum terlalu aktif juga.
            
            **Saran:**
            - Pantau pola penggunaan secara berkala
            - Kirimkan rekomendasi playlist yang sesuai selera mereka
            - Tanyakan pendapat mereka tentang layanan melalui survey
            """)
        
        elif churn_prob <= 0.6:
            st.warning("""
            ### RISIKO SEDANG (41-60%)
            
            **Artinya:** Ada tanda-tanda pengguna ini mulai kurang tertarik dengan Spotify.
            Perlu perhatian lebih agar tidak kehilangan mereka.
            
            **Saran:**
            - Hubungi mereka dengan email atau notifikasi personal
            - Tawarkan promo atau trial fitur premium (jika masih gratis)
            - Cari tahu apa yang membuat mereka kurang puas
            """)
        
        elif churn_prob <= 0.8:
            st.error("""
            ### RISIKO TINGGI (61-80%)
            
            **Artinya:** Pengguna ini kemungkinan besar akan berhenti menggunakan Spotify.
            Mereka menunjukkan tanda-tanda tidak puas atau jarang menggunakan aplikasi.
            
            **Saran:**
            - Segera hubungi mereka secara personal
            - Berikan diskon atau penawaran khusus
            - Tanyakan langsung apa masalah yang mereka alami
            - Jika berbayar, tawarkan paket yang lebih murah daripada berhenti total
            """)
        
        else:
            st.error("""
            ### RISIKO SANGAT TINGGI (81-100%)
            
            **Artinya:** Hampir pasti pengguna ini akan berhenti menggunakan Spotify.
            Mereka sudah sangat tidak aktif atau menunjukkan ketidakpuasan yang jelas.
            
            **Saran:**
            - Lakukan pendekatan darurat dengan diskon besar
            - Hubungi langsung melalui telepon atau chat
            - Jika sudah berhenti, coba tarik kembali dengan penawaran eksklusif
            - Catat alasan mereka berhenti untuk perbaikan layanan
            """)
        
        # Tampilkan detail fitur engagement
        with st.expander("Detail Teknis (untuk analisis lanjutan)"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Skor Engagement", f"{engagement_score:.2f}")
                st.metric("Konsistensi", f"{konsistensi:.2f}")
            with col2:
                st.metric("Tren Penggunaan", f"{tren_penggunaan:+.2f}")
                st.metric("Beban Iklan", f"{beban_iklan:.3f}")
            with col3:
                st.metric("Utilisasi Premium", f"{utilisasi_premium:.2f}")

# =========================
# MENU 3: EVALUASI MODEL
# =========================
elif menu == "Evaluasi Model":
    st.header(" Evaluasi Model")
    accuracy = accuracy_score(y_test, y_pred)
    st.success(f" Akurasi Model: {accuracy:.2%}")
    st.markdown(f"<span style='color:#1DB954;font-weight:bold;'>Akurasi Model:</span> <b>{accuracy:.2%}</b>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<h4 style='color:#1DB954;'> Confusion Matrix</h4>", unsafe_allow_html=True)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6,5))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Tidak Churn', 'Churn'],
            yticklabels=['Tidak Churn', 'Churn'],
            ax=ax
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig, use_container_width=True)
    with col2:
        st.markdown("<h4 style='color:#1DB954;'> Classification Report</h4>", unsafe_allow_html=True)
        report = classification_report(
            y_test,
            y_pred,
            target_names=['Tidak_Churn', 'Status_Churn'],
            output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True, height=400)
    st.markdown("<h4 style='color:#1DB954;'> Feature Importance</h4>", unsafe_allow_html=True)
    importances = rf.feature_importances_
    feat_df = pd.DataFrame({
        'Fitur': X.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    fig, ax = plt.subplots(figsize=(10,4))
    sns.barplot(x='Importance', y='Fitur', data=feat_df, ax=ax, palette='Greens')
    st.pyplot(fig, use_container_width=True)

# =========================
# MENU 4: STATISTIK LAIN
# =========================
elif menu == "Statistik Lain":
    st.header(" Statistik Lain Pengguna Spotify")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<h4 style='color:#1DB954;'>Rata-rata Waktu Dengar</h4>", unsafe_allow_html=True)
        st.metric("Waktu Dengar (menit/minggu)", f"{data['Waktu_Dengar'].mean():.1f}")
        st.markdown("<h4 style='color:#1DB954;'>Rata-rata Lagu per Hari</h4>", unsafe_allow_html=True)
        st.metric("Lagu per Hari", f"{data['Lagu_per_Hari'].mean():.1f}")
    with col2:
        st.markdown("<h4 style='color:#1DB954;'>Distribusi Tipe Perangkat</h4>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7,4))
        device_labels = ['Desktop', 'Mobile', 'Web']
        data['Tipe_Perangkat'].value_counts().sort_index().plot(kind='bar', color=['#1DB954','#14833b','#b2f7c1'], ax=ax)
        ax.set_xticklabels(device_labels, rotation=0)
        ax.set_ylabel('Jumlah Pengguna')
        st.pyplot(fig, use_container_width=True)
        st.markdown("<h4 style='color:#1DB954;'>Distribusi Tipe Subskripsi</h4>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7,4))
        subs_labels = ['Gratis', 'Berbayar']
        data['Tipe_Subskripsi'].value_counts().sort_index().plot(kind='bar', color=['#b2f7c1','#1DB954'], ax=ax)
        ax.set_xticklabels(subs_labels, rotation=0)
        ax.set_ylabel('Jumlah Pengguna')
        st.pyplot(fig, use_container_width=True)

# =========================
# MENU 5 : SMOTE dan NearMiss
# =========================
elif menu == "SMOTE vs NearMiss":
    st.header("Perbandingan SMOTE vs NearMiss")

    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X_train_sc, y_train)

    rf_smote = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_smote.fit(X_smote, y_smote)
    y_pred_smote = rf_smote.predict(X_test_sc)

    acc_smote = accuracy_score(y_test, y_pred_smote)

    # NearMiss
    nm = NearMiss()
    X_nm, y_nm = nm.fit_resample(X_train_sc, y_train)

    rf_nm = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_nm.fit(X_nm, y_nm)
    y_pred_nm = rf_nm.predict(X_test_sc)

    acc_nm = accuracy_score(y_test, y_pred_nm)

    # =========================
    # TAMPILKAN AKURASI
    # =========================
    st.subheader("Perbandingan Akurasi")

    acc_df = pd.DataFrame({
        'Metode': ['SMOTE', 'NearMiss'],
        'Akurasi': [acc_smote, acc_nm]
    })

    st.dataframe(acc_df)

    # =========================
    # GRAFIK AKURASI
    # =========================
    fig, ax = plt.subplots()
    sns.barplot(x='Metode', y='Akurasi', data=acc_df, ax=ax)
    ax.set_ylim(0, 1)
    st.pyplot(fig)

    # =========================
    # CONFUSION MATRIX
    # =========================
    st.subheader("Confusion Matrix SMOTE")
    cm_smote = confusion_matrix(y_test, y_pred_smote)
    fig, ax = plt.subplots()
    sns.heatmap(cm_smote, annot=True, fmt='d', cmap='Greens',
                xticklabels=['Tidak Churn', 'Churn'],
                yticklabels=['Tidak Churn', 'Churn'],
                ax=ax)
    st.pyplot(fig)

    st.subheader("Confusion Matrix NearMiss")
    cm_nm = confusion_matrix(y_test, y_pred_nm)
    fig, ax = plt.subplots()
    sns.heatmap(cm_nm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['Tidak Churn', 'Churn'],
                yticklabels=['Tidak Churn', 'Churn'],
                ax=ax)
    st.pyplot(fig)

    # =========================
    # KESIMPULAN OTOMATIS
    # =========================
    st.subheader("Kesimpulan")

    if acc_smote > acc_nm:
        st.success(
            f"SMOTE lebih direkomendasikan karena menghasilkan akurasi lebih tinggi "
            f"({acc_smote:.2%}) dibanding NearMiss ({acc_nm:.2%})."
        )
    else:
        st.success(
            f"NearMiss lebih direkomendasikan karena menghasilkan akurasi lebih tinggi "
            f"({acc_nm:.2%}) dibanding SMOTE ({acc_smote:.2%})."
        )

# =========================
# MENU 6: DECISION TREE
# =========================
elif menu == "Decision Tree":
    st.header("Model Decision Tree")

    X = data.drop(columns=['Status_Churn'])
    y = data['Status_Churn']

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    dt = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=42
    )
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    st.subheader("Evaluasi Model")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
    st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
    st.write("F1-Score:", f1_score(y_test, y_pred, average='weighted'))

    st.subheader("Visualisasi Decision Tree")
    dot_data = tree.export_graphviz(
        dt,
        out_file=None,
        filled=True,
        rounded=True,
        feature_names=X.columns,
        class_names=['Tidak_Churn', 'Status_Churn']
    )
    st.graphviz_chart(dot_data)

# =========================
# MENU 7: RANDOM FOREST
# =========================
elif menu == "Random Forest":
    st.header("Model Random Forest")

    X = data.drop(columns=['Status_Churn'])
    y = data['Status_Churn']

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=20,
        random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    st.subheader("Evaluasi Model")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
    st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
    st.write("F1-Score:", f1_score(y_test, y_pred, average='weighted'))

    st.subheader("Visualisasi Salah Satu Tree dari Random Forest")
    fig, ax = plt.subplots(figsize=(20, 10))
    tree.plot_tree(
        rf.estimators_[0],
        feature_names=X.columns,
        class_names=['Tidak_Churn', 'Status_Churn'],
        filled=True,
        rounded=True,
        fontsize=8
    )
    st.pyplot(fig)

# =========================
# MENU 8: TENTANG
# =========================
elif menu == "Tentang":
    st.header("Tentang Aplikasi")
    st.markdown("""
    <div style='font-size:1.1em;'>
    <b>Spotify Churn Prediction</b> adalah aplikasi berbasis machine learning untuk menganalisis perilaku pengguna Spotify dan memprediksi kemungkinan churn (berhenti berlangganan).<br><br>
    <b>Fitur:</b>
    <ul>
    <li>Analisis data pengguna Spotify</li>
    <li>Prediksi churn dengan Random Forest</li>
    <li>Visualisasi statistik dan distribusi fitur</li>
    </ul>
    <b>Dikembangkan oleh NABIEL SYAROF AZZAKY dan ACHMAD VARIS ABDUSSALAM, UNIVERESITAS ARY GINANJAR, 2025</b>
    </div>
    """, unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.markdown("<div style='text-align:center;color:#888;'> <b>Streamlit Machine Learning | Dataset Spotify Churn</b></div>", unsafe_allow_html=True)
