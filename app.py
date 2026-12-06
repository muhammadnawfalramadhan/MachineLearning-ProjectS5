import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Produktivitas Sawit', page_icon='🌴', layout='wide')

LABEL_KELAS = {0: 'Rendah', 1: 'Sedang', 2: 'Tinggi'}
DAFTAR_BENUA = ['Afrika', 'Amerika', 'Asia', 'Oseania']
KOLOM_UPLOAD = ['Negara', 'Benua', 'Tahun_prediksi', 'Prod_t1', 'Prod_t2', 'Prod_t3',
                'Luas_t1', 'Luas_t2', 'Produksi_t1']


# ------------------------------------------------------------------ memuat data dan model
@st.cache_resource
def muat_model():
    with open('batas_preprocessing.json') as f:
        batas = json.load(f)
    with open('model/info_model.json') as f:
        info = json.load(f)
    return {'batas': batas, 'info': info,
            'scaler': joblib.load('scaler_prediksi.pkl'),
            'reg': joblib.load('model/model_regresi.pkl'),
            'kls': joblib.load('model/model_klasifikasi.pkl')}


@st.cache_data
def muat_data():
    panel = pd.read_csv('sawit_panel_bersih.csv')
    panel = panel.sort_values(['Negara', 'Tahun']).reset_index(drop=True)
    return {'panel': panel,
            'klaster': pd.read_csv('model/hasil_klaster.csv'),
            'profil': pd.read_csv('model/profil_klaster.csv'),
            'importance': pd.read_csv('model/feature_importance.csv'),
            'uji_reg': pd.read_csv('model/hasil_uji_regresi.csv'),
            'uji_kls': pd.read_csv('model/hasil_uji_klasifikasi.csv')}


M = muat_model()
D = muat_data()
BATAS = M['batas']
FITUR_MODEL = BATAS['fitur_model']
FITUR_NUMERIK = BATAS['fitur_numerik']


# ------------------------------------------------------------------ pembentukan fitur
def fitur_panel(panel):
    """Fitur sama seperti preprocessing, untuk setiap negara-tahun + satu tahun sesudah data terakhir."""
    df = panel[['Negara', 'Tahun', 'Benua', 'Luas_panen_ha', 'Produksi_ton', 'Produktivitas_kg_ha']].copy()
    df['Produktivitas_kg_ha'] = df['Produktivitas_kg_ha'].clip(BATAS['batas_bawah_iqr'], BATAS['batas_atas_iqr'])
    df['Pangsa_produksi'] = df['Produksi_ton'] / df.groupby('Tahun')['Produksi_ton'].transform('sum')

    # baris tahun berikutnya untuk setiap negara (nilainya belum diketahui)
    akhir = df.groupby('Negara').tail(1)[['Negara', 'Tahun', 'Benua']].copy()
    akhir['Tahun'] += 1
    df = pd.concat([df, akhir], ignore_index=True).sort_values(['Negara', 'Tahun']).reset_index(drop=True)

    g = df.groupby('Negara')
    df['Prod_lag1'] = g['Produktivitas_kg_ha'].shift(1)
    df['Prod_lag2'] = g['Produktivitas_kg_ha'].shift(2)
    df['Prod_lag3'] = g['Produktivitas_kg_ha'].shift(3)
    df['Prod_rata3'] = df[['Prod_lag1', 'Prod_lag2', 'Prod_lag3']].mean(axis=1)
    luas1, luas2 = g['Luas_panen_ha'].shift(1), g['Luas_panen_ha'].shift(2)
    df['Log_luas_lag1'] = np.log10(luas1)
    df['Log_produksi_lag1'] = np.log10(g['Produksi_ton'].shift(1))
    df['Pertumbuhan_luas_lag1'] = np.log10(luas1) - np.log10(luas2)
    df['Pangsa_lag1'] = g['Pangsa_produksi'].shift(1)
    for b in DAFTAR_BENUA:
        df[f'Benua_{b}'] = (df['Benua'] == b).astype(int)
    return df.dropna(subset=[f for f in FITUR_MODEL if f != 'Tahun']).reset_index(drop=True)


def fitur_manual(tabel, total_produksi):
    """Fitur dari input manual / CSV (kolom KOLOM_UPLOAD)."""
    df = tabel.copy()
    for k in ['Prod_t1', 'Prod_t2', 'Prod_t3']:
        df[k] = df[k].clip(BATAS['batas_bawah_iqr'], BATAS['batas_atas_iqr'])
    tahun_lalu = df['Tahun_prediksi'] - 1
    total = tahun_lalu.map(total_produksi).fillna(total_produksi.iloc[-1])

    X = pd.DataFrame({
        'Prod_lag1': df['Prod_t1'], 'Prod_lag2': df['Prod_t2'], 'Prod_lag3': df['Prod_t3'],
        'Prod_rata3': df[['Prod_t1', 'Prod_t2', 'Prod_t3']].mean(axis=1),
        'Log_luas_lag1': np.log10(df['Luas_t1']),
        'Log_produksi_lag1': np.log10(df['Produksi_t1']),
        'Pertumbuhan_luas_lag1': np.log10(df['Luas_t1']) - np.log10(df['Luas_t2']),
        'Pangsa_lag1': df['Produksi_t1'] / total,
        'Tahun': df['Tahun_prediksi'],
    })
    for b in DAFTAR_BENUA:
        X[f'Benua_{b}'] = (df['Benua'] == b).astype(int)
    return X


def siapkan(X, pakai_scaler):
    X = X[FITUR_MODEL].astype(float).copy()
    if pakai_scaler:
        X[FITUR_NUMERIK] = M['scaler'].transform(X[FITUR_NUMERIK])
    return X


def prediksi(X):
    """Kembalikan prediksi produktivitas, kelas, dan peluang setiap kelas."""
    info = M['info']
    pred = M['reg'].predict(siapkan(X, info['regresi_pakai_scaler']))
    Xk = siapkan(X, info['klasifikasi_pakai_scaler'])
    kelas = M['kls'].predict(Xk)
    proba = pd.DataFrame(M['kls'].predict_proba(Xk),
                         columns=[f'Peluang_{LABEL_KELAS[c]}' for c in M['kls'].classes_])
    hasil = pd.DataFrame({'Prediksi_produktivitas_kg_ha': pred.round(1),
                          'Kelas': [LABEL_KELAS[k] for k in kelas]})
    return pd.concat([hasil, proba.round(3)], axis=1)


@st.cache_data
def prediksi_semua_tahun():
    f = fitur_panel(D['panel'])
    return pd.concat([f[['Negara', 'Tahun', 'Benua', 'Produktivitas_kg_ha']].reset_index(drop=True),
                      prediksi(f).reset_index(drop=True)], axis=1)


def unduh_csv(df, nama, label='Unduh hasil (CSV)'):
    st.download_button(label, df.to_csv(index=False).encode('utf-8'), file_name=nama, mime='text/csv')


PRED = prediksi_semua_tahun()
TOTAL_PRODUKSI = D['panel'].groupby('Tahun')['Produksi_ton'].sum()
TAHUN_AKHIR = int(D['panel']['Tahun'].max())

# ------------------------------------------------------------------ tampilan
st.sidebar.title('🌴 Sawit FAOSTAT')
halaman = st.sidebar.radio('Menu', ['Beranda', 'Prediksi per Negara', 'Klasifikasi Semua Negara',
                                    'Input Manual', 'Upload CSV', 'Pengelompokan Negara',
                                    'Feature Importance'])
st.sidebar.caption(f"Model regresi: {M['info']['model_regresi']}  \n"
                   f"Model klasifikasi: {M['info']['model_klasifikasi']}  \n"
                   f"Data FAOSTAT QCL 1961–{TAHUN_AKHIR}")

if halaman == 'Beranda':
    st.title('Prediksi dan Klasifikasi Produktivitas Kelapa Sawit')
    st.write('Aplikasi ini memprediksi produktivitas tandan buah segar (TBS) sawit setiap negara pada tahun '
             'berikutnya, mengklasifikasikannya ke kelas Rendah, Sedang, atau Tinggi, dan mengelompokkan negara '
             f'produsen berdasarkan data FAOSTAT 1961–{TAHUN_AKHIR}.')
    c1, c2, c3 = st.columns(3)
    c1.metric('Jumlah negara', D['panel']['Negara'].nunique())
    c2.metric('Jumlah data negara-tahun', f"{len(D['panel']):,}".replace(',', '.'))
    c3.metric('Jumlah kelompok negara', M['info']['k_klaster'])

    st.subheader('Kelas produktivitas')
    st.write(f"Rendah: < {BATAS['tertil_1']:,.1f} kg/ha · Sedang: {BATAS['tertil_1']:,.1f}–{BATAS['tertil_2']:,.1f} kg/ha"
             f" · Tinggi: > {BATAS['tertil_2']:,.1f} kg/ha (batas tertil dari data latih).")
    st.subheader('Hasil pengujian model (data uji 2019–2024)')
    a, b = st.columns(2)
    a.write('**Regresi**')
    a.dataframe(D['uji_reg'].round(3), hide_index=True)
    b.write('**Klasifikasi**')
    b.dataframe(D['uji_kls'].round(3), hide_index=True)

elif halaman == 'Prediksi per Negara':
    st.title('Prediksi Produktivitas per Negara')
    negara_list = sorted(PRED['Negara'].unique())
    awal = negara_list.index('Indonesia') if 'Indonesia' in negara_list else 0
    negara = st.selectbox('Pilih negara', negara_list, index=awal)
    x = PRED[PRED['Negara'] == negara]
    depan = x[x['Produktivitas_kg_ha'].isna()].iloc[-1]
    hist = x[x['Produktivitas_kg_ha'].notna()]

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Prediksi {int(depan['Tahun'])}", f"{depan['Prediksi_produktivitas_kg_ha']:,.0f} kg/ha",
              f"{depan['Prediksi_produktivitas_kg_ha'] - hist['Produktivitas_kg_ha'].iloc[-1]:,.0f} dari tahun lalu")
    c2.metric('Kelas', depan['Kelas'])
    c3.metric('Benua', depan['Benua'])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(hist['Tahun'], hist['Produktivitas_kg_ha'], marker='o', markersize=3, label='Aktual')
    ax.plot(hist['Tahun'], hist['Prediksi_produktivitas_kg_ha'], linestyle='--', label='Prediksi model')
    ax.scatter([depan['Tahun']], [depan['Prediksi_produktivitas_kg_ha']], color='red', s=80, zorder=5,
               label=f"Prediksi {int(depan['Tahun'])}")
    ax.axhline(BATAS['tertil_1'], color='grey', linestyle=':', linewidth=1)
    ax.axhline(BATAS['tertil_2'], color='grey', linestyle=':', linewidth=1)
    ax.set_xlabel('Tahun')
    ax.set_ylabel('Produktivitas (kg/ha)')
    ax.set_title(negara)
    ax.legend()
    st.pyplot(fig)

    st.write('**Peluang setiap kelas**')
    st.bar_chart(depan[[c for c in PRED.columns if c.startswith('Peluang_')]].astype(float).rename(
        lambda c: c.replace('Peluang_', '')))
    tampil = hist[['Tahun', 'Produktivitas_kg_ha', 'Prediksi_produktivitas_kg_ha', 'Kelas']].tail(10)
    st.write('**10 tahun terakhir**')
    st.dataframe(tampil, hide_index=True)

elif halaman == 'Klasifikasi Semua Negara':
    st.title('Klasifikasi Kelas Produktivitas Semua Negara')
    depan = PRED[PRED['Produktivitas_kg_ha'].isna()].drop(columns='Produktivitas_kg_ha')
    depan = depan.sort_values('Prediksi_produktivitas_kg_ha', ascending=False).reset_index(drop=True)
    st.write('Prediksi untuk satu tahun setelah data terakhir setiap negara.')
    c = depan['Kelas'].value_counts()
    k1, k2, k3 = st.columns(3)
    k1.metric('Rendah', int(c.get('Rendah', 0)))
    k2.metric('Sedang', int(c.get('Sedang', 0)))
    k3.metric('Tinggi', int(c.get('Tinggi', 0)))
    pilih = st.multiselect('Filter kelas', ['Rendah', 'Sedang', 'Tinggi'], default=['Rendah', 'Sedang', 'Tinggi'])
    tampil = depan[depan['Kelas'].isin(pilih)]
    st.dataframe(tampil, hide_index=True)
    unduh_csv(tampil, 'klasifikasi_semua_negara.csv')

elif halaman == 'Input Manual':
    st.title('Prediksi dari Input Manual')
    with st.form('form_manual'):
        a, b = st.columns(2)
        negara = a.text_input('Nama negara', 'Negara X')
        benua = b.selectbox('Benua', DAFTAR_BENUA, index=2)
        tahun = a.number_input('Tahun yang diprediksi', 1965, 2100, TAHUN_AKHIR + 1)
        st.write('**Produktivitas 3 tahun terakhir (kg/ha)**')
        p1, p2, p3 = st.columns(3)
        prod1 = p1.number_input('Tahun lalu (t-1)', 1.0, 100000.0, 17000.0)
        prod2 = p2.number_input('2 tahun lalu (t-2)', 1.0, 100000.0, 16500.0)
        prod3 = p3.number_input('3 tahun lalu (t-3)', 1.0, 100000.0, 16800.0)
        st.write('**Luas panen dan produksi**')
        l1, l2, l3 = st.columns(3)
        luas1 = l1.number_input('Luas panen tahun lalu (ha)', 1.0, 1e9, 14000000.0)
        luas2 = l2.number_input('Luas panen 2 tahun lalu (ha)', 1.0, 1e9, 13800000.0)
        produksi1 = l3.number_input('Produksi tahun lalu (ton)', 1.0, 1e10, 238000000.0)
        kirim = st.form_submit_button('Prediksi')
    if kirim:
        masukan = pd.DataFrame([[negara, benua, tahun, prod1, prod2, prod3, luas1, luas2, produksi1]],
                               columns=KOLOM_UPLOAD)
        hasil = pd.concat([masukan[['Negara', 'Tahun_prediksi']], prediksi(fitur_manual(masukan, TOTAL_PRODUKSI))],
                          axis=1)
        r = hasil.iloc[0]
        c1, c2 = st.columns(2)
        c1.metric(f'Prediksi produktivitas {int(tahun)}', f"{r['Prediksi_produktivitas_kg_ha']:,.0f} kg/ha")
        c2.metric('Kelas produktivitas', r['Kelas'])
        st.bar_chart(r[[c for c in hasil.columns if c.startswith('Peluang_')]].astype(float).rename(
            lambda c: c.replace('Peluang_', '')))
        unduh_csv(hasil, 'prediksi_manual.csv')

elif halaman == 'Upload CSV':
    st.title('Prediksi Massal dari File CSV')
    st.write('Format kolom: ' + ', '.join(f'`{k}`' for k in KOLOM_UPLOAD) +
             '. `t1` = tahun lalu, `t2` = 2 tahun lalu, `t3` = 3 tahun lalu. Benua: ' + ', '.join(DAFTAR_BENUA) + '.')
    contoh = pd.DataFrame([['Negara A', 'Asia', TAHUN_AKHIR + 1, 17000, 16500, 16800, 14000000, 13800000, 238000000],
                           ['Negara B', 'Afrika', TAHUN_AKHIR + 1, 2600, 2550, 2500, 3200000, 3150000, 8300000]],
                          columns=KOLOM_UPLOAD)
    unduh_csv(contoh, 'template_prediksi.csv', 'Unduh template CSV')
    berkas = st.file_uploader('Unggah file CSV', type='csv')
    if berkas is not None:
        tabel = pd.read_csv(berkas)
        kurang = [k for k in KOLOM_UPLOAD if k not in tabel.columns]
        if kurang:
            st.error('Kolom berikut tidak ditemukan: ' + ', '.join(kurang))
        elif tabel[KOLOM_UPLOAD[2:]].isna().any().any() or (tabel[KOLOM_UPLOAD[3:]] <= 0).any().any():
            st.error('Nilai angka tidak boleh kosong, nol, atau negatif.')
        elif not tabel['Benua'].isin(DAFTAR_BENUA).all():
            st.error('Nilai Benua harus salah satu dari: ' + ', '.join(DAFTAR_BENUA))
        else:
            hasil = pd.concat([tabel[['Negara', 'Tahun_prediksi']].reset_index(drop=True),
                               prediksi(fitur_manual(tabel, TOTAL_PRODUKSI))], axis=1)
            st.success(f'{len(hasil)} baris berhasil diprediksi.')
            st.dataframe(hasil, hide_index=True)
            unduh_csv(hasil, 'hasil_prediksi_massal.csv')

elif halaman == 'Pengelompokan Negara':
    st.title('Pengelompokan Negara Produsen (K-Means)')
    kl, profil = D['klaster'], D['profil']
    st.write(f"Negara dikelompokkan menjadi **{M['info']['k_klaster']} klaster** berdasarkan rata-rata produktivitas, "
             'tren produktivitas, luas panen, dan pangsa produksi pada 10 tahun terakhir.')
    tampil = profil[['Klaster', 'Jumlah_negara', 'Rata_produktivitas_10th', 'Tren_produktivitas',
                     'Rata_luas_ha', 'Pangsa_%']].round(2)
    st.dataframe(tampil, hide_index=True)

    fig, ax = plt.subplots(figsize=(11, 6))
    for k, x in kl.groupby('Klaster'):
        ax.scatter(x['Log_pangsa_10th'], x['Rata_produktivitas_10th'], s=70, label=f'Klaster {k}')
    for _, r in kl.iterrows():
        ax.annotate(r['Negara'], (r['Log_pangsa_10th'], r['Rata_produktivitas_10th']), fontsize=7,
                    xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('Log10 pangsa produksi dunia (10 tahun terakhir)')
    ax.set_ylabel('Rata-rata produktivitas (kg/ha)')
    ax.legend()
    st.pyplot(fig)

    for k, x in kl.groupby('Klaster'):
        st.write(f'**Klaster {k}** ({len(x)} negara): ' + ', '.join(x['Negara']))
    unduh_csv(kl, 'hasil_klaster.csv')

elif halaman == 'Feature Importance':
    st.title('Feature Importance Random Forest')
    imp = D['importance']
    pilih = st.radio('Model', ['Regresi', 'Klasifikasi'], horizontal=True)
    x = imp.sort_values(pilih)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(x['Fitur'], x[pilih])
    ax.set_xlabel('Tingkat kepentingan')
    ax.set_title(f'Random Forest {pilih}')
    st.pyplot(fig)
    st.dataframe(imp.sort_values(pilih, ascending=False).round(4), hide_index=True)
