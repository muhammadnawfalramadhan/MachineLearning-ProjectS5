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


# ------------------------------------------------------------------ pembacaan file upload yang fleksibel
import io
import re

BENUA_NEGARA = {
    'Oseania': ['Papua New Guinea', 'Solomon', 'Vanuatu', 'Fiji', 'Samoa', 'Kiribati'],
    'Asia': ['Indonesia', 'Malaysia', 'Thailand', 'China', 'Philippines', 'Cambodia', 'Myanmar', 'India',
             'Sri Lanka', 'Viet Nam', 'Vietnam', 'Brunei', 'Bangladesh', 'Lao'],
    'Afrika': ['Nigeria', 'Ghana', 'Ivoire', 'Cameroon', 'Congo', 'Angola', 'Benin', 'Togo', 'Guinea',
               'Sierra Leone', 'Liberia', 'Gabon', 'Gambia', 'Senegal', 'Madagascar', 'Tanzania',
               'Central African', 'Sao Tome', 'Burundi', 'Uganda', 'Kenya', 'Mozambique', 'Rwanda',
               'Ethiopia', 'Mali', 'Burkina', 'Zambia', 'Malawi'],
    'Amerika': ['Colombia', 'Ecuador', 'Guatemala', 'Honduras', 'Brazil', 'Costa Rica', 'Peru', 'Mexico',
                'Venezuela', 'Panama', 'Paraguay', 'Nicaragua', 'Dominican', 'Suriname', 'Bolivia', 'Haiti',
                'Jamaica', 'Guyana', 'El Salvador', 'Belize', 'Trinidad'],
}
ALIAS_BENUA = {'afrika': 'Afrika', 'africa': 'Afrika', 'amerika': 'Amerika', 'america': 'Amerika',
               'americas': 'Amerika', 'amerika_selatan': 'Amerika', 'amerika_tengah': 'Amerika',
               'south_america': 'Amerika', 'central_america': 'Amerika', 'asia': 'Asia',
               'oseania': 'Oseania', 'oceania': 'Oseania', 'australia': 'Oseania'}

# nama kolom yang dikenali (setelah dinormalisasi: huruf kecil, spasi/tanda baca -> _)
ALIAS_KOLOM = {
    'Negara': ['negara', 'country', 'area', 'nama_negara'],
    'Benua': ['benua', 'continent', 'region', 'wilayah'],
    'Tahun_prediksi': ['tahun_prediksi', 'tahun_yang_diprediksi', 'prediction_year', 'tahun', 'year'],
    'Prod_t1': ['prod_t1', 'produktivitas_t1', 'yield_t1', 'prod_t_1', 'produktivitas_tahun_lalu'],
    'Prod_t2': ['prod_t2', 'produktivitas_t2', 'yield_t2', 'prod_t_2'],
    'Prod_t3': ['prod_t3', 'produktivitas_t3', 'yield_t3', 'prod_t_3'],
    'Luas_t1': ['luas_t1', 'luas_panen_t1', 'area_t1', 'luas_t_1', 'luas_panen_tahun_lalu'],
    'Luas_t2': ['luas_t2', 'luas_panen_t2', 'area_t2', 'luas_t_2'],
    'Produksi_t1': ['produksi_t1', 'production_t1', 'produksi_t_1', 'produksi_tahun_lalu'],
}
ALIAS_PANEL = {
    'Negara': ['negara', 'country', 'area'],
    'Tahun': ['tahun', 'year'],
    'Luas': ['luas_panen_ha', 'luas_panen', 'luas', 'area_harvested', 'area_harvested_ha'],
    'Produksi': ['produksi_ton', 'produksi', 'production', 'production_t', 'production_ton'],
    'Produktivitas': ['produktivitas_kg_ha', 'produktivitas', 'yield', 'yield_kg_ha'],
    'Benua': ['benua', 'continent', 'region'],
}


def norm(teks):
    return re.sub(r'[^a-z0-9]+', '_', str(teks).strip().lower()).strip('_')


def cari_kolom(kolom_ada, alias):
    peta = {norm(k): k for k in kolom_ada}
    for a in alias:
        if a in peta:
            return peta[a]
    return None


def ke_angka(seri):
    """Mengubah teks angka ke float: mendukung 17000, 17.000, 17,000, 9545,5, 9545.5, 1.234.567,8"""
    if pd.api.types.is_numeric_dtype(seri):
        return seri.astype(float)

    def satu(x):
        if pd.isna(x):
            return np.nan
        s = re.sub(r'[^0-9,.\-]', '', str(x))
        if s in ('', '-', '.', ','):
            return np.nan
        if ',' in s and '.' in s:
            s = s.replace('.', '').replace(',', '.') if s.rfind(',') > s.rfind('.') else s.replace(',', '')
        elif ',' in s:
            s = s.replace(',', '') if re.fullmatch(r'-?\d{1,3}(,\d{3})+', s) else s.replace(',', '.')
        elif re.fullmatch(r'-?\d{1,3}(\.\d{3})+', s):
            s = s.replace('.', '')
        try:
            return float(s)
        except ValueError:
            return np.nan
    return seri.map(satu)


def tebak_benua(negara):
    for b, daftar in BENUA_NEGARA.items():
        if any(k.lower() in str(negara).lower() for k in daftar):
            return b
    return None


def rapikan_benua(nilai, negara):
    b = ALIAS_BENUA.get(norm(nilai)) if pd.notna(nilai) and str(nilai).strip() else None
    return b or tebak_benua(negara)


def baca_berkas(berkas):
    """Membaca CSV (pemisah , ; tab atau |, encoding UTF-8/latin-1) atau Excel."""
    data = berkas.getvalue()
    if berkas.name.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(io.BytesIO(data))
    for enc in ['utf-8-sig', 'latin-1']:
        try:
            teks = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    baris1 = teks.splitlines()[0] if teks.strip() else ''
    sep = max([',', ';', '\t', '|'], key=baris1.count)
    return pd.read_csv(io.StringIO(teks), sep=sep, dtype=str, skipinitialspace=True)


def deteksi_format(df):
    k = {norm(c) for c in df.columns}
    if {'area', 'element', 'year', 'value'} <= k:
        return 'faostat'
    if cari_kolom(df.columns, ALIAS_KOLOM['Prod_t1']):
        return 'ringkas'
    if cari_kolom(df.columns, ALIAS_PANEL['Negara']) and cari_kolom(df.columns, ALIAS_PANEL['Tahun']) and \
            cari_kolom(df.columns, ALIAS_PANEL['Luas']) and cari_kolom(df.columns, ALIAS_PANEL['Produksi']):
        return 'panel'
    return None


def faostat_ke_panel(df):
    kol = {norm(c): c for c in df.columns}
    x = df.copy()
    if 'item' in kol:
        x = x[x[kol['item']].astype(str).str.lower().str.contains('oil palm fruit')]
    peta_el = {'area_harvested': 'Luas', 'production': 'Produksi', 'yield': 'Produktivitas'}
    x['_el'] = x[kol['element']].map(lambda e: peta_el.get(norm(e)))
    x = x[x['_el'].notna()]
    x['_area'] = x[kol['area']].astype(str).str.strip()
    if (x['_area'] == 'China, mainland').any():
        x = x[x['_area'] != 'China']
        x['_area'] = x['_area'].replace({'China, mainland': 'China'})
    x['_nilai'] = ke_angka(x[kol['value']])
    x['_tahun'] = ke_angka(x[kol['year']])
    panel = x.pivot_table(index=['_area', '_tahun'], columns='_el', values='_nilai', aggfunc='first').reset_index()
    panel.columns.name = None
    return panel.rename(columns={'_area': 'Negara', '_tahun': 'Tahun'})


def panel_baku(df):
    out = pd.DataFrame({'Negara': df[cari_kolom(df.columns, ALIAS_PANEL['Negara'])].astype(str).str.strip(),
                        'Tahun': ke_angka(df[cari_kolom(df.columns, ALIAS_PANEL['Tahun'])])})
    for nama in ['Luas', 'Produksi', 'Produktivitas']:
        k = cari_kolom(df.columns, ALIAS_PANEL[nama])
        out[nama] = ke_angka(df[k]) if k else np.nan
    kb = cari_kolom(df.columns, ALIAS_PANEL['Benua'])
    out['Benua'] = df[kb] if kb else np.nan
    return out


def panel_ke_ringkas(panel):
    """Satu baris per negara: 3 tahun terakhir berurutan yang lengkap -> prediksi tahun berikutnya."""
    p = panel.copy()
    if 'Benua' not in p.columns:
        p['Benua'] = np.nan
    p['Produktivitas'] = p['Produktivitas'].fillna(p['Produksi'] * 1000 / p['Luas'])
    p = p.dropna(subset=['Negara', 'Tahun', 'Luas', 'Produksi', 'Produktivitas'])
    p = p[(p['Luas'] > 0) & (p['Produksi'] > 0)].sort_values(['Negara', 'Tahun'])
    hasil, dilewati = [], []
    for negara, x in p.groupby('Negara'):
        x = x.drop_duplicates('Tahun', keep='last').set_index('Tahun')
        akhir = x.index.max()
        if not all(t in x.index for t in [akhir, akhir - 1, akhir - 2]):
            dilewati.append(negara)
            continue
        hasil.append({'Negara': negara, 'Benua': x['Benua'].dropna().iloc[-1] if x['Benua'].notna().any() else np.nan,
                      'Tahun_prediksi': int(akhir) + 1,
                      'Prod_t1': x.loc[akhir, 'Produktivitas'], 'Prod_t2': x.loc[akhir - 1, 'Produktivitas'],
                      'Prod_t3': x.loc[akhir - 2, 'Produktivitas'],
                      'Luas_t1': x.loc[akhir, 'Luas'], 'Luas_t2': x.loc[akhir - 1, 'Luas'],
                      'Produksi_t1': x.loc[akhir, 'Produksi']})
    total = p.groupby('Tahun')['Produksi'].sum()
    return pd.DataFrame(hasil, columns=KOLOM_UPLOAD), dilewati, total


def ringkas_baku(df):
    out = pd.DataFrame(index=df.index)
    for kolom, alias in ALIAS_KOLOM.items():
        k = cari_kolom(df.columns, alias)
        out[kolom] = df[k] if k else np.nan
    for kolom in KOLOM_UPLOAD[2:]:
        out[kolom] = ke_angka(out[kolom])
    return out


def validasi(tabel):
    """Kembalikan (baris valid, baris ditolak beserta alasannya)."""
    t = tabel.copy()
    t['Negara'] = t['Negara'].fillna('').astype(str).str.strip()
    t['Benua'] = [rapikan_benua(b, n) for b, n in zip(t['Benua'], t['Negara'])]
    alasan = []
    for _, r in t.iterrows():
        a = []
        if pd.isna(r['Benua']) or not r['Benua']:
            a.append('benua tidak dikenali')
        kosong = [k for k in KOLOM_UPLOAD[2:] if pd.isna(r[k])]
        if kosong:
            a.append('kosong/bukan angka: ' + ', '.join(kosong))
        nonpositif = [k for k in KOLOM_UPLOAD[3:] if pd.notna(r[k]) and r[k] <= 0]
        if nonpositif:
            a.append('nol/negatif: ' + ', '.join(nonpositif))
        alasan.append('; '.join(a))
    t['Alasan'] = alasan
    return t[t['Alasan'] == ''].drop(columns='Alasan').reset_index(drop=True), t[t['Alasan'] != '']


PRED = prediksi_semua_tahun()
TOTAL_PRODUKSI = D['panel'].groupby('Tahun')['Produksi_ton'].sum()
TAHUN_AKHIR = int(D['panel']['Tahun'].max())

# ------------------------------------------------------------------ gaya tampilan
HIJAU, HIJAU_TUA, ORANYE = '#2E7D32', '#1B5E20', '#F57C00'
WARNA_KELAS = {'Rendah': '#E53935', 'Sedang': '#FBC02D', 'Tinggi': '#43A047'}
WARNA_KLASTER = ['#2E7D32', '#F57C00', '#1E88E5', '#8E24AA', '#E53935', '#00897B', '#6D4C41', '#546E7A']

st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}
h1, h2, h3 {color: #1B5E20;}
.hero {background: linear-gradient(120deg, #1B5E20 0%, #43A047 60%, #9CCC65 100%);
       color: white; padding: 28px 32px; border-radius: 16px; margin-bottom: 24px;}
.hero h1 {color: white; margin: 0 0 6px 0; font-size: 2rem;}
.hero p {color: #F1F8E9; margin: 0; font-size: 1.02rem;}
.kartu {background: white; border: 1px solid #E0E0E0; border-radius: 14px; padding: 16px 18px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06); min-height: 112px;}
.kartu .label {color: #616161; font-size: 0.85rem; margin-bottom: 4px;}
.kartu .nilai {color: #1B5E20; font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.kartu .sub {color: #757575; font-size: 0.8rem; margin-top: 4px;}
.badge {display: inline-block; padding: 4px 14px; border-radius: 999px; color: white;
        font-weight: 700; font-size: 1.1rem;}
.judul-hal {font-size: 1.9rem; font-weight: 700; color: #1B5E20; margin-bottom: 0;}
.ket-hal {color: #616161; margin-top: 2px; margin-bottom: 18px;}
section[data-testid="stSidebar"] {background: #F1F8E9;}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] strong {color: #212121 !important;}
.pbar {margin: 6px 0 10px 0;}
.pbar .atas {display: flex; justify-content: space-between; font-size: 0.9rem; color: #424242;}
.pbar .jalur {background: #EEEEEE; border-radius: 999px; height: 12px; overflow: hidden;}
.pbar .isi {height: 12px; border-radius: 999px;}
[data-testid="stSidebarNav"] a {border-radius: 8px; margin: 2px 0;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background: #C8E6C9;}
[data-testid="stSidebarNav"] a[aria-current="page"] span {color: #1B5E20 !important; font-weight: 600;}
.footer {color: #9E9E9E; font-size: 0.8rem; text-align: center; margin-top: 40px;}
</style>
""", unsafe_allow_html=True)


def angka(x, desimal=0):
    """Format angka gaya Indonesia: 12.345,6"""
    s = f'{x:,.{desimal}f}'
    return s.replace(',', '#').replace('.', ',').replace('#', '.')


def kartu(label, nilai, sub=''):
    st.markdown(f'<div class="kartu"><div class="label">{label}</div><div class="nilai">{nilai}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def kartu_kelas(label, kelas, sub=''):
    st.markdown(f'<div class="kartu"><div class="label">{label}</div>'
                f'<span class="badge" style="background:{WARNA_KELAS[kelas]}">{kelas}</span>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def judul(teks, ket=''):
    st.markdown(f'<div class="judul-hal">{teks}</div><div class="ket-hal">{ket}</div>', unsafe_allow_html=True)


def rapikan(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3)


def grafik_peluang(baris):
    html = ''
    for k in ['Rendah', 'Sedang', 'Tinggi']:
        v = float(baris.get(f'Peluang_{k}', 0))
        html += (f'<div class="pbar"><div class="atas"><span>{k}</span><b>{v * 100:.1f}%</b></div>'
                 f'<div class="jalur"><div class="isi" style="width:{v * 100:.1f}%; background:{WARNA_KELAS[k]}"></div>'
                 f'</div></div>')
    st.markdown(html, unsafe_allow_html=True)


KONFIG_TABEL = {
    'Prediksi_produktivitas_kg_ha': st.column_config.NumberColumn('Prediksi (kg/ha)', format='%.0f'),
    'Peluang_Rendah': st.column_config.ProgressColumn('Peluang Rendah', min_value=0, max_value=1, format='%.2f'),
    'Peluang_Sedang': st.column_config.ProgressColumn('Peluang Sedang', min_value=0, max_value=1, format='%.2f'),
    'Peluang_Tinggi': st.column_config.ProgressColumn('Peluang Tinggi', min_value=0, max_value=1, format='%.2f'),
    'Aktual (kg/ha)': st.column_config.NumberColumn('Aktual (kg/ha)', format='%.0f'),
    'Tahun': st.column_config.NumberColumn('Tahun', format='%d'),
    'Tahun_prediksi': st.column_config.NumberColumn('Tahun prediksi', format='%d'),
}


def tabel_kelas(df):
    gaya = df.style.map(lambda v: f'background-color: {WARNA_KELAS[v]}; color: white; font-weight: 600'
                        if v in WARNA_KELAS else '', subset=['Kelas'])
    st.dataframe(gaya, hide_index=True, column_config=KONFIG_TABEL)


# ------------------------------------------------------------------ halaman
def tampil(halaman):
    if halaman == 'Beranda':
        st.markdown(f"""<div class="hero"><h1>Prediksi & Klasifikasi Produktivitas Kelapa Sawit</h1>
        <p>Memprediksi produktivitas tandan buah segar (TBS) sawit setiap negara pada tahun berikutnya,
        mengklasifikasikannya ke kelas Rendah, Sedang, atau Tinggi, dan mengelompokkan negara produsen
        berdasarkan data FAOSTAT 1961–{TAHUN_AKHIR}.</p></div>""", unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kartu('Negara produsen', D['panel']['Negara'].nunique())
        with c2:
            kartu('Data negara-tahun', angka(len(D['panel'])))
        with c3:
            kartu('Rentang tahun', f"{int(D['panel']['Tahun'].min())}–{TAHUN_AKHIR}")
        with c4:
            kartu('Kelompok negara', M['info']['k_klaster'], 'hasil K-Means')

        st.subheader('Kelas produktivitas')
        k1, k2, k3 = st.columns(3)
        with k1:
            kartu_kelas('Rendah', 'Rendah', f"di bawah {angka(BATAS['tertil_1'])} kg/ha")
        with k2:
            kartu_kelas('Sedang', 'Sedang', f"{angka(BATAS['tertil_1'])} – {angka(BATAS['tertil_2'])} kg/ha")
        with k3:
            kartu_kelas('Tinggi', 'Tinggi', f"di atas {angka(BATAS['tertil_2'])} kg/ha")
        st.caption('Batas kelas dihitung dari tertil data latih (1964–2012).')

        st.subheader('Hasil pengujian model (data uji 2019–2024)')
        t1, t2 = st.tabs(['Regresi', 'Klasifikasi'])
        with t1:
            st.dataframe(D['uji_reg'].round(3), hide_index=True)
        with t2:
            st.dataframe(D['uji_kls'].round(3), hide_index=True)

        st.subheader('Menu aplikasi')
        m1, m2, m3 = st.columns(3)
        m1.info('**Prediksi per Negara**  \nGrafik historis dan prediksi tahun berikutnya')
        m2.info('**Klasifikasi Semua Negara**  \nKelas produktivitas seluruh negara')
        m3.info('**Input Manual dan Upload CSV**  \nPrediksi dari data sendiri')

    elif halaman == 'Prediksi per Negara':
        judul('Prediksi Produktivitas per Negara', 'Pilih negara untuk melihat riwayat dan prediksi tahun berikutnya.')
        negara_list = sorted(PRED['Negara'].unique())
        awal = negara_list.index('Indonesia') if 'Indonesia' in negara_list else 0
        negara = st.selectbox('Negara', negara_list, index=awal)
        x = PRED[PRED['Negara'] == negara]
        depan = x[x['Produktivitas_kg_ha'].isna()].iloc[-1]
        hist = x[x['Produktivitas_kg_ha'].notna()]
        th = int(depan['Tahun'])
        selisih = depan['Prediksi_produktivitas_kg_ha'] - hist['Produktivitas_kg_ha'].iloc[-1]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kartu(f'Prediksi {th}', f"{angka(depan['Prediksi_produktivitas_kg_ha'])}", 'kg/ha')
        with c2:
            kartu(f'Aktual {th - 1}', f"{angka(hist['Produktivitas_kg_ha'].iloc[-1])}",
                  f"{'▲' if selisih >= 0 else '▼'} {angka(abs(selisih))} kg/ha ke tahun {th}")
        with c3:
            kartu_kelas(f'Kelas {th}', depan['Kelas'])
        with c4:
            kartu('Benua', depan['Benua'])

        st.write('')
        kiri, kanan = st.columns([2.2, 1])
        with kiri:
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.axhspan(0, BATAS['tertil_1'], color=WARNA_KELAS['Rendah'], alpha=0.06)
            ax.axhspan(BATAS['tertil_1'], BATAS['tertil_2'], color=WARNA_KELAS['Sedang'], alpha=0.08)
            ax.axhspan(BATAS['tertil_2'], 1e6, color=WARNA_KELAS['Tinggi'], alpha=0.06)
            ax.plot(hist['Tahun'], hist['Produktivitas_kg_ha'], color=HIJAU, linewidth=2, label='Aktual')
            ax.plot(hist['Tahun'], hist['Prediksi_produktivitas_kg_ha'], color=ORANYE, linestyle='--',
                    linewidth=1.5, label='Prediksi model')
            ax.scatter([th], [depan['Prediksi_produktivitas_kg_ha']], color=ORANYE, s=110, zorder=5,
                       edgecolor='white', linewidth=2, label=f'Prediksi {th}')
            y_min = min(hist['Produktivitas_kg_ha'].min(), depan['Prediksi_produktivitas_kg_ha'])
            y_max = max(hist['Produktivitas_kg_ha'].max(), depan['Prediksi_produktivitas_kg_ha'])
            ax.set_ylim(y_min * 0.85, y_max * 1.08)
            ax.set_xlabel('Tahun')
            ax.set_ylabel('Produktivitas (kg/ha)')
            ax.set_title(f'Produktivitas TBS sawit – {negara}', fontsize=12, color=HIJAU_TUA)
            ax.legend(frameon=False, loc='upper left')
            rapikan(ax)
            fig.tight_layout()
            st.pyplot(fig)
            st.caption('Latar merah, kuning, dan hijau menunjukkan rentang kelas Rendah, Sedang, dan Tinggi.')
        with kanan:
            st.markdown(f'**Peluang kelas tahun {th}**')
            grafik_peluang(depan)
            st.markdown('**10 tahun terakhir**')
            tampil = hist[['Tahun', 'Produktivitas_kg_ha', 'Kelas']].tail(10).iloc[::-1]
            tabel_kelas(tampil.rename(columns={'Produktivitas_kg_ha': 'Aktual (kg/ha)'}))

    elif halaman == 'Klasifikasi Semua Negara':
        judul('Klasifikasi Kelas Produktivitas Semua Negara',
              'Prediksi satu tahun setelah data terakhir setiap negara.')
        depan = PRED[PRED['Produktivitas_kg_ha'].isna()].drop(columns='Produktivitas_kg_ha')
        depan = depan.sort_values('Prediksi_produktivitas_kg_ha', ascending=False).reset_index(drop=True)
        c = depan['Kelas'].value_counts()
        k1, k2, k3 = st.columns(3)
        for kol, kls in zip([k1, k2, k3], ['Rendah', 'Sedang', 'Tinggi']):
            with kol:
                kartu_kelas(f'Jumlah negara kelas {kls}', kls, f"{int(c.get(kls, 0))} negara")
        st.write('')
        a, b = st.columns([2, 1])
        pilih = a.multiselect('Filter kelas', ['Rendah', 'Sedang', 'Tinggi'], default=['Rendah', 'Sedang', 'Tinggi'])
        benua = b.multiselect('Filter benua', DAFTAR_BENUA, default=DAFTAR_BENUA)
        tampil = depan[depan['Kelas'].isin(pilih) & depan['Benua'].isin(benua)]
        tabel_kelas(tampil)
        unduh_csv(tampil, 'klasifikasi_semua_negara.csv')

    elif halaman == 'Input Manual':
        judul('Prediksi dari Input Manual', 'Masukkan data satu negara untuk memperoleh prediksi dan kelas produktivitas.')
        with st.form('form_manual'):
            a, b, c = st.columns(3)
            negara = a.text_input('Nama negara', 'Negara X')
            benua = b.selectbox('Benua', DAFTAR_BENUA, index=2)
            tahun = c.number_input('Tahun yang diprediksi', 1965, 2100, TAHUN_AKHIR + 1)
            st.markdown('**Produktivitas 3 tahun terakhir (kg/ha)**')
            p1, p2, p3 = st.columns(3)
            prod1 = p1.number_input('Tahun lalu (t-1)', 1.0, 100000.0, 17000.0)
            prod2 = p2.number_input('2 tahun lalu (t-2)', 1.0, 100000.0, 16500.0)
            prod3 = p3.number_input('3 tahun lalu (t-3)', 1.0, 100000.0, 16800.0)
            st.markdown('**Luas panen dan produksi**')
            l1, l2, l3 = st.columns(3)
            luas1 = l1.number_input('Luas panen tahun lalu (ha)', 1.0, 1e9, 14000000.0)
            luas2 = l2.number_input('Luas panen 2 tahun lalu (ha)', 1.0, 1e9, 13800000.0)
            produksi1 = l3.number_input('Produksi tahun lalu (ton)', 1.0, 1e10, 238000000.0)
            kirim = st.form_submit_button('Prediksi', type='primary')
        if kirim:
            masukan = pd.DataFrame([[negara, benua, tahun, prod1, prod2, prod3, luas1, luas2, produksi1]],
                                   columns=KOLOM_UPLOAD)
            hasil = pd.concat([masukan[['Negara', 'Tahun_prediksi']], prediksi(fitur_manual(masukan, TOTAL_PRODUKSI))],
                              axis=1)
            r = hasil.iloc[0]
            st.success(f'Prediksi untuk {negara} berhasil dihitung.')
            c1, c2, c3 = st.columns([1, 1, 1.4])
            with c1:
                kartu(f'Prediksi produktivitas {int(tahun)}', angka(r['Prediksi_produktivitas_kg_ha']), 'kg/ha')
            with c2:
                kartu_kelas('Kelas produktivitas', r['Kelas'])
            with c3:
                st.markdown('**Peluang kelas**')
                grafik_peluang(r)
            unduh_csv(hasil, 'prediksi_manual.csv')

    elif halaman == 'Upload CSV':
        judul('Prediksi Massal dari File', 'Unggah data banyak negara sekaligus untuk diprediksi.')
        with st.expander('Format file yang diterima', expanded=False):
            st.markdown(
                '**1. Format ringkas (1 baris = 1 negara)**: kolom `Negara`, `Benua`, `Tahun_prediksi`, '
                '`Prod_t1`, `Prod_t2`, `Prod_t3` (produktivitas 1–3 tahun lalu, kg/ha), `Luas_t1`, `Luas_t2` '
                '(luas panen 1–2 tahun lalu, ha), dan `Produksi_t1` (produksi tahun lalu, ton).\n\n'
                '**2. Data panel per tahun**: kolom `Negara`, `Tahun`, luas panen, produksi, dan produktivitas '
                '(misalnya file `sawit_panel_bersih.csv`). Sistem mengambil 3 tahun terakhir setiap negara.\n\n'
                '**3. Data mentah FAOSTAT**: file unduhan FAOSTAT QCL apa adanya (kolom `Area`, `Element`, `Item`, '
                '`Year`, `Value`). Sistem otomatis menyaring Oil palm fruit, menangani entri China, dan mengubah '
                'formatnya.\n\n'
                '**Fleksibel:** urutan kolom bebas; huruf besar/kecil, spasi, dan tanda hubung pada nama kolom '
                'tidak berpengaruh; pemisah CSV boleh koma, titik koma, atau tab; angka boleh memakai format '
                'Indonesia (17.000 atau 9545,5); kolom tambahan diabaikan; benua boleh kosong (ditebak dari nama '
                'negara) dan boleh ditulis dalam bahasa Inggris; file Excel (.xlsx) juga diterima. Baris yang tidak '
                'valid ditampilkan beserta alasannya, sedangkan baris lain tetap diprediksi.')
        contoh = pd.DataFrame([['Negara A', 'Asia', TAHUN_AKHIR + 1, 17000, 16500, 16800, 14000000, 13800000, 238000000],
                               ['Negara B', 'Afrika', TAHUN_AKHIR + 1, 2600, 2550, 2500, 3200000, 3150000, 8300000]],
                              columns=KOLOM_UPLOAD)
        unduh_csv(contoh, 'template_prediksi.csv', 'Unduh template CSV')
        berkas = st.file_uploader('Unggah file CSV atau Excel', type=['csv', 'txt', 'xlsx', 'xls'])
        if berkas is not None:
            try:
                mentah = baca_berkas(berkas)
            except ImportError:
                st.error('Membaca file Excel membutuhkan paket openpyxl. Simpan file sebagai CSV atau tambahkan '
                         'openpyxl ke requirements.txt.')
                st.stop()
            except Exception as e:
                st.error(f'File tidak dapat dibaca: {e}')
                st.stop()
            mentah = mentah.dropna(how='all')
            if mentah.empty:
                st.error('File kosong.')
                st.stop()
            fmt = deteksi_format(mentah)
            total = TOTAL_PRODUKSI
            if fmt is None:
                st.error('Format file tidak dikenali. Kolom yang ditemukan: ' + ', '.join(map(str, mentah.columns)) +
                         '. Lihat bagian "Format file yang diterima" di atas.')
                st.stop()
            elif fmt == 'ringkas':
                st.info('Format terdeteksi: **ringkas** (1 baris = 1 negara).')
                tabel = ringkas_baku(mentah)
                if tabel['Tahun_prediksi'].isna().all():
                    tabel['Tahun_prediksi'] = float(TAHUN_AKHIR + 1)
                    st.caption(f'Kolom tahun tidak ditemukan, tahun prediksi diisi {TAHUN_AKHIR + 1}.')
            else:
                panel = faostat_ke_panel(mentah) if fmt == 'faostat' else panel_baku(mentah)
                st.info(f"Format terdeteksi: **{'data mentah FAOSTAT' if fmt == 'faostat' else 'data panel per tahun'}** "
                        f"({panel['Negara'].nunique()} negara, tahun {int(panel['Tahun'].min())}–{int(panel['Tahun'].max())}). "
                        'Sistem memakai 3 tahun terakhir setiap negara untuk memprediksi tahun berikutnya.')
                tabel, dilewati, total_up = panel_ke_ringkas(panel)
                total = total_up.combine_first(TOTAL_PRODUKSI).sort_index()
                if dilewati:
                    st.warning('Negara berikut dilewati karena tidak memiliki 3 tahun terakhir yang lengkap dan '
                               'berurutan: ' + ', '.join(dilewati))
            valid, ditolak = validasi(tabel)
            if len(ditolak):
                st.warning(f'{len(ditolak)} baris tidak diprediksi:')
                st.dataframe(ditolak[['Negara', 'Alasan']], hide_index=True)
            if len(valid):
                hasil = pd.concat([valid[['Negara', 'Benua', 'Tahun_prediksi']],
                                   prediksi(fitur_manual(valid, total))], axis=1)
                st.success(f'{len(hasil)} baris berhasil diprediksi.')
                tabel_kelas(hasil)
                unduh_csv(hasil, 'hasil_prediksi_massal.csv')
            else:
                st.error('Tidak ada baris yang dapat diprediksi.')

    elif halaman == 'Pengelompokan Negara':
        judul('Pengelompokan Negara Produsen (K-Means)',
              f"Negara dikelompokkan menjadi {M['info']['k_klaster']} klaster berdasarkan rata-rata produktivitas, "
              'tren produktivitas, luas panen, dan pangsa produksi 10 tahun terakhir.')
        kl, profil = D['klaster'], D['profil']

        fig, ax = plt.subplots(figsize=(11, 5.5))
        for k, x in kl.groupby('Klaster'):
            ax.scatter(x['Log_pangsa_10th'], x['Rata_produktivitas_10th'], s=90, alpha=0.85,
                       color=WARNA_KLASTER[k % len(WARNA_KLASTER)], edgecolor='white', label=f'Klaster {k}')
        for _, r in kl.iterrows():
            ax.annotate(r['Negara'], (r['Log_pangsa_10th'], r['Rata_produktivitas_10th']), fontsize=7,
                        xytext=(4, 3), textcoords='offset points', color='#424242')
        ax.set_xlabel('Log10 pangsa produksi dunia (10 tahun terakhir)')
        ax.set_ylabel('Rata-rata produktivitas (kg/ha)')
        ax.legend(frameon=False, ncol=len(profil), loc='upper center', bbox_to_anchor=(0.5, 1.1))
        rapikan(ax)
        fig.tight_layout()
        st.pyplot(fig)

        kolom = st.columns(min(len(profil), 3))
        for i, (_, p) in enumerate(profil.iterrows()):
            k = int(p['Klaster'])
            anggota = kl.loc[kl['Klaster'] == k, 'Negara']
            warna = WARNA_KLASTER[k % len(WARNA_KLASTER)]
            with kolom[i % len(kolom)]:
                st.markdown(f"""<div class="kartu" style="border-top: 5px solid {warna}; margin-bottom: 14px;">
                <div class="nilai" style="color:{warna}; font-size:1.25rem;">Klaster {k} · {len(anggota)} negara</div>
                <div class="sub" style="font-size:0.85rem; color:#424242;">
                Rata-rata produktivitas: <b>{angka(p['Rata_produktivitas_10th'])} kg/ha</b><br>
                Tren: <b>{'+' if p['Tren_produktivitas'] >= 0 else ''}{angka(p['Tren_produktivitas'], 1)} kg/ha per tahun</b><br>
                Rata-rata luas panen: <b>{angka(p['Rata_luas_ha'])} ha</b><br>
                Pangsa produksi: <b>{angka(p['Pangsa_%'], 2)}%</b></div>
                <div class="sub" style="margin-top:8px;">{', '.join(anggota)}</div></div>""", unsafe_allow_html=True)
        unduh_csv(kl, 'hasil_klaster.csv')

    elif halaman == 'Feature Importance':
        judul('Feature Importance Random Forest', 'Fitur yang paling berpengaruh terhadap prediksi model.')
        imp = D['importance']
        t1, t2 = st.tabs(['Regresi', 'Klasifikasi'])
        for tab, pilih in [(t1, 'Regresi'), (t2, 'Klasifikasi')]:
            with tab:
                x = imp.sort_values(pilih)
                fig, ax = plt.subplots(figsize=(9, 5))
                warna = [HIJAU if v >= x[pilih].max() * 0.1 else '#A5D6A7' for v in x[pilih]]
                ax.barh(x['Fitur'], x[pilih], color=warna)
                for i, v in enumerate(x[pilih]):
                    ax.text(v + x[pilih].max() * 0.01, i, f'{v:.3f}', va='center', fontsize=9)
                ax.set_xlabel('Tingkat kepentingan')
                ax.set_title(f'Random Forest {pilih}', color=HIJAU_TUA)
                ax.spines[['top', 'right']].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig)


HALAMAN = {
    'Prediksi': [('Beranda', ':material/home:'), ('Prediksi per Negara', ':material/show_chart:'),
                 ('Klasifikasi Semua Negara', ':material/table_chart:'), ('Input Manual', ':material/edit_note:'),
                 ('Upload CSV', ':material/upload_file:')],
    'Analisis': [('Pengelompokan Negara', ':material/scatter_plot:'), ('Feature Importance', ':material/bar_chart:')],
}


def buat_halaman(nama):
    def jalankan():
        tampil(nama)
        st.markdown('<div class="footer">Proyek Machine Learning · Kelompok 8 · Politeknik Caltex Riau · '
                    'Data: FAOSTAT</div>', unsafe_allow_html=True)
    return jalankan


navigasi = st.navigation({
    bagian: [st.Page(buat_halaman(nama), title=nama, icon=ikon, default=(nama == 'Beranda'),
                     url_path=nama.lower().replace(' ', '-'))
             for nama, ikon in daftar]
    for bagian, daftar in HALAMAN.items()
})

st.sidebar.markdown(f"**Model regresi**  \n{M['info']['model_regresi']}  \n\n"
                    f"**Model klasifikasi**  \n{M['info']['model_klasifikasi']}  \n\n"
                    f"**Clustering**  \nK-Means (k = {M['info']['k_klaster']})")
st.sidebar.caption(f'Sumber data: FAOSTAT QCL, Oil palm fruit, 1961–{TAHUN_AKHIR}')
navigasi.run()
