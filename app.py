"""Dashboard pendamping wawancara pakar (Subbab 3.2.8). Jalankan: streamlit run app.py"""
import json
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
EMAS, ABU, NAIK, TURUN, HIJAU = "#E9B000", "#9B5DE5", "#E63946", "#1D7CF2", "#06A77D"
ORANYE, GARIS, UNGU, TOSKA = "#F77F00", "#3D348B", "#8338EC", "#00A6A6"
FAKTOR_WARNA = {"Gold": "#E9B000", "Silver": "#00A6A6", "Crude_Oil": "#F77F00", "EUR_USD": "#3A86FF", "USD_CNY": "#FF006E",
                "SP500": "#8338EC", "Inflation": "#2DC653", "Iron_Ore": "#B5651D", "GPR": "#C1121F"}
CADANGAN = ["#F15BB5", "#00BBF9", "#9EF01A", "#FB5607", "#7209B7", "#06D6A0"]
SKALA_WARNA = [[0, "#1D7CF2"], [0.5, "#FFD166"], [1, "#E63946"]]
IMP_COL = "Mean|SHAP| (USD)"
LABEL = {
    "Gold": "Harga emas hari ini", "Silver": "Harga perak", "Crude_Oil": "Harga minyak mentah", "EUR_USD": "Nilai tukar EUR/USD",
    "USD_CNY": "Nilai tukar USD/CNY", "SP500": "Indeks S&P 500", "Inflation": "Proksi inflasi (ETF TIPS)",
    "Iron_Ore": "Harga bijih besi", "GPR": "Indeks risiko geopolitik (GPR)",
}
KET = {
    "Gold": "Harga emas pada hari yang sama, sehari sebelum harga yang diperkirakan.", "Silver": "Mewakili kondisi pasar logam mulia.",
    "Crude_Oil": "Berkaitan dengan pasar energi, aktivitas ekonomi, dan tekanan inflasi.", "EUR_USD": "Mewakili pergerakan pasar valuta asing internasional.",
    "USD_CNY": "Nilai tukar Dolar AS terhadap Yuan Tiongkok.", "SP500": "Mewakili kondisi pasar saham Amerika Serikat.",
    "Inflation": "Harga ETF obligasi terindeks inflasi, dipakai sebagai pendekatan inflasi.", "Iron_Ore": "Mewakili kondisi pasar komoditas logam.",
    "GPR": "Mengukur tingkat risiko geopolitik berdasarkan pemberitaan surat kabar.",
}
PAKAR = ["Pakar 1 - praktisi industri emas", "Pakar 2 - praktisi perbankan"]
NILAI_SESUAI = ["Sesuai", "Sebagian sesuai", "Tidak sesuai"]
ARAH_PAKAR = ["Searah", "Berlawanan", "Tidak menentu", "Tidak ada hubungan"]

KOLOM_SHEET = ["responden", "tanggal", "waktu_simpan", "gold_ditampilkan", "faktor", "peringkat_model", "pengaruh_usd", "porsi_persen",
               "arah_hasil", "kesesuaian", "arah_pakar", "peringkat_pakar", "catatan"]


def simpan_ke_sheets(hasil):
    """Menambahkan baris penilaian ke Google Sheets. Mengembalikan (berhasil, pesan)."""
    try:
        akun = dict(st.secrets["gcp_service_account"])
        url = st.secrets["sheet"]["url"]
    except Exception:
        return False, "belum diatur"
    try:
        import gspread
        ws = gspread.service_account_from_dict(akun).open_by_url(url).sheet1
        if ws.row_values(1) != KOLOM_SHEET:
            if any(ws.row_values(1)):
                return False, "baris pertama Google Sheets tidak sesuai, gunakan sheet kosong"
            ws.update([KOLOM_SHEET], "A1")
        isi = hasil.reindex(columns=KOLOM_SHEET).astype(object).where(hasil.reindex(columns=KOLOM_SHEET).notna(), "")
        ws.append_rows([[int(v) if isinstance(v, float) and v.is_integer() else v if isinstance(v, (int, float, str)) else str(v) for v in baris] for baris in isi.values.tolist()], value_input_option="RAW")
        return True, "Tersimpan ke Google Sheets"
    except Exception as e:
        return False, f"gagal menyimpan ke Google Sheets ({type(e).__name__})"


st.set_page_config(page_title="Faktor yang Berkaitan dengan Harga Emas", layout="wide")


def lb(n):
    return LABEL.get(n, n)


def warna(n):
    return FAKTOR_WARNA.get(n, CADANGAN[sum(map(ord, n)) % len(CADANGAN)])


def wajib(nama):
    path = BASE / nama
    if not path.exists():
        st.error(f"File {nama} tidak ditemukan. Simpan file itu di folder yang sama dengan app.py.")
        st.stop()
    return path


@st.cache_data
def muat_data():
    shap_df = pd.read_csv(wajib("xai_shap_values.csv"), parse_dates=["Date"])
    imp = pd.read_csv(wajib("xai_feature_importance.csv"))
    test = pd.read_csv(wajib("test_scaled.csv"), parse_dates=["Date"])
    fitur = imp["Fitur"].tolist()
    kurang = [c for c in ["actual", "pred", "base"] + [f"shap_{n}" for n in fitur] if c not in shap_df] + [n for n in fitur if n not in test]
    if kurang:
        raise ValueError(f"Kolom tidak ditemukan: {kurang}")
    if len(shap_df) != len(test) or not shap_df["Date"].equals(test["Date"]):
        raise ValueError("Tanggal xai_shap_values.csv dan test_scaled.csv tidak sama. Pastikan keduanya dari split yang sama.")
    nilai, asli = test[fitur].copy(), False
    path = BASE / "scaler_X.pkl"
    if path.exists():
        try:
            sx = joblib.load(path)
            nama = list(getattr(sx, "feature_names_in_", test.columns.drop(["Date", "Target"], errors="ignore")))
            if sx.n_features_in_ == len(fitur) and set(nama) == set(fitur):
                nilai = pd.DataFrame(sx.inverse_transform(test[nama].to_numpy()), columns=nama)[fitur]
                asli = True
        except Exception:
            pass
    if (BASE / "xai_korelasi_fitur.csv").exists():
        korelasi, sumber_kor = pd.read_csv(BASE / "xai_korelasi_fitur.csv", index_col=0).loc[fitur, fitur], "data latih"
    else:
        korelasi, sumber_kor = test[fitur].corr(), "data uji"
    if (BASE / "train_scaled.csv").exists():
        latih = pd.read_csv(BASE / "train_scaled.csv")
        ke_emas, sumber_emas = latih[fitur].corrwith(latih["Target"]), "data latih"
    elif "Target" in test:
        ke_emas, sumber_emas = test[fitur].corrwith(test["Target"]), "data uji"
    else:
        ke_emas, sumber_emas = korelasi["Gold"], "data latih" if sumber_kor == "data latih" else "data uji"
    harian = None
    if (BASE / "prediksi_harian.csv").exists():
        harian = pd.read_csv(BASE / "prediksi_harian.csv", parse_dates=["Date", "date_next"])
        hilang = [c for c in ["Date", "gold_today", "date_next", "pred_next", "actual_next"] if c not in harian]
        if hilang:
            raise ValueError(f"Kolom prediksi_harian.csv tidak ditemukan: {hilang}")
        if len(harian) != len(shap_df) or not harian["Date"].equals(shap_df["Date"]):
            raise ValueError("Tanggal prediksi_harian.csv dan xai_shap_values.csv tidak sama. Pastikan keduanya dari model dan data uji yang sama.")
    return shap_df, imp, test, nilai, fitur, asli, korelasi, sumber_kor, ke_emas, sumber_emas, harian


def ruang_label(fig, nilai, porsi=0.45):
    """Beri ruang kosong di kiri dan kanan batang supaya teks angka tidak menimpa nama faktor."""
    nilai = np.asarray(nilai, float); m = float(np.abs(nilai).max()) or 1.0
    lo, hi = min(0.0, float(nilai.min())), max(0.0, float(nilai.max()))
    fig.update_xaxes(range=[lo - porsi * m if lo < 0 else 0, hi + porsi * m if hi > 0 else 0])


def tampilkan(fig, key, tinggi=440, kanan=10, legenda=False):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=kanan, t=30, b=10), hoverlabel=dict(align="left"), showlegend=legenda,
                      legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, key=key)


RENTANG = {"1 hari": pd.Timedelta(0), "1 minggu": pd.Timedelta(days=7), "1 bulan": pd.Timedelta(days=31), "3 bulan": pd.Timedelta(days=92), "1 tahun": pd.Timedelta(days=365), "Semua": None}


@st.cache_data
def harga_emas_harian(harian, test):
    """Harga emas sebenarnya (USD) untuk semua hari perdagangan, dari kolom Gold di train/val/test_scaled.
    Skala 0-1 dikembalikan ke USD dengan hubungan linear yang dicocokkan pada 200 hari uji (gold_today)."""
    gs = test["Gold"].to_numpy(float); gu = harian["gold_today"].to_numpy(float)
    a, b = np.polyfit(gs, gu, 1)
    bagian, sumber = [test[["Date", "Gold"]]], ["data uji"]
    for nama, label in [("train_scaled.csv", "data latih"), ("val_scaled.csv", "data validasi")]:
        if (BASE / nama).exists():
            bagian.append(pd.read_csv(BASE / nama, usecols=["Date", "Gold"], parse_dates=["Date"])); sumber.append(label)
    semua = pd.concat(bagian).drop_duplicates("Date").sort_values("Date")
    seri = pd.Series(a * semua["Gold"].to_numpy(float) + b, index=pd.DatetimeIndex(semua["Date"]))
    besok = harian.dropna(subset=["date_next"])
    seri = pd.concat([seri, pd.Series(besok["actual_next"].to_numpy(float), index=pd.DatetimeIndex(besok["date_next"]))])
    seri = seri[~seri.index.duplicated(keep="first")].sort_index()
    if len(sumber) == 3:
        return seri, "data latih, validasi, dan uji"
    return seri, "hanya " + ", ".join(sumber) + "; tambahkan train_scaled.csv dan val_scaled.csv agar semua hari tampil"


try:
    df, imp, test, nilai, fitur, asli, korelasi, sumber_kor, ke_emas, sumber_emas, harian = muat_data()
except ValueError as e:
    st.error(str(e))
    st.stop()

phi = df[[f"shap_{n}" for n in fitur]].to_numpy()
y, p = df["actual"].to_numpy(), df["pred"].to_numpy()
tanggal = df["Date"].dt.strftime("%Y-%m-%d").tolist()
err = y - p
mae, mape = np.abs(err).mean(), np.mean(np.abs(err / y)) * 100
skala = "nilai asli" if asli else "skala 0 sampai 1 (0 terendah, 1 tertinggi pada data latih)"


def rho_arah(n):
    return pd.Series(nilai[n].to_numpy()).rank().corr(pd.Series(phi[:, fitur.index(n)]).rank())


def arah(n):
    r = rho_arah(n)
    if r >= 0.3:
        return f"Saat {lb(n)} lebih tinggi, perkiraan harga emas cenderung lebih tinggi."
    if r <= -0.3:
        return f"Saat {lb(n)} lebih tinggi, perkiraan harga emas cenderung lebih rendah."
    return f"Arah pengaruh {lb(n)} tidak konsisten pada data ini."


def arah_hasil(n):
    r = rho_arah(n)
    if r >= 0.3:
        return "Searah"
    if r <= -0.3:
        return "Berlawanan"
    return "Tidak konsisten"


def kekuatan(r):
    a = abs(r)
    kuat = "kuat" if a >= 0.7 else "sedang" if a >= 0.4 else "lemah"
    return f"{'searah' if r > 0 else 'berlawanan arah'}, {kuat}" if a >= 0.1 else "hampir tidak berkaitan"


def peran(q):
    return "besar" if q >= 25 else "sedang" if q >= 10 else "kecil"


st.sidebar.title("Faktor harga emas")
halaman = st.sidebar.radio("Halaman", ["Prediksi harian", "Penilaian pakar"])
ada_gold = "Gold" in fitur
sertakan_gold = st.sidebar.checkbox("Tampilkan harga emas hari ini", value=False) if ada_gold else False
st.sidebar.caption("Hasil ini berasal dari analisis data harian 2019-2026. Pengaruh faktor menunjukkan keterkaitan dengan perkiraan harga emas, bukan bukti sebab-akibat dan bukan rekomendasi investasi.")

data = (imp if sertakan_gold else imp[imp["Fitur"] != "Gold"]).reset_index(drop=True)
tampil = data["Fitur"].tolist()
porsi = (data[IMP_COL] / data[IMP_COL].sum() * 100).to_numpy()
pengaruh = data[IMP_COL].to_numpy()
CATATAN_GOLD = "Harga emas hari ini tetap ikut diperhitungkan, tetapi tidak ditampilkan di sini agar perbedaan antarfaktor lain lebih mudah dinilai."

if halaman == "Prediksi harian":
    st.title("Harga emas hari ini dan perkiraan harga besok")
    if harian is None:
        st.warning("File prediksi_harian.csv belum ada. Jalankan notebook buat_prediksi_harian.ipynb, lalu simpan prediksi_harian.csv di folder yang sama dengan app.py.")
        st.stop()
    st.write(f"Halaman ini menampilkan perkiraan harga emas satu hari ke depan (forward forecasting) pada {len(harian)} hari data uji. "
             "Harga emas dan delapan faktor lain pada suatu hari menjadi dasar perkiraan harga emas pada hari perdagangan berikutnya.")
    st.caption("Tanggal data uji (data yang digunakan dalam penelitian) tersebar pada periode 2019-2026 sehingga tidak selalu berurutan.")

    hj, hp, ha = harian["gold_today"].to_numpy(), harian["pred_next"].to_numpy(), harian["actual_next"].to_numpy()
    ada_int = "lo_0.9" in harian and "hi_0.9" in harian
    lo9, hi9 = (harian["lo_0.9"].to_numpy(), harian["hi_0.9"].to_numpy()) if ada_int else (None, None)
    tgl_besok = harian["date_next"].dt.strftime("%Y-%m-%d").fillna("hari berikutnya").tolist()
    e_h = ha - hp
    idx_f = [fitur.index(n) for n in tampil]
    sub = phi[:, idx_f]
    top = np.abs(sub).argmax(1)
    top_kode = [tampil[j] for j in top]

    st.subheader("Pilih hari")
    pintas = {"Pilih tanggal": None, "Selisih perkiraan terbesar": int(np.abs(e_h).argmax()), "Harga emas tertinggi": int(hj.argmax()), "Harga emas terendah": int(hj.argmin())}
    cara = st.radio("Tampilkan", list(pintas), horizontal=True, key="pintas_harian")
    i = tanggal.index(st.selectbox("Tanggal (hari ini)", tanggal, key="tgl_harian")) if pintas[cara] is None else pintas[cara]

    hari_ini, besok = harian["Date"].iloc[i], harian["date_next"].iloc[i]
    if pd.isna(besok):
        besok = hari_ini + pd.Timedelta(days=1)
    rentang = st.radio("Rentang grafik", list(RENTANG), index=0, horizontal=True, key="rentang_harian")
    seri, sumber_seri = harga_emas_harian(harian, test)
    awal = besok - RENTANG[rentang] if RENTANG[rentang] is not None else seri.index.min()
    seg = seri[(seri.index >= awal) & (seri.index <= besok)]
    if hari_ini not in seg.index:
        seg = pd.concat([seg, pd.Series([hj[i]], index=[hari_ini])]).sort_index()
    seg = seg[seg.index < besok]
    if rentang == "1 hari":                                   # hanya hari ini dan besok
        seg = pd.Series([hj[i], ha[i]], index=[hari_ini, besok])
    HARI = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
    st.markdown(
        f"""<div style="background:#FFF6D6;border-radius:10px;padding:12px 18px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:4px">
        <span>{HARI[hari_ini.weekday()]}, {hari_ini:%d %b %Y}<br><b style="font-size:1.35em">{hj[i]:,.2f} USD</b> <span style="color:#666">harga penutupan hari ini</span></span>
        <span style="text-align:right">Perkiraan {HARI[besok.weekday()]}, {besok:%d %b %Y}<br><b style="font-size:1.35em;color:{UNGU}">{hp[i]:,.2f} USD</b>
        <span style="color:{NAIK if hp[i] >= hj[i] else TURUN}">{'▲' if hp[i] >= hj[i] else '▼'} {abs(hp[i] - hj[i]):,.2f}</span></span></div>""",
        unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=seg.index, y=seg.values, mode="lines", name="Harga emas", line=dict(color=EMAS, width=2.5),
                             fill="tozeroy", fillcolor="rgba(233,176,0,0.15)", hovertemplate="%{x|%d %b %Y}<br>Harga emas: %{y:,.2f} USD<extra></extra>"))
    fig.add_trace(go.Scatter(x=[hari_ini, besok], y=[hj[i], hp[i]], mode="lines", line=dict(color=UNGU, width=2.5, dash="dot"), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[besok], y=[hp[i]], mode="markers", name="Perkiraan besok", marker=dict(size=16, color=UNGU, line=dict(color="white", width=2)),
                             error_y=dict(type="data", symmetric=False, array=[hi9[i] - hp[i]], arrayminus=[hp[i] - lo9[i]], color=UNGU, thickness=2, width=10) if ada_int else None,
                             hovertemplate="Perkiraan %{x|%d %b %Y}: %{y:,.2f} USD" + (f"<br>Rentang 90%: {lo9[i]:,.2f} - {hi9[i]:,.2f} USD" if ada_int else "") + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=[besok], y=[ha[i]], mode="markers", name="Harga sebenarnya besok", marker=dict(size=12, color=TOSKA, symbol="diamond", line=dict(color="white", width=1.5)),
                             hovertemplate="Harga sebenarnya %{x|%d %b %Y}: %{y:,.2f} USD<extra></extra>"))
    fig.add_trace(go.Scatter(x=[hari_ini], y=[hj[i]], mode="markers", name="Hari ini", marker=dict(size=14, color=EMAS, line=dict(color="white", width=2)),
                             hovertemplate="Hari ini %{x|%d %b %Y}: %{y:,.2f} USD<extra></extra>"))
    ymin = min(seg.min(), hp[i], ha[i], lo9[i] if ada_int else hp[i]); ymax = max(seg.max(), hp[i], ha[i], hi9[i] if ada_int else hp[i])
    pad = (ymax - ymin) * 0.08 or 10
    fig.update_yaxes(range=[ymin - pad, ymax + pad], title_text="", tickformat=",.0f", gridcolor="rgba(0,0,0,0.08)", griddash="dot")
    lebar = besok - seg.index.min()
    fig.update_xaxes(title_text="", showgrid=False, range=[seg.index.min() - lebar * (0.15 if rentang == "1 hari" else 0), besok + lebar * (0.15 if rentang == "1 hari" else 0.03)],
                     **({"tickvals": [hari_ini, besok], "ticktext": [f"Hari ini<br>{hari_ini:%d %b %Y}", f"Besok<br>{besok:%d %b %Y}"]} if rentang == "1 hari" else {}))
    fig.update_layout(hovermode="x unified", plot_bgcolor="white")
    tampilkan(fig, f"harian_area_{i}_{rentang}", 420, legenda=True)
    st.caption(f"Harga emas adalah harga penutupan (close) pasar emas internasional dari Yahoo Finance dalam USD per troy ounce, bukan harga jual atau harga beli emas di toko atau aplikasi. "
               f"Area kuning adalah harga emas sebenarnya setiap hari perdagangan ({sumber_seri}). Titik ungu adalah perkiraan harga besok, "
               "dan wajik toska adalah harga besok yang sebenarnya terjadi" + (". Garis tegak pada titik ungu adalah rentang perkiraan 90%." if ada_int else "."))

    st.subheader(f"Hari ini: {tanggal[i]}  →  perkiraan untuk {tgl_besok[i]}")
    k = st.columns(4)
    k[0].metric("Harga emas hari ini", f"{hj[i]:,.2f} USD")
    k[1].metric("Perkiraan harga besok", f"{hp[i]:,.2f} USD", f"{hp[i] - hj[i]:+,.2f} USD dari hari ini")
    k[2].metric("Harga sebenarnya besok", f"{ha[i]:,.2f} USD", f"{ha[i] - hj[i]:+,.2f} USD dari hari ini")
    k[3].metric("Selisih perkiraan dengan harga sebenarnya", f"{hp[i] - ha[i]:+,.2f} USD", delta_color="off")
    if ada_int:
        st.write(f"Rentang perkiraan 90%: **{lo9[i]:,.2f} - {hi9[i]:,.2f} USD**. Harga sebenarnya {'berada di dalam' if lo9[i] <= ha[i] <= hi9[i] else 'berada di luar'} rentang ini.")

    s_i = sub[i]; o = np.argsort(np.abs(s_i))[::-1]
    v, kode = s_i[o], [tampil[j] for j in o]
    naik = [lb(kode[j]) for j in range(len(v)) if v[j] > 0][:2]
    turun = [lb(kode[j]) for j in range(len(v)) if v[j] < 0][:2]
    st.write(f"Faktor paling berpengaruh pada hari ini adalah **{lb(kode[0])}** ({v[0]:+,.2f} USD). Faktor yang mendorong harga naik: **{', '.join(naik) or 'tidak ada'}**. Faktor yang mendorong harga turun: **{', '.join(turun) or 'tidak ada'}**.")
    isi = [float(nilai[n].iloc[i]) for n in kode]
    fig = go.Figure(go.Bar(
        x=v, y=[lb(n) for n in kode], orientation="h", marker_color=[warna(n) for n in kode],
        text=[f"{a:+,.2f} USD" for a in v], textposition="outside", cliponaxis=False, customdata=isi,
        hovertemplate="<b>%{y}</b><br>Dorongan terhadap harga: %{x:+,.2f} USD<br>Nilai faktor: %{customdata:,.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=GARIS, line_width=1)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Dorongan terhadap harga emas besok (USD)")
    ruang_label(fig, v)
    tampilkan(fig, f"faktor_harian_{i}_{sertakan_gold}", 420, kanan=90)
    keterangan = "Batang ke kanan berarti faktor tersebut mendorong harga emas naik, batang ke kiri berarti mendorong harga emas turun."
    if ada_gold and not sertakan_gold:
        keterangan += f" Harga emas hari ini ({float(phi[i, fitur.index('Gold')]):+,.2f} USD) tetap diperhitungkan, tetapi tidak ditampilkan."
    st.caption(keterangan)

else:
    st.title("Penilaian pakar")
    st.write("Penilaian ini berfokus pada kesesuaian peringkat dan arah hubungan tiap faktor dengan harga emas terhadap pengetahuan dan pengalaman praktik di pasar emas, bukan pada ketepatan perkiraan harga.")
    st.caption("Tidak ada jawaban benar atau salah. Pendapat yang berbeda dari hasil analisis juga merupakan masukan yang berguna.")
    n_f = len(tampil)
    with st.form("penilaian"):
        k1, k2 = st.columns(2)
        pakar = k1.selectbox("Responden", PAKAR)
        tgl = k2.date_input("Tanggal wawancara", value=date.today())
        jawaban = []
        for r, n in enumerate(tampil):
            st.markdown(f"**{r + 1}. {lb(n)}**")
            ah = arah_hasil(n)
            teks_arah = {"Searah": "searah dengan harga emas", "Berlawanan": "berlawanan arah dengan harga emas", "Tidak konsisten": "tanpa arah yang konsisten"}[ah]
            st.write(f"{lb(n)} memiliki peran {peran(porsi[r])} (peringkat {r + 1} dari {n_f}) dan berkaitan {teks_arah} pada hasil analisis.")
            a1, a2, a3, a4 = st.columns([3, 3, 1, 3])
            jawaban.append((n, r + 1, ah,
                            a1.radio("Kesesuaian dengan pengetahuan dan pengalaman", NILAI_SESUAI, index=None, key=f"s_{n}"),
                            a2.radio("Hubungan dengan harga emas menurut pakar", ARAH_PAKAR, index=None, key=f"a_{n}"),
                            a3.selectbox("Peringkat menurut pakar", ["-"] + list(range(1, n_f + 1)), key=f"r_{n}"),
                            a4.text_input("Alasan atau contoh dari pengalaman", key=f"c_{n}")))
        st.subheader("Penilaian keseluruhan")
        top3 = st.radio(f"Apakah {', '.join(lb(n) for n in tampil[:3])} memang termasuk faktor utama yang berkaitan dengan harga emas?", NILAI_SESUAI, index=None)
        urutan = st.radio("Apakah urutan keseluruhan faktor sesuai dengan pengetahuan dan pengalaman praktik di pasar emas?", NILAI_SESUAI, index=None)
        beda = st.text_area("Faktor yang seharusnya berperan lebih besar atau lebih kecil terhadap harga emas, beserta alasannya")
        tambah = st.text_area("Faktor lain yang penting bagi harga emas tetapi belum termasuk dalam penelitian ini")
        kirim = st.form_submit_button("Simpan penilaian")
    if kirim:
        kosong = [lb(j[0]) for j in jawaban if j[3] is None or j[4] is None]
        if kosong or top3 is None or urutan is None:
            st.warning("Penilaian belum disimpan. Pilihan kesesuaian dan hubungan untuk semua faktor serta dua pertanyaan keseluruhan perlu dilengkapi.")
        else:
            ringkas = {"responden": pakar, "tanggal": str(tgl), "waktu_simpan": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "gold_ditampilkan": sertakan_gold}
            baris = [{**ringkas, "faktor": lb(n), "peringkat_model": rk, "pengaruh_usd": round(float(pengaruh[rk - 1]), 2), "porsi_persen": round(float(porsi[rk - 1]), 1), "arah_hasil": ah_, "kesesuaian": s_, "arah_pakar": ap, "peringkat_pakar": "" if rp == "-" else rp, "catatan": c_} for n, rk, ah_, s_, ap, rp, c_ in jawaban]
            for t, nilai_j in (("Tiga faktor teratas", top3), ("Urutan keseluruhan", urutan), ("Faktor yang perlu naik/turun", beda), ("Faktor tambahan", tambah)):
                baris.append({**ringkas, "faktor": f"(umum) {t}", "kesesuaian": nilai_j})
            hasil = pd.DataFrame(baris)
            rp_all = [j[5] for j in jawaban]
            if "-" not in rp_all and len(set(rp_all)) == n_f:
                rs = pd.Series([j[1] for j in jawaban], dtype=float).corr(pd.Series(rp_all, dtype=float))
                st.session_state["kesesuaian"] = float(rs)
            else:
                st.session_state["kesesuaian"] = None
            nama_file = f"penilaian_{pakar[:7].replace(' ', '_').lower()}_{datetime.now():%Y%m%d_%H%M%S}.csv"
            st.session_state["hasil_csv"] = hasil.to_csv(index=False).encode("utf-8-sig")
            st.session_state["nama_file"] = nama_file
            ok, pesan = simpan_ke_sheets(hasil)
            lokal = True
            try:
                folder = BASE / "hasil_penilaian"
                folder.mkdir(exist_ok=True)
                (folder / nama_file).write_bytes(st.session_state["hasil_csv"])
            except OSError:
                lokal = False
            if ok:
                st.success("Penilaian tersimpan ke Google Sheets. Terima kasih atas penilaiannya.")
            elif pesan == "belum diatur" and lokal:
                st.info(f"Penilaian tersimpan di folder hasil_penilaian sebagai {nama_file}. Google Sheets belum diatur, sehingga file di bawah ini perlu diunduh apabila dashboard dibuka secara online.")
            else:
                st.warning(f"Penilaian belum tersimpan otomatis: {pesan}. File di bawah ini perlu diunduh.")
    if "hasil_csv" in st.session_state:
        st.download_button("Unduh hasil penilaian (CSV)", st.session_state["hasil_csv"], st.session_state["nama_file"], "text/csv")
        if st.session_state.get("kesesuaian") is not None:
            st.caption(f"Catatan peneliti: kesesuaian peringkat model dan pakar (korelasi Spearman) = {st.session_state['kesesuaian']:.3f}.")