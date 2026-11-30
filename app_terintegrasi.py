from pathlib import Path
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from io import BytesIO
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import io
import zipfile
import shutil
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="XGBoost Regression Transjakarta",
    page_icon="🚌",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
FOLDER_DATASET = BASE_DIR / "dataset"

file_dataset = FOLDER_DATASET / "dataset_transjakarta.xlsx"

FOLDER_OUTPUT = BASE_DIR / "hasil_xgboost"

KOLOM_TANGGAL = "tanggal"
KOLOM_TARGET = "jumlah_penumpang_per_hari"


# ============================================================
# DAFTAR FILE HASIL TRAINING
# ============================================================

FILE_HASIL = {
    "Data terurut": "02_data_terurut.csv",
    "Target validasi": "03_target_validasi.csv",
    "Fitur kalender": "04_data_fitur_kalender.csv",
    "Fitur historis": "05_data_fitur_historis.csv",
    "Data pemodelan": "06_data_pemodelan.csv",
    "Data latih": "06_data_latih.csv",
    "Data uji": "06_data_uji.csv",
    "Prediksi model awal": "07_prediksi_model_awal.csv",
    "Evaluasi model awal": "07_evaluasi_model_awal.json",
    "Model XGBoost awal": "07_model_xgboost_awal.joblib",
    "Prediksi model tuning": "08_prediksi_model_tuning.csv",
    "Evaluasi model tuning": "08_evaluasi_model_tuning.json",
    "Hasil Grid Search": "08_hasil_grid_search.csv",
    "Model XGBoost terbaik": "08_model_xgboost_terbaik.joblib",
    "Prediksi data uji one-step-ahead": "09_prediksi_seluruh_data_one_step.csv",
    "Evaluasi Model Akhir": "10_evaluasi_model_akhir.json",
    "Hasil evaluasi one-step-ahead": "10_hasil_evaluasi_one_step.csv",
    "Analisis kesalahan bulanan": "11_analisis_kesalahan_one_step.csv",
    "Kesalahan terbesar": "11_kesalahan_prediksi_terbesar.csv",
    "Ringkasan kesalahan": "11_ringkasan_kesalahan_one_step.json",
    "Model final": "12_model_xgboost_final.joblib",
    "Metadata model final": "12_metadata_model_final.json",
    "Laporan pemeriksaan": "13_laporan_pemeriksaan_final.json",
    "Laporan tabel tuning dan prediksi": "15_laporan_tuning_prediksi.xlsx",
}


# ============================================================
# FUNGSI MEMBACA FILE HASIL
# ============================================================

def baca_csv(nama_file):
    path = FOLDER_OUTPUT / nama_file

    if not path.exists():
        return None

    return pd.read_csv(path)


def baca_json(nama_file):
    path = FOLDER_OUTPUT / nama_file

    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def tampilkan_csv(nama_file):
    data = baca_csv(nama_file)

    if data is None:
        st.warning(f"File belum tersedia: {nama_file}")
        return

    st.caption(
        f"Jumlah baris: {len(data):,} | "
        f"Jumlah kolom: {len(data.columns):,}"
    )

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label=f"Unduh {nama_file}",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name=nama_file,
        mime="text/csv",
        key=f"download_{nama_file}",
    )


def tampilkan_json(nama_file):
    data = baca_json(nama_file)

    if data is None:
        st.warning(f"File belum tersedia: {nama_file}")
        return

    st.json(data)


def tampilkan_metrik(data):
    if not data:
        st.warning("Data evaluasi belum tersedia.")
        return

    kolom = st.columns(4)

    daftar_metrik = ["RMSE", "MAE", "MSE", "R2"]

    for kolom_ui, nama_metrik in zip(kolom, daftar_metrik):
        nilai = data.get(nama_metrik)

        if nilai is not None:
            kolom_ui.metric(
                label=nama_metrik,
                value=f"{nilai:,.4f}",
            )



# ============================================================
# FUNGSI PIPELINE TRAINING (TERINTEGRASI DI APP.PY)
# ============================================================

FITUR_KALENDER = [
    "tahun",
    "bulan",
    "hari",
    "hari_dalam_minggu",
    "minggu_ke",
    "akhir_pekan",
]

FITUR_HISTORIS = [
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_14",
]

FITUR_MODEL = FITUR_KALENDER + FITUR_HISTORIS


def buat_fitur_kalender(tanggal):
    tanggal = pd.Timestamp(tanggal)
    return {
        "tahun": int(tanggal.year),
        "bulan": int(tanggal.month),
        "hari": int(tanggal.day),
        "hari_dalam_minggu": int(tanggal.dayofweek),
        "minggu_ke": int(tanggal.isocalendar().week),
        "akhir_pekan": int(tanggal.dayofweek >= 5),
    }


def simpan_csv(data, nama_file):
    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(FOLDER_OUTPUT / nama_file, index=False, encoding="utf-8-sig")


def simpan_json(data, nama_file):
    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(FOLDER_OUTPUT / nama_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def hitung_metrik(y_asli, y_prediksi):
    mse = mean_squared_error(y_asli, y_prediksi)
    return {
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_asli, y_prediksi)),
        "MSE": float(mse),
        "R2": float(r2_score(y_asli, y_prediksi)),
    }


# ============================================================
# LAPORAN EXCEL: TABEL TUNING + PREDIKSI 7 HARI
# ============================================================

PARAMETER_LAPORAN = [
    "n_estimators",
    "max_depth",
    "learning_rate",
    "subsample",
    "colsample_bytree",
    "min_child_weight",
    "reg_lambda",
    "random_state",
    "objective",
]

# Nilai efektif parameter default XGBoost yang dipakai model awal.
# Model awal hanya menetapkan objective, random_state, dan n_jobs;
# parameter lain mengikuti default estimator XGBRegressor.
DEFAULT_PARAMETER_XGBOOST = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.3,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "objective": "reg:squarederror",
}


def _nilai_excel(nilai):
    """Mengubah nilai parameter NumPy/Python menjadi nilai Excel."""
    if isinstance(nilai, np.generic):
        return nilai.item()
    if nilai is None:
        return "-"
    return nilai


def buat_data_tabel_laporan(
    kapasitas_bus=None,
    headway_menit=None,
    waktu_putaran_menit=None,
    armada_tersedia=None,
):
    """Menyusun dua tabel laporan dari hasil training aktual aplikasi."""
    file_model_awal = FOLDER_OUTPUT / "07_model_xgboost_awal.joblib"
    file_model_tuning = FOLDER_OUTPUT / "08_model_xgboost_terbaik.joblib"
    file_metrik_awal = FOLDER_OUTPUT / "07_evaluasi_model_awal.json"
    file_metrik_tuning = FOLDER_OUTPUT / "08_evaluasi_model_tuning.json"
    file_evaluasi_one_step = FOLDER_OUTPUT / "10_hasil_evaluasi_one_step.csv"
    file_model_final = FOLDER_OUTPUT / "12_model_xgboost_final.joblib"
    file_data_historis = FOLDER_OUTPUT / "03_target_validasi.csv"

    file_wajib = [
        file_model_awal,
        file_model_tuning,
        file_metrik_awal,
        file_metrik_tuning,
        file_evaluasi_one_step,
        file_model_final,
        file_data_historis,
    ]
    belum_ada = [file.name for file in file_wajib if not file.exists()]
    if belum_ada:
        raise FileNotFoundError(
            "Laporan belum dapat dibuat. Jalankan Model Awal, Tuning 3-Fold, "
            "dan Model Akhir terlebih dahulu. File belum tersedia: "
            + ", ".join(belum_ada)
        )

    model_awal = joblib.load(file_model_awal)
    model_tuning = joblib.load(file_model_tuning)
    with open(file_metrik_awal, "r", encoding="utf-8") as f:
        metrik_awal = json.load(f)
    with open(file_metrik_tuning, "r", encoding="utf-8") as f:
        metrik_tuning = json.load(f)

    parameter_awal = model_awal.get_params()
    parameter_tuning = model_tuning.get_params()

    baris_tuning = []
    for nomor, nama_parameter in enumerate(PARAMETER_LAPORAN, start=1):
        nilai_default = parameter_awal.get(nama_parameter)
        # get_params() pada XGBoost dapat mengembalikan None untuk parameter
        # yang tidak ditulis eksplisit, walaupun estimator memakai nilai default.
        if nilai_default is None:
            nilai_default = DEFAULT_PARAMETER_XGBOOST[nama_parameter]

        nilai_tuning = parameter_tuning.get(nama_parameter)
        if nilai_tuning is None:
            nilai_tuning = DEFAULT_PARAMETER_XGBOOST[nama_parameter]

        baris_tuning.append({
            "No": nomor,
            "Parameter": nama_parameter,
            "Default": _nilai_excel(nilai_default),
            "Tuning": _nilai_excel(nilai_tuning),
        })

    for nomor, nama_metrik in enumerate(["MAE", "MSE", "RMSE", "R2"], start=10):
        baris_tuning.append({
            "No": nomor,
            "Parameter": "R²" if nama_metrik == "R2" else nama_metrik,
            "Default": float(metrik_awal[nama_metrik]),
            "Tuning": float(metrik_tuning[nama_metrik]),
        })

    tabel_tuning = pd.DataFrame(
        baris_tuning,
        columns=["No", "Parameter", "Default", "Tuning"],
    )

    # Metrik laporan menggunakan seluruh data uji 20% dengan metode one-step-ahead.
    evaluasi = pd.read_csv(file_evaluasi_one_step)
    kolom_wajib = [KOLOM_TANGGAL, KOLOM_TARGET, "prediksi_one_step"]
    kolom_hilang = [kolom for kolom in kolom_wajib if kolom not in evaluasi.columns]
    if kolom_hilang:
        raise ValueError(
            "Kolom pada hasil evaluasi one-step-ahead tidak lengkap: "
            + ", ".join(kolom_hilang)
        )

    evaluasi[KOLOM_TANGGAL] = pd.to_datetime(evaluasi[KOLOM_TANGGAL])
    evaluasi = evaluasi.sort_values(KOLOM_TANGGAL).copy()
    if len(evaluasi) != 198:
        raise ValueError(
            f"Jumlah data evaluasi one-step adalah {len(evaluasi)}, "
            "sedangkan data uji 20% yang diharapkan berjumlah 198."
        )

    aktual_uji = evaluasi[KOLOM_TARGET].astype(float).to_numpy()
    prediksi_uji = evaluasi["prediksi_one_step"].astype(float).to_numpy()
    metrik_7_hari = hitung_metrik(aktual_uji, prediksi_uji)

    # Prediksi masa depan dibuat dari model final dan seluruh data historis.
    model_final = joblib.load(file_model_final)
    df_historis = pd.read_csv(file_data_historis)
    # Prediksi khusus 1–7 Oktober 2026. Fungsi akan membuat prediksi
    # recursive sesuai riwayat terakhir dataset (30 September 2026),
    # lalu hanya mengembalikan tujuh tanggal Oktober yang diminta.
    hasil_prediksi_depan = prediksi_7_hari_ke_depan(
        model_final,
        df_historis,
        tanggal_mulai="2026-10-01",
    )

    kolom_prediksi_wajib = [
        "tanggal",
        "prediksi_jumlah_penumpang",
    ]
    kolom_prediksi_hilang = [
        kolom for kolom in kolom_prediksi_wajib
        if kolom not in hasil_prediksi_depan.columns
    ]
    if kolom_prediksi_hilang:
        raise ValueError(
            "Kolom prediksi masa depan tidak lengkap: "
            + ", ".join(kolom_prediksi_hilang)
        )
    if len(hasil_prediksi_depan) != 7:
        raise ValueError(
            f"Prediksi masa depan menghasilkan {len(hasil_prediksi_depan)} hari; "
            "seharusnya tepat 7 hari."
        )

    tanggal_prediksi = pd.to_datetime(
        hasil_prediksi_depan["tanggal"]
    )
    nilai_prediksi_depan = hasil_prediksi_depan[
        "prediksi_jumlah_penumpang"
    ].astype(float).to_numpy()

    # Metode pembanding: rata-rata historis berdasarkan hari dalam minggu.
    # Ini merupakan estimasi/prediksi pembanding, bukan observasi aktual lembaga.
    df_historis_estimasi = df_historis[
        [KOLOM_TANGGAL, KOLOM_TARGET]
    ].copy()
    df_historis_estimasi[KOLOM_TANGGAL] = pd.to_datetime(
        df_historis_estimasi[KOLOM_TANGGAL], errors="coerce"
    )
    df_historis_estimasi[KOLOM_TARGET] = pd.to_numeric(
        df_historis_estimasi[KOLOM_TARGET], errors="coerce"
    )
    df_historis_estimasi = df_historis_estimasi.dropna(
        subset=[KOLOM_TANGGAL, KOLOM_TARGET]
    )
    df_historis_estimasi["hari_dalam_minggu"] = (
        df_historis_estimasi[KOLOM_TANGGAL].dt.dayofweek
    )
    rata_rata_hari = df_historis_estimasi.groupby(
        "hari_dalam_minggu"
    )[KOLOM_TARGET].mean()
    rata_rata_umum = float(
        df_historis_estimasi[KOLOM_TARGET].mean()
    )
    estimasi_aktual_depan = np.array([
        float(rata_rata_hari.get(tanggal.dayofweek, rata_rata_umum))
        for tanggal in tanggal_prediksi
    ])

    rekomendasi = []
    parameter_operasional_lengkap = (
        kapasitas_bus is not None
        and headway_menit is not None
        and waktu_putaran_menit is not None
        and armada_tersedia is not None
        and kapasitas_bus > 0
        and headway_menit > 0
        and waktu_putaran_menit > 0
        and armada_tersedia >= 0
    )

    for nilai_prediksi in nilai_prediksi_depan:
        if parameter_operasional_lengkap:
            hasil_rekomendasi = hitung_rekomendasi_layanan(
                prediksi_penumpang=max(0, int(round(nilai_prediksi))),
                kapasitas_bus=int(kapasitas_bus),
                headway_menit=float(headway_menit),
                waktu_putaran_menit=float(waktu_putaran_menit),
                armada_tersedia=int(armada_tersedia),
            )
            teks_rekomendasi = (
                f"Kebutuhan armada: {hasil_rekomendasi['kebutuhan_armada']}; "
                f"{hasil_rekomendasi['status_armada']}; "
                f"{hasil_rekomendasi['status_kapasitas']}"
            )
        else:
            teks_rekomendasi = (
                "Isi parameter operasional untuk menghitung rekomendasi"
            )
        rekomendasi.append(teks_rekomendasi)

    # Rekomendasi dibuat multiline agar teks panjang membungkus ke bawah
    # di dalam sel yang sama, bukan menambah tabel baru.
    rekomendasi_multiline = []
    for teks in rekomendasi:
        bagian = [bag.strip() for bag in str(teks).split(";") if bag.strip()]
        rekomendasi_multiline.append("\n".join(bagian))

    tabel_prediksi = pd.DataFrame({
        "Tanggal": tanggal_prediksi.dt.strftime("%Y-%m-%d"),
        "XGBoost": np.round(nilai_prediksi_depan, 2),
        "Estimasi Aktual": np.round(estimasi_aktual_depan, 2),
        "Rekomendasi": rekomendasi_multiline,
    })

    # Metrik berasal dari seluruh 198 baris data uji (20%) dengan metode one-step-ahead.
    # Label metrik berada di kolom XGBoost, nilainya pada kolom pembanding,
    # dan kolom Tanggal diberi tanda "-" sesuai format yang diminta.
    for nama_metrik in ["MAE", "MSE", "RMSE", "R2"]:
        label_metrik = "R² (uji 20%)" if nama_metrik == "R2" else f"{nama_metrik} (uji 20%)"
        tabel_prediksi.loc[len(tabel_prediksi)] = {
            "Tanggal": "-",
            "XGBoost": label_metrik,
            "Estimasi Aktual": float(metrik_7_hari[nama_metrik]),
            "Rekomendasi": "",
        }

    return tabel_tuning, tabel_prediksi


def buat_file_excel_laporan(tabel_tuning, tabel_prediksi):
    """Membuat Excel dengan dua sheet dan tabel mengikuti format template."""
    workbook = Workbook()
    ws_tuning = workbook.active
    ws_tuning.title = "Hasil Tuning Parameter"
    ws_prediksi = workbook.create_sheet("Hasil Prediksi dgn Data Aktual")

    warna_header = "1F4E78"
    warna_metric = "D9EAF7"
    warna_judul = "17365D"
    garis = Side(style="thin", color="B7C9D6")

    def format_sheet(ws, judul, headers, data_rows, widths):
        jumlah_kolom = len(headers)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=jumlah_kolom)
        cell_judul = ws.cell(row=1, column=1, value=judul)
        cell_judul.font = Font(bold=True, color="FFFFFF", size=13)
        cell_judul.fill = PatternFill("solid", fgColor=warna_judul)
        cell_judul.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 28

        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=3, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=warna_header)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = Border(left=garis, right=garis, top=garis, bottom=garis)

        for row_idx, row in enumerate(data_rows, start=4):
            # Pada tabel prediksi, label metrik berada di kolom XGBoost
            # (kolom ke-2), sedangkan nilainya berada di kolom Aktual.
            label_metric = str(row[1]).strip() if len(row) == 4 else str(row[0]).strip()
            is_metric = (
                label_metric in {"MAE", "MSE", "RMSE", "R²"}
                or label_metric.startswith(("MAE (", "MSE (", "RMSE (", "R² ("))
            )
            for col_idx, value in enumerate(row, start=1):
                cell = ws.cell(row=row_idx, column=col_idx, value=value)
                cell.border = Border(left=garis, right=garis, top=garis, bottom=garis)
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if is_metric:
                    cell.fill = PatternFill("solid", fgColor=warna_metric)
                    cell.font = Font(bold=True)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    cell.number_format = "#,##0.00"

            # Tinggikan baris rekomendasi sesuai jumlah baris teks agar
            # seluruh rekomendasi terbaca dalam satu sel Excel.
            if jumlah_kolom == 4 and headers[0] == "Tanggal" and len(row) == 4:
                teks_rekomendasi = str(row[3] or "")
                jumlah_baris_teks = max(1, teks_rekomendasi.count("\n") + 1)
                ws.row_dimensions[row_idx].height = max(26, 18 * jumlah_baris_teks)
            else:
                ws.row_dimensions[row_idx].height = 24

        for col_idx, width in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(col_idx)].width = width
        ws.freeze_panes = "A4"
        ws.auto_filter.ref = f"A3:{get_column_letter(jumlah_kolom)}{3 + len(data_rows)}"
        ws.sheet_view.showGridLines = False

    data_tuning = [
        [row["No"], row["Parameter"], row["Default"], row["Tuning"]]
        for _, row in tabel_tuning.iterrows()
    ]
    format_sheet(
        ws_tuning,
        "Hasil Tuning Parameter XGBoost",
        ["No", "Parameter", "Default", "Tuning"],
        data_tuning,
        [8, 28, 24, 24],
    )

    data_prediksi = [
        [row["Tanggal"], row["XGBoost"], row["Estimasi Aktual"], row["Rekomendasi"]]
        for _, row in tabel_prediksi.iterrows()
    ]
    format_sheet(
        ws_prediksi,
        "Hasil Prediksi 7 Hari ke Depan (1–7 Oktober 2026)",
        ["Tanggal", "XGBoost", "Estimasi Aktual", "Rekomendasi"],
        data_prediksi,
        [18, 22, 28, 62],
    )

    buffer = BytesIO()
    workbook.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def jalankan_prapemrosesan(df_asli):
    df = df_asli.copy()

    if df.empty:
        raise ValueError("Dataset kosong.")

    if KOLOM_TANGGAL not in df.columns:
        raise KeyError(
            f"Kolom tanggal '{KOLOM_TANGGAL}' tidak ditemukan."
        )

    if KOLOM_TARGET not in df.columns:
        raise KeyError(
            f"Kolom target '{KOLOM_TARGET}' tidak ditemukan."
        )

    if "jenis_moda" not in df.columns:
        raise KeyError(
            "Kolom 'jenis_moda' tidak ditemukan."
        )

    df[KOLOM_TANGGAL] = pd.to_datetime(df[KOLOM_TANGGAL], errors="coerce")
    if df[KOLOM_TANGGAL].isna().any():
        raise ValueError("Terdapat tanggal tidak valid.")

    df = df.sort_values(KOLOM_TANGGAL).reset_index(drop=True)
    if df[KOLOM_TANGGAL].duplicated().any():
        raise ValueError("Terdapat tanggal duplikat dalam dataset.")

    df.insert(0, "nomor_urut", range(1, len(df) + 1))

    # ========================================================
    # VALIDASI JENIS MODA
    # ========================================================

    df["jenis_moda"] = (
        df["jenis_moda"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df = df[
        df["jenis_moda"] == "transjakarta"
    ].copy()

    if df.empty:
        raise ValueError(
            "Tidak terdapat data dengan jenis_moda Transjakarta."
        )

    df = df.sort_values(
        KOLOM_TANGGAL
    ).reset_index(drop=True)

    simpan_csv(df, "02_data_terurut.csv")

    target_asli = df[KOLOM_TARGET].copy()
    target_teks = target_asli.astype(str).str.strip()
    target_teks = target_teks.str.replace(r"\.0+$", "", regex=True)
    target_teks = target_teks.str.replace(r"[.,\s]", "", regex=True)
    mask_valid = target_teks.str.fullmatch(r"\d+", na=False)
    df[KOLOM_TARGET] = pd.to_numeric(target_teks.where(mask_valid), errors="coerce")

    if df[KOLOM_TARGET].isna().any():
        invalid = df.loc[df[KOLOM_TARGET].isna(), ["nomor_urut", KOLOM_TANGGAL]].copy()
        invalid["nilai_asli"] = target_asli[df[KOLOM_TARGET].isna()]
        raise ValueError(
            "Terdapat nilai target tidak valid. Contoh baris:\n"
            + invalid.head(10).to_string(index=False)
        )

    simpan_csv(df, "03_target_validasi.csv")

    fitur_kalender = pd.DataFrame(
        [
            buat_fitur_kalender(tanggal)
            for tanggal in df[KOLOM_TANGGAL]
        ],
            index=df.index
    )

    df = pd.concat(
        [df, fitur_kalender],
        axis=1
    )

    selisih_tanggal = (
        df[KOLOM_TANGGAL]
        .diff()
        .dropna()
    )

    if not selisih_tanggal.eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "Dataset harus memiliki catatan harian berurutan "
            "tanpa tanggal yang hilang."
        )

    simpan_csv(df, "04_data_fitur_kalender.csv")

    df["lag_1"] = df[KOLOM_TARGET].shift(1)
    df["lag_7"] = df[KOLOM_TARGET].shift(7)
    df["rolling_mean_7"] = df[KOLOM_TARGET].shift(1).rolling(window=7).mean()
    df["rolling_mean_14"] = df[KOLOM_TARGET].shift(1).rolling(window=14).mean()
    simpan_csv(df, "05_data_fitur_historis.csv")

    df_model = df.dropna(subset=FITUR_MODEL + [KOLOM_TARGET]).copy()
    df_model = df_model.sort_values(KOLOM_TANGGAL).reset_index(drop=True)

    batas = int(len(df_model) * 0.80)
    data_train = df_model.iloc[:batas].copy()
    data_test = df_model.iloc[batas:].copy()

    if data_train.empty or data_test.empty:
        raise ValueError("Data tidak cukup untuk pembagian 80:20.")
    if data_train[KOLOM_TANGGAL].max() >= data_test[KOLOM_TANGGAL].min():
        raise ValueError("Pembagian data tidak kronologis.")

    X_train = data_train[FITUR_MODEL].copy()
    X_test = data_test[FITUR_MODEL].copy()
    y_train = data_train[KOLOM_TARGET].copy()
    y_test = data_test[KOLOM_TARGET].copy()

    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Terdapat nilai kosong pada fitur.")
    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Terdapat nilai kosong pada target.")

    simpan_csv(df_model, "06_data_pemodelan.csv")
    simpan_csv(data_train, "06_data_latih.csv")
    simpan_csv(data_test, "06_data_uji.csv")

    return {
        "df": df,
        "df_model": df_model,
        "data_train": data_train,
        "data_test": data_test,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def jalankan_model_awal(data):
    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
    model.fit(data["X_train"], data["y_train"])
    pred = model.predict(data["X_test"])
    metrik = hitung_metrik(data["y_test"], pred)

    hasil = data["data_test"][["nomor_urut", KOLOM_TANGGAL, KOLOM_TARGET]].copy()
    hasil["prediksi_xgboost_awal"] = pred
    hasil["selisih_prediksi"] = hasil[KOLOM_TARGET] - hasil["prediksi_xgboost_awal"]

    simpan_csv(hasil, "07_prediksi_model_awal.csv")
    simpan_json(metrik, "07_evaluasi_model_awal.json")
    joblib.dump(model, FOLDER_OUTPUT / "07_model_xgboost_awal.joblib")
    return model, metrik



def jalankan_tuning(data):
    # ========================================================
    # GRID SEARCH UNTUK PREDIKSI ONE-STEP-AHEAD
    # ========================================================

    parameter_grid = {
        "n_estimators": [100, 300],
        "max_depth": [3, 5],
        "learning_rate": [0.03, 0.1],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
        "min_child_weight": [1, 3],
    }

    cv = TimeSeriesSplit(n_splits=3)

    estimator = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1
    )

    grid = GridSearchCV(
        estimator=estimator,
        param_grid=parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
        return_train_score=True,
        error_score="raise"
    )

    # Tuning hanya menggunakan data training
    grid.fit(
        data["X_train"],
        data["y_train"]
    )

    # Model terbaik hasil validasi silang
    model = grid.best_estimator_

    # ========================================================
    # EVALUASI ONE-STEP-AHEAD PADA DATA TEST
    # ========================================================

    pred = model.predict(data["X_test"])

    metrik = hitung_metrik(
        data["y_test"],
        pred
    )

    metrik["jenis_evaluasi"] = "One-step-ahead pada seluruh data uji 20%"
    metrik["metode_tuning"] = "GridSearchCV"
    metrik["metode_prediksi"] = "Fitur historis aktual pada setiap tanggal pengujian"
    metrik["metode_validasi"] = "TimeSeriesSplit"
    metrik["jumlah_fold"] = 3
    metrik["jumlah_kombinasi_parameter"] = len(
        grid.cv_results_["params"]
    )
    metrik["RMSE_validasi_terbaik"] = float(
        -grid.best_score_
    )
    metrik["parameter_terbaik"] = grid.best_params_
    metrik["sumber_fitur_historis"] = (
        "Nilai aktual historis digunakan untuk membentuk lag dan rolling "
        "pada setiap tanggal pengujian (one-step-ahead)."
    )

    hasil = data["data_test"][
        ["nomor_urut", KOLOM_TANGGAL, KOLOM_TARGET]
    ].copy()

    hasil["prediksi_xgboost_tuning"] = pred
    hasil["jenis_evaluasi"] = "One-step-ahead"
    hasil["selisih_prediksi"] = (
        hasil[KOLOM_TARGET]
        - hasil["prediksi_xgboost_tuning"]
    )

    # ========================================================
    # MENYIMPAN HASIL
    # ========================================================

    simpan_csv(
        hasil,
        "08_prediksi_model_tuning.csv"
    )

    simpan_json(
        metrik,
        "08_evaluasi_model_tuning.json"
    )

    hasil_grid = pd.DataFrame(
        grid.cv_results_
    ).sort_values(
        "rank_test_score"
    )

    simpan_csv(
        hasil_grid,
        "08_hasil_grid_search.csv"
    )

    joblib.dump(
        model,
        FOLDER_OUTPUT / "08_model_xgboost_terbaik.joblib"
    )

    return grid, model, metrik

# ============================================================
# FUNGSI PREDIKSI 7 HARI KE DEPAN
# ============================================================


def prediksi_7_hari_ke_depan(
    model,
    df_historis,
    tanggal_mulai=None
):
    df_hist = df_historis[
        [KOLOM_TANGGAL, KOLOM_TARGET]
    ].copy()

    df_hist[KOLOM_TANGGAL] = pd.to_datetime(
        df_hist[KOLOM_TANGGAL],
        errors="coerce"
    )

    df_hist[KOLOM_TARGET] = pd.to_numeric(
        df_hist[KOLOM_TARGET],
        errors="coerce"
    )

    df_hist = df_hist.dropna(
        subset=[KOLOM_TANGGAL, KOLOM_TARGET]
    )

    df_hist = df_hist.sort_values(
        KOLOM_TANGGAL
    ).reset_index(drop=True)

    if df_hist.empty:
        raise ValueError("Data historis kosong.")

    if df_hist[KOLOM_TANGGAL].duplicated().any():
        raise ValueError(
            "Terdapat tanggal duplikat pada data historis."
        )

    # Memastikan tanggal berurutan setiap hari
    selisih_tanggal = (
        df_hist[KOLOM_TANGGAL]
        .diff()
        .dropna()
    )

    if not selisih_tanggal.eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError(
            "Data historis harus berurutan setiap hari "
            "tanpa tanggal yang hilang."
        )

    riwayat = (
        df_hist[KOLOM_TARGET]
        .astype(float)
        .tolist()
    )

    if len(riwayat) < 14:
        raise ValueError(
            "Data historis minimal 14 hari diperlukan."
        )

    # Menentukan tanggal awal prediksi
    tanggal_terakhir = df_hist[KOLOM_TANGGAL].max()

    if tanggal_mulai is None:
        tanggal_mulai = (
            tanggal_terakhir + pd.Timedelta(days=1)
        )
    else:
        tanggal_mulai = pd.Timestamp(tanggal_mulai)

    if tanggal_mulai <= tanggal_terakhir:
        raise ValueError(
            "Tanggal awal prediksi harus setelah "
            "tanggal terakhir dataset."
        )


    hasil_prediksi = []

    # Menghitung jumlah hari yang harus diprediksi
    # sebelum mencapai tanggal awal yang diminta
    hari_pemanasan = (
        tanggal_mulai - tanggal_terakhir
    ).days - 1

    total_hari_prediksi = hari_pemanasan + 7

    # Prediksi seluruh hari secara berurutan.
    # Prediksi sebelum tanggal mulai hanya digunakan
    # untuk membentuk fitur historis.
    for hari_ke in range(total_hari_prediksi):

        tanggal = (
            tanggal_terakhir
            + pd.Timedelta(days=hari_ke + 1)
        )

        fitur_hari_ini = buat_fitur_kalender(
            tanggal
        )

        fitur_hari_ini.update({
            "lag_1": riwayat[-1],
            "lag_7": riwayat[-7],
            "rolling_mean_7": np.mean(riwayat[-7:]),
            "rolling_mean_14": np.mean(riwayat[-14:])
        })

        X_hari_ini = pd.DataFrame(
            [fitur_hari_ini],
            columns=FITUR_MODEL
        )

        prediksi_mentah = float(
            model.predict(X_hari_ini)[0]
        )

        nilai_prediksi = max(
            0,
            prediksi_mentah
        )

        nilai_prediksi = int(
            round(nilai_prediksi)
        )

        # Hanya menyimpan tujuh hari sesuai
        # tanggal yang diminta pengguna
        if tanggal >= tanggal_mulai:
            hasil_prediksi.append({
                "tanggal": tanggal,
                "hari": tanggal.strftime("%A"),
                "prediksi_mentah": prediksi_mentah,
                "prediksi_jumlah_penumpang": nilai_prediksi
            })

        # Prediksi hari ini menjadi histori
        # untuk pembentukan fitur hari berikutnya
        riwayat.append(nilai_prediksi)

    hasil = pd.DataFrame(
        hasil_prediksi
    )

    simpan_csv(
        hasil,
        "14_prediksi_7_hari_ke_depan.csv"
    )

    return hasil


def jalankan_model_terbaik(data, model_terbaik):
    """Evaluasi model terbaik secara one-step-ahead pada seluruh data uji 20%."""
    data_train = data["data_train"]
    data_test = data["data_test"]

    # X_test sudah dibentuk dari lag dan rolling aktual yang tersedia
    # pada masing-masing tanggal pengujian. Tidak memakai prediksi hari sebelumnya.
    prediksi_uji = model_terbaik.predict(data["X_test"])
    metrik = hitung_metrik(data["y_test"], prediksi_uji)
    metrik.update({
        "jenis_evaluasi": "One-step-ahead pada seluruh data uji 20%",
        "metode_fitur_historis": "Nilai aktual historis",
        "jumlah_data_uji": int(len(data_test)),
        "tanggal_awal_uji": str(data_test[KOLOM_TANGGAL].min().date()),
        "tanggal_akhir_uji": str(data_test[KOLOM_TANGGAL].max().date()),
    })

    evaluasi = data_test[["nomor_urut", KOLOM_TANGGAL, KOLOM_TARGET]].copy()
    evaluasi["prediksi_one_step"] = prediksi_uji
    evaluasi["selisih_prediksi"] = evaluasi[KOLOM_TARGET] - evaluasi["prediksi_one_step"]
    evaluasi["kesalahan_absolut"] = evaluasi["selisih_prediksi"].abs()
    simpan_json(metrik, "10_evaluasi_model_akhir.json")
    simpan_csv(evaluasi, "10_hasil_evaluasi_one_step.csv")

    # Simpan prediksi seluruh periode pengujian dengan penanda metode yang jelas.
    hasil_semua = data["df_model"][["nomor_urut", KOLOM_TANGGAL, KOLOM_TARGET]].copy()
    hasil_semua["prediksi_xgboost"] = np.nan
    hasil_semua["status_prediksi"] = "Data historis/pelatihan"
    mask_uji = hasil_semua[KOLOM_TANGGAL].isin(data_test[KOLOM_TANGGAL])
    hasil_semua.loc[mask_uji, "prediksi_xgboost"] = prediksi_uji
    hasil_semua.loc[mask_uji, "status_prediksi"] = "Evaluasi one-step-ahead"
    hasil_semua["selisih_prediksi"] = hasil_semua[KOLOM_TARGET] - hasil_semua["prediksi_xgboost"]
    hasil_semua["kesalahan_absolut"] = hasil_semua["selisih_prediksi"].abs()
    simpan_csv(hasil_semua, "09_prediksi_seluruh_data_one_step.csv")

    # Analisis kesalahan memakai prediksi one-step pada seluruh 198 data uji.
    analisis = evaluasi.copy()
    analisis[KOLOM_TANGGAL] = pd.to_datetime(analisis[KOLOM_TANGGAL])
    analisis["bias_prediksi"] = analisis["prediksi_one_step"] - analisis[KOLOM_TARGET]
    analisis["bulan"] = analisis[KOLOM_TANGGAL].dt.to_period("M").astype(str)

    bulanan = (
        analisis.groupby("bulan")
        .agg(
            jumlah_data=(KOLOM_TANGGAL, "count"),
            rata_rata_aktual=(KOLOM_TARGET, "mean"),
            rata_rata_prediksi=("prediksi_one_step", "mean"),
            MAE=("kesalahan_absolut", "mean"),
            RMSE=("bias_prediksi", lambda x: np.sqrt(np.mean(x ** 2))),
            rata_rata_bias=("bias_prediksi", "mean"),
        )
        .reset_index()
    )
    terbesar = analisis.sort_values("kesalahan_absolut", ascending=False).head(10)[[
        KOLOM_TANGGAL, KOLOM_TARGET, "prediksi_one_step", "bias_prediksi", "kesalahan_absolut"
    ]].copy()

    bias_rata = float(analisis["bias_prediksi"].mean())
    if bias_rata > 0:
        kecenderungan = "Overpredict"
    elif bias_rata < 0:
        kecenderungan = "Underpredict"
    else:
        kecenderungan = "Tidak memiliki bias rata-rata"

    ringkasan = {
        "jumlah_data_evaluasi": int(len(analisis)),
        "MAE": float(metrik["MAE"]),
        "MSE": float(metrik["MSE"]),
        "RMSE": float(metrik["RMSE"]),
        "R2": float(metrik["R2"]),
        "rata_rata_bias_prediksi": bias_rata,
        "rata_rata_bias_absolut": float(analisis["bias_prediksi"].abs().mean()),
        "jumlah_overpredict": int((analisis["bias_prediksi"] > 0).sum()),
        "jumlah_underpredict": int((analisis["bias_prediksi"] < 0).sum()),
        "jumlah_prediksi_tepat": int((analisis["bias_prediksi"] == 0).sum()),
        "kecenderungan_model": kecenderungan,
        "metode_evaluasi": "One-step-ahead menggunakan fitur historis aktual",
    }
    simpan_csv(bulanan, "11_analisis_kesalahan_one_step.csv")
    simpan_csv(terbesar, "11_kesalahan_prediksi_terbesar.csv")
    simpan_json(ringkasan, "11_ringkasan_kesalahan_one_step.json")

    # Model final dilatih ulang menggunakan seluruh data berfitur.
    parameter = model_terbaik.get_params()
    model_final = XGBRegressor(**parameter)
    model_final.fit(
        data["df_model"][FITUR_MODEL],
        data["df_model"][KOLOM_TARGET]
    )

    file_model = FOLDER_OUTPUT / "12_model_xgboost_final.joblib"
    joblib.dump(model_final, file_model)
    metadata = {
        "nama_model": "XGBoost Regression",
        "nama_file_model": file_model.name,
        "jenis_evaluasi": "One-step-ahead pada data uji 20%",
        "jenis_prediksi_masa_depan": "Recursive forecasting 7 hari",
        "jumlah_fitur": len(FITUR_MODEL),
        "daftar_fitur": FITUR_MODEL,
        "parameter_model": {
            "n_estimators": int(parameter["n_estimators"]),
            "max_depth": int(parameter["max_depth"]),
            "learning_rate": float(parameter["learning_rate"]),
            "subsample": float(parameter["subsample"]),
            "objective": parameter["objective"],
        },
        "hasil_evaluasi_one_step": metrik,
        "periode_pengujian": {
            "tanggal_awal": str(data_test[KOLOM_TANGGAL].min().date()),
            "tanggal_akhir": str(data_test[KOLOM_TANGGAL].max().date()),
            "jumlah_data_uji": int(len(data_test)),
        },
    }
    simpan_json(metadata, "12_metadata_model_final.json")

    model_simpan = joblib.load(file_model)
    if model_simpan.n_features_in_ != len(FITUR_MODEL):
        raise ValueError("Jumlah fitur model final tidak sesuai.")
    if not np.allclose(
        model_final.predict(data["X_test"].iloc[:5]),
        model_simpan.predict(data["X_test"].iloc[:5]),
        rtol=1e-5,
        atol=1e-5,
    ):
        raise ValueError("Prediksi model tersimpan berbeda dari model final.")

    # Prediksi 7 hari masa depan tetap recursive, terpisah dari evaluasi.
    hasil_prediksi_depan = prediksi_7_hari_ke_depan(
        model_final,
        data["df"][[KOLOM_TANGGAL, KOLOM_TARGET]],
    )

    file_wajib = [
        "02_data_terurut.csv", "03_target_validasi.csv",
        "04_data_fitur_kalender.csv", "05_data_fitur_historis.csv",
        "06_data_pemodelan.csv", "06_data_latih.csv", "06_data_uji.csv",
        "07_prediksi_model_awal.csv", "07_evaluasi_model_awal.json",
        "07_model_xgboost_awal.joblib", "08_prediksi_model_tuning.csv",
        "08_evaluasi_model_tuning.json", "08_hasil_grid_search.csv",
        "08_model_xgboost_terbaik.joblib", "09_prediksi_seluruh_data_one_step.csv",
        "10_evaluasi_model_akhir.json", "10_hasil_evaluasi_one_step.csv",
        "11_analisis_kesalahan_one_step.csv", "11_kesalahan_prediksi_terbesar.csv",
        "11_ringkasan_kesalahan_one_step.json", "12_model_xgboost_final.joblib",
        "12_metadata_model_final.json", "14_prediksi_7_hari_ke_depan.csv",
    ]
    missing = [name for name in file_wajib if not (FOLDER_OUTPUT / name).exists()]
    laporan = {
        "jumlah_file_wajib": len(file_wajib),
        "jumlah_file_tersedia": len(file_wajib) - len(missing),
        "jumlah_file_tidak_tersedia": len(missing),
        "file_tidak_tersedia": missing,
        "jumlah_fitur_model": int(model_simpan.n_features_in_),
        "jumlah_fitur_data": len(FITUR_MODEL),
        "metode_evaluasi": "One-step-ahead dengan fitur historis aktual",
        "metode_prediksi_masa_depan": "Recursive forecasting 7 hari",
        "verifikasi_model": "Berhasil",
        "verifikasi_prediksi": "Berhasil" if len(hasil_prediksi_depan) == 7 else "Perlu diperiksa",
        "status_pemeriksaan": "Lengkap" if not missing and len(hasil_prediksi_depan) == 7 else "Belum lengkap",
    }
    simpan_json(laporan, "13_laporan_pemeriksaan_final.json")
    return metrik, laporan

def hitung_rekomendasi_layanan(
    prediksi_penumpang,
    kapasitas_bus,
    headway_menit,
    waktu_putaran_menit,
    armada_tersedia
):

    if prediksi_penumpang < 0:
        raise ValueError(
            "Prediksi jumlah penumpang tidak boleh negatif."
        )

    if kapasitas_bus <= 0:
        raise ValueError(
            "Kapasitas bus harus lebih dari 0."
        )

    if headway_menit <= 0:
        raise ValueError(
            "Headway harus lebih dari 0."
        )

    if waktu_putaran_menit <= 0:
        raise ValueError(
            "Waktu putaran harus lebih dari 0."
        )

    if armada_tersedia < 0:
        raise ValueError(
            "Jumlah armada tersedia tidak boleh negatif."
        )

    # ========================================================
    # KEBUTUHAN ARMADA BERDASARKAN WAKTU PUTARAN DAN HEADWAY
    # ========================================================

    kebutuhan_armada = int(
        np.ceil(
            waktu_putaran_menit
            / headway_menit
        )
    )

    selisih_armada = (
        armada_tersedia
        - kebutuhan_armada
    )

    if selisih_armada >= 0:
        status_armada = (
            "Armada tersedia mencukupi"
        )
    else:
        status_armada = (
            "Armada tersedia belum mencukupi"
        )

    # ========================================================
    # PERHITUNGAN KAPASITAS LAYANAN
    # ========================================================

    jumlah_perjalanan_per_bus = (
        waktu_putaran_menit
        / headway_menit
    )

    estimasi_kapasitas_layanan = (
        kebutuhan_armada
        * kapasitas_bus
    )

    if (
        prediksi_penumpang
        <= estimasi_kapasitas_layanan
    ):
        status_kapasitas = (
            "Kapasitas layanan mencukupi"
        )
    else:
        status_kapasitas = (
            "Kapasitas layanan belum mencukupi"
        )

    return {
        "prediksi_penumpang": int(
            prediksi_penumpang
        ),
        "kapasitas_bus": int(
            kapasitas_bus
        ),
        "headway_menit": float(
            headway_menit
        ),
        "waktu_putaran_menit": float(
            waktu_putaran_menit
        ),
        "armada_tersedia": int(
            armada_tersedia
        ),
        "kebutuhan_armada": int(
            kebutuhan_armada
        ),
        "selisih_armada": int(
            selisih_armada
        ),
        "estimasi_kapasitas_layanan": int(
            estimasi_kapasitas_layanan
        ),
        "status_armada": status_armada,
        "status_kapasitas": status_kapasitas,
        "peran_xgboost": (
            "XGBoost digunakan untuk memprediksi "
            "jumlah penumpang. Kebutuhan armada "
            "dihitung menggunakan parameter "
            "operasional."
        ),
    }

# ============================================================
# UPLOAD DATASET SEBELUM NAVIGASI
# ============================================================

if st.session_state.get("df_dataset_upload") is None:

    st.title("XGBoost Regression")
    st.subheader("Prediksi Jumlah Penumpang Transjakarta")

    st.write(
        "Silakan upload dataset Excel terlebih dahulu "
        "untuk membuka navigasi dan memulai proses training."
    )

    file_dataset_awal = st.file_uploader(
        "Upload Dataset Excel",
        type=["xlsx", "xls"],
        key="upload_dataset_awal"
    )

    # ============================================================
    # DOWNLOAD DATASET CONTOH
    # ============================================================

    file_dataset = FOLDER_DATASET / "dataset_transjakarta.xlsx"

    if file_dataset.exists():
        with open(file_dataset, "rb") as file:
            st.markdown(
                """
                ### Belum memiliki dataset?

                Anda dapat mengunduh template excel Transjakarta
                untuk mencoba proses training dan prediksi
                jumlah penumpang selama 7 hari ke depan.

                Unduh dataset di bawah ini, kemudian membaca catatan yang berada di
                excel ini, terakhir unggah kembali melalui kolom Upload Dataset Excel.

                Download disini:
                """
            )

            file_dataset = FOLDER_DATASET / "dataset_transjakarta.xlsx"
            st.download_button(
                label="Download Template Dataset Transjakarta",
                data=file.read(),
                file_name="dataset_transjakarta.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
    else:
        st.warning("File dataset contoh belum tersedia.")

    if file_dataset_awal is not None:

        try:
            upload_bytes_awal = file_dataset_awal.getvalue()
            df_upload_awal = pd.read_excel(file_dataset_awal)

            # Normalisasi khusus nama moda Transjakarta pada Data Awal.
            # TRANSJAKARTA / Transjakarta / transjakarta menjadi satu label: transjakarta.
            if "jenis_moda" in df_upload_awal.columns:
                df_upload_awal["jenis_moda"] = df_upload_awal["jenis_moda"].apply(
                    lambda nilai: (
                        "transjakarta"
                        if isinstance(nilai, str)
                        and nilai.strip().casefold() == "transjakarta"
                        else nilai
                    )
                )

            kolom_wajib = [
                KOLOM_TANGGAL,
                KOLOM_TARGET,
                "jenis_moda"
            ]

            kolom_tidak_ada = [
                kolom
                for kolom in kolom_wajib
                if kolom not in df_upload_awal.columns
            ]

            if df_upload_awal.empty:
                st.error("Dataset Excel tidak memiliki data.")

            elif kolom_tidak_ada:
                st.error(
                    "Dataset tidak sesuai. Kolom yang belum tersedia: "
                    + ", ".join(kolom_tidak_ada)
                )

            else:
                # Bersihkan hasil training dari dataset sebelumnya
                shutil.rmtree(FOLDER_OUTPUT, ignore_errors=True)

                # Simpan dataset ke session state
                st.session_state["dataset_uploaded"] = upload_bytes_awal
                st.session_state["dataset_name"] = file_dataset_awal.name
                st.session_state["df_dataset_upload"] = df_upload_awal

                # Reset status seluruh tahapan training
                for kunci in [
                    "tahap_preprocessing_selesai",
                    "tahap_model_awal_selesai",
                    "tahap_tuning_selesai",
                    "tahap_model_terbaik_selesai",
                ]:
                    st.session_state[kunci] = False

                # Hapus data dan model dari proses sebelumnya
                for kunci in [
                    "data_pipeline",
                    "model_awal",
                    "metrik_model_awal",
                    "grid_search",
                    "model_tuning",
                    "metrik_model_tuning",
                    "metrik_model_final",
                    "laporan_model_final",
                ]:
                    st.session_state.pop(kunci, None)

                st.success(
                    f"Dataset berhasil dimuat: {file_dataset_awal.name}"
                )

                st.rerun()

        except Exception as error:
            st.error(f"Dataset tidak dapat dibaca: {error}")

    st.stop()

# ============================================================
# UI KARTU KONFIGURASI FITUR MODEL
# ============================================================

def tampilkan_kartu_fitur():

    st.markdown("""
    <style>
    .feature-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 14px;
        padding: 17px;
        min-height: 125px;
        margin-bottom: 12px;
        transition: .2s ease;
    }

    .feature-card:hover {
        border-color: #00AEEF;
        transform: translateY(-3px);
    }

    .feature-number {
        font-size: 11px;
        color: #00AEEF;
        font-weight: 700;
    }

    .feature-name {
        font-size: 16px;
        font-weight: 700;
        margin: 9px 0;
    }

    .feature-code {
        font-size: 11px;
        opacity: .7;
        overflow-wrap: anywhere;
    }

    .feature-category {
        font-size: 11px;
        margin-top: 10px;
        opacity: .8;
    }
    </style>
    """, unsafe_allow_html=True)

    fitur = [
        ("Tahun", "tahun", "Kalender"),
        ("Bulan", "bulan", "Kalender"),
        ("Hari", "hari", "Kalender"),
        ("Hari dalam Minggu", "hari_dalam_minggu", "Kalender"),
        ("Minggu ke-", "minggu_ke", "Kalender"),
        ("Akhir Pekan", "akhir_pekan", "Kalender"),
        ("Lag 1", "lag_1", "Historis"),
        ("Lag 7", "lag_7", "Historis"),
        ("Rolling Mean 7", "rolling_mean_7", "Historis"),
        ("Rolling Mean 14", "rolling_mean_14", "Historis"),
    ]

    st.subheader("Konfigurasi Fitur Model")
    st.caption(
        "Sepuluh fitur prediktor: enam fitur kalender dan empat fitur historis."
    )

    kolom = st.columns(3)

    for i, (nama, kode, kategori) in enumerate(fitur):

        with kolom[i % 3]:

            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-number">
                    FEATURE {i + 1:02d}
                </div>

                <div class="feature-name">
                    {nama}
                </div>

                <div class="feature-code">
                    {kode}
                </div>

                <div class="feature-category">
                    ● {kategori}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.info("Total fitur model: 9 fitur aktif")

# ============================================================
# SIDEBAR DAN NAVIGASI
# ============================================================

st.sidebar.title("XGBoost Regression")
st.sidebar.caption("Prediksi Jumlah Penumpang Transjakarta")

st.markdown("""
<style>

/* Hilangkan elemen lingkaran radio BaseWeb */
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
    width: 0 !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Hilangkan radio dari struktur label */
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] {
    display: none !important;
}

/* Rapikan posisi teks menu */
[data-testid="stSidebar"] label[data-baseweb="radio"] {
    gap: 0 !important;
}

/* Background sidebar biru Transjakarta */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #002B50 0%,
        #003B70 55%,
        #00529B 100%
    ) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.2);
}

/* Warna teks sidebar */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

/* Jarak antar menu */
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 7px;
}

/* Menu tidak aktif */
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    background-color: rgba(180, 180, 180, 0.50) !important;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px;
    padding: 10px 14px;
    transition: all 0.2s ease;
}

/* Hilangkan lingkaran radio */
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
    display: none !important;
}

/* Hilangkan input radio */
[data-testid="stSidebar"] input[type="radio"] {
    display: none !important;
}

/* Menu aktif */
[data-testid="stSidebar"] label:has(input:checked) {
    background: #00AEEF !important;
    border: 1px solid #00AEEF !important;
    border-left: 4px solid #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.20);
}

/* Hover menu */
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background-color: rgba(255, 255, 255, 0.20) !important;
}

/* Hover menu aktif */
[data-testid="stSidebar"] label:has(input:checked):hover {
    background: #008FC7 !important;
}

/* ==========================================
   UI UTAMA - XGBOOST REGRESSION
   Navigasi sidebar tidak diubah
========================================== */

/* Background halaman utama */
[data-testid="stMain"] {
    background:
        radial-gradient(
            circle at top right,
            rgba(0, 174, 239, 0.10),
            transparent 35%
        ),
        #0E1117;
}

/* Area konten */
[data-testid="stMain"] .block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Judul halaman */
[data-testid="stMain"] h1 {
    color: #F5F9FF;
    font-size: 2.2rem;
    font-weight: 750;
    letter-spacing: -0.8px;
    margin-bottom: 0.5rem;
}

/* Subjudul */
[data-testid="stMain"] h2 {
    color: #E2ECF7;
    font-weight: 650;
    margin-top: 1.5rem;
}

/* Judul bagian */
[data-testid="stMain"] h3 {
    color: #D7E8F8;
    font-weight: 600;
}

/* Teks utama */
[data-testid="stMain"] p {
    color: #B8C7D9;
    line-height: 1.7;
}

/* Kartu metrik */
[data-testid="stMain"] [data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #1A2635,
        #151D29
    );
    border: 1px solid rgba(0, 174, 239, 0.20);
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.15);
}

/* Label metrik */
[data-testid="stMain"] [data-testid="stMetricLabel"] {
    color: #9FB5CC;
    font-size: 0.9rem;
}

/* Nilai metrik */
[data-testid="stMain"] [data-testid="stMetricValue"] {
    color: #FFFFFF;
    font-weight: 700;
}

/* Kotak informasi */
[data-testid="stMain"] [data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(0, 174, 239, 0.25);
}

/* Tombol konten utama saja */
[data-testid="stMain"] .stButton > button {
    border-radius: 10px;
    min-height: 44px;
    font-weight: 600;
    transition: all 0.2s ease;
}

/* Tombol utama */
[data-testid="stMain"] .stButton > button[kind="primary"] {
    background: #00AEEF;
    color: #FFFFFF;
    border: 1px solid #00AEEF;
}

/* Hover tombol utama */
[data-testid="stMain"] .stButton > button[kind="primary"]:hover {
    background: #008FC7;
    border-color: #008FC7;
    box-shadow: 0 4px 14px rgba(0, 174, 239, 0.25);
}

/* Tabel */
[data-testid="stMain"] [data-testid="stDataFrame"] {
    border: 1px solid #293747;
    border-radius: 12px;
    overflow: hidden;
}

/* Kotak kode dan path */
[data-testid="stMain"] [data-testid="stCode"] {
    border: 1px solid #293747;
    border-radius: 10px;
}

/* Garis pemisah */
[data-testid="stMain"] hr {
    border-color: #293747;
}

/* Selectbox */
[data-testid="stMain"] [data-testid="stSelectbox"] {
    margin-bottom: 0.5rem;
}

/* Download button */
[data-testid="stMain"] [data-testid="stDownloadButton"] button {
    border-radius: 10px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER DAN MENU NAVIGASI
# ==================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-header">
        <div class="sidebar-logo">🚌</div>
        <div class="sidebar-title">Transjakarta</div>
        <div class="sidebar-subtitle">
            Sistem Prediksi Penumpang Harian
        </div>
    </div>
    """, unsafe_allow_html=True)

    MENU_NAVIGASI = [
        ("🏠 Beranda", "Beranda"),
        ("⚙️ Jalankan Training", "Jalankan Training"),
        ("📁 Dataset Awal", "Dataset Awal"),
        ("🧹 Prapemrosesan", "Prapemrosesan"),
        ("📊 Pembagian Data 80:20", "Pembagian Data 80:20"),
        ("⊖ Model Awal", "Model Awal"),
        ("🔬 Tuning 3-Fold", "Tuning 3-Fold"),
        ("🏆 Model Akhir", "Model Akhir"),
        ("📊 Perbandingan Model", "Perbandingan Model"),
        ("🚌 Rekomendasi Layanan", "Rekomendasi Layanan"),
        ("📉 Analisis Kesalahan", "Analisis Kesalahan"),
        ("📂 File Hasil", "File Hasil"),
    ]

    if "navigasi_sidebar" not in st.session_state:
        st.session_state["navigasi_sidebar"] = "Beranda"

    with st.sidebar:
        for i, (label, nilai_menu) in enumerate(MENU_NAVIGASI):
            if st.button(
                label,
                key=f"nav_menu_{i}",
                use_container_width=True,
                type=(
                    "primary"
                    if st.session_state["navigasi_sidebar"] == nilai_menu
                    else "secondary"
                ),
            ):
                st.session_state["navigasi_sidebar"] = nilai_menu
                st.rerun()

    menu = st.session_state["navigasi_sidebar"]

# ============================================================
# BERANDA
# ============================================================

if menu == "Beranda":

    st.title("XGBoost Regression")
    st.subheader("Prediksi Jumlah Penumpang Transjakarta")

    st.write(
        "Aplikasi ini digunakan untuk menjalankan proses "
        "XGBoost Regression berdasarkan script train_model.py "
        "dan menampilkan hasil setiap tahap pemodelan."
    )

    st.info(
        "Alur: Dataset → Prapemrosesan → Fitur Historis → "
        "Split 80:20 → Model Awal → Evaluasi → "
        "Tuning 3-Fold → Model Akhir → Analisis Kesalahan."
    )

    col1, = st.columns(1)

    with col1:
        st.write("**Dataset**")
        if st.session_state.get("dataset_uploaded") is not None:
            st.success(st.session_state.get("dataset_name", "Dataset sudah diunggah"))
        else:
            st.info("Dataset belum diunggah.")

    laporan = baca_json("13_laporan_pemeriksaan_final.json")

    if laporan:
        st.subheader("Status pemeriksaan terakhir")

        st.metric(
            "File tersedia",
            laporan.get("jumlah_file_tersedia", 0),
        )

        st.metric(
            "Status",
            laporan.get("status_pemeriksaan", "Belum tersedia"),
        )


# ============================================================
# JALANKAN TRAINING
# ============================================================

elif menu == "Jalankan Training":

    st.title("Jalankan XGBoost Regression")
    st.write(
        "Unggah dataset Excel, lalu jalankan setiap tahap secara berurutan. "
        "Model Awal, Tuning 3-Fold, dan Model Akhir dijalankan terpisah."
    )

    df_dataset_upload = st.session_state["df_dataset_upload"]

    if st.session_state.get("df_dataset_upload") is None:
        st.info("Upload dataset Excel terlebih dahulu untuk memulai.")
    else:
        st.divider()
        st.subheader("Tahap 1 — Prapemrosesan dan Pembagian Data 80:20")
        if st.button("Jalankan Prapemrosesan & Split 80:20", type="primary", use_container_width=True):
            try:
                with st.spinner("Memproses dataset dan membagi data secara kronologis..."):
                    data_pipeline = jalankan_prapemrosesan(st.session_state["df_dataset_upload"])
                st.session_state["data_pipeline"] = data_pipeline
                st.session_state["tahap_preprocessing_selesai"] = True
                st.session_state["tahap_model_awal_selesai"] = False
                st.session_state["tahap_tuning_selesai"] = False
                st.session_state["tahap_model_terbaik_selesai"] = False
                st.success(
                    f"Prapemrosesan selesai. Data latih: {len(data_pipeline['X_train']):,}; "
                    f"data uji: {len(data_pipeline['X_test']):,}."
                )
            except Exception as error:
                st.exception(error)

        if st.session_state.get("tahap_preprocessing_selesai"):
            st.success("Tahap 1 selesai — data pemodelan dan split 80:20 tersedia.")

        st.divider()
        st.subheader("Tahap 2 — Model Awal")
        if not st.session_state.get("tahap_preprocessing_selesai"):
            st.warning("Selesaikan Tahap 1 terlebih dahulu.")
        elif st.button("Jalankan Model Awal", use_container_width=True):
            try:
                with st.spinner("Melatih dan mengevaluasi Model Awal..."):
                    model_awal, metrik_awal = jalankan_model_awal(st.session_state["data_pipeline"])
                st.session_state["model_awal"] = model_awal
                st.session_state["metrik_model_awal"] = metrik_awal
                st.session_state["tahap_model_awal_selesai"] = True
                st.session_state["tahap_tuning_selesai"] = False
                st.session_state["tahap_model_terbaik_selesai"] = False
                st.success("Model Awal selesai.")
                tampilkan_metrik(metrik_awal)
            except Exception as error:
                st.exception(error)

        if st.session_state.get("tahap_model_awal_selesai"):
            st.success("Tahap 2 selesai — hasil Model Awal tersimpan.")

        st.divider()
        st.subheader("Tahap 3 — Tuning 3-Fold")
        if not st.session_state.get("tahap_model_awal_selesai"):
            st.warning("Jalankan Model Awal terlebih dahulu.")
        elif st.button("Jalankan Tuning 3-Fold", use_container_width=True):
            try:
                with st.spinner("Tuning berjalan. Grid Search mengevaluasi kombinasi parameter dengan 3 fold..."):
                    grid, model_tuning, metrik_tuning = jalankan_tuning(st.session_state["data_pipeline"])
                st.session_state["grid_search"] = grid
                st.session_state["model_tuning"] = model_tuning
                st.session_state["metrik_model_tuning"] = metrik_tuning
                st.session_state["tahap_tuning_selesai"] = True
                st.session_state["tahap_model_terbaik_selesai"] = False
                st.success("Tuning 3-Fold selesai.")

                tampilkan_metrik(metrik_tuning)

                st.subheader("Parameter Terbaik")

                parameter_terbaik = grid.best_params_

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "Learning Rate",
                        parameter_terbaik.get("learning_rate", "-")
                    )

                with col2:
                    st.metric(
                        "Max Depth",
                        parameter_terbaik.get("max_depth", "-")
                    )

                with col3:
                    st.metric(
                        "N Estimators",
                        parameter_terbaik.get("n_estimators", "-")
                    )

                with col4:
                    st.metric(
                        "Subsample",
                        parameter_terbaik.get("subsample", "-")
                    )

            except Exception as error:
                st.exception(error)


        if st.session_state.get("tahap_tuning_selesai"):
            st.success(
                "Tahap 3 selesai — model hasil tuning "
                "dan parameter terbaik tersimpan."
            )

            metrik_awal = st.session_state.get(
                "metrik_model_awal"
            )

            metrik_tuning = st.session_state.get(
                "metrik_model_tuning"
            )

            if (
                isinstance(metrik_awal, dict)
                and isinstance(metrik_tuning, dict)
            ):

                st.divider()
                st.subheader(
                    "Perbandingan Model Sebelum dan Sesudah Tuning"
                )

                daftar_metrik = [
                    "RMSE",
                    "MAE",
                    "MSE",
                    "R2",
                ]

                data_perbandingan = []

                for nama_metrik in daftar_metrik:

                    nilai_awal = float(
                        metrik_awal[nama_metrik]
                    )

                    nilai_tuning = float(
                        metrik_tuning[nama_metrik]
                    )

                    perubahan = nilai_tuning - nilai_awal

                    if nama_metrik == "R2":

                        status = (
                            "Membaik"
                            if perubahan > 0
                            else "Memburuk"
                            if perubahan < 0
                            else "Tidak berubah"
                        )

                    else:

                        status = (
                            "Membaik"
                            if perubahan < 0
                            else "Memburuk"
                            if perubahan > 0
                            else "Tidak berubah"
                        )

                    data_perbandingan.append({
                        "Metrik": nama_metrik,
                        "Model Awal": nilai_awal,
                        "Tuning 3-Fold": nilai_tuning,
                        "Perubahan": perubahan,
                        "Status": status,
                    })

                df_perbandingan = pd.DataFrame(
                    data_perbandingan
                )

                st.dataframe(
                    df_perbandingan.style.format({
                        "Model Awal": "{:.12f}",
                        "Tuning 3-Fold": "{:.12f}",
                        "Perubahan": "{:+.12f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    "RMSE, MAE, dan MSE lebih baik jika nilainya "
                    "lebih rendah. R² lebih baik jika nilainya "
                    "lebih tinggi."
                )

                st.divider()

                # Grafik RMSE
                st.markdown("#### Perbandingan RMSE")

                st.bar_chart(
                    pd.DataFrame({
                        "Model Awal": [
                            float(metrik_awal["RMSE"])
                        ],
                        "Tuning 3-Fold": [
                            float(metrik_tuning["RMSE"])
                        ],
                    }, index=["RMSE"]),
                    use_container_width=True,
                )

                # Grafik MAE
                st.markdown("#### Perbandingan MAE")

                st.bar_chart(
                    pd.DataFrame({
                        "Model Awal": [
                            float(metrik_awal["MAE"])
                        ],
                        "Tuning 3-Fold": [
                            float(metrik_tuning["MAE"])
                        ],
                    }, index=["MAE"]),
                    use_container_width=True,
                )

                # Grafik MSE
                st.markdown("#### Perbandingan MSE")

                st.bar_chart(
                    pd.DataFrame({
                        "Model Awal": [
                            float(metrik_awal["MSE"])
                        ],
                        "Tuning 3-Fold": [
                            float(metrik_tuning["MSE"])
                        ],
                    }, index=["MSE"]),
                    use_container_width=True,
                )

                # Grafik R2
                st.markdown("#### Perbandingan R²")

                st.bar_chart(
                    pd.DataFrame({
                        "Model Awal": [
                            float(metrik_awal["R2"])
                        ],
                        "Tuning 3-Fold": [
                            float(metrik_tuning["R2"])
                        ],
                    }, index=["R²"]),
                    use_container_width=True,
                )

            else:
                st.info(
                    "Perbandingan belum tersedia. "
                    "Jalankan Model Awal dan Tuning 3-Fold "
                    "terlebih dahulu."
                )

        st.divider()
        st.subheader("Tahap 4 — Model Akhir")

        if not st.session_state.get("tahap_tuning_selesai"):
            st.warning("Selesaikan Tuning 3-Fold terlebih dahulu.")
        elif st.button("Jalankan Model Akhir", use_container_width=True):
            try:
                with st.spinner("Menjalankan evaluasi one-step-ahead, prediksi 7 hari, dan pemeriksaan model final..."):
                    metrik_final, laporan_final = jalankan_model_terbaik(
                        st.session_state["data_pipeline"],
                        st.session_state["model_tuning"]
                    )
                st.session_state["metrik_model_final"] = metrik_final
                st.session_state["laporan_model_final"] = laporan_final
                st.session_state["tahap_model_terbaik_selesai"] = True
                st.subheader("Laporan Pemeriksaan Model")

                if laporan_final:

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "File Wajib",
                            laporan_final.get("jumlah_file_wajib", "-")
                        )

                    with col2:
                        st.metric(
                            "File Tersedia",
                            laporan_final.get("jumlah_file_tersedia", "-")
                        )

                    with col3:
                        st.metric(
                            "File Tidak Tersedia",
                            laporan_final.get("jumlah_file_tidak_tersedia", "-")
                        )

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "Fitur Model",
                            laporan_final.get("jumlah_fitur_model", "-")
                        )

                    with col2:
                        st.metric(
                            "Fitur Data",
                            laporan_final.get("jumlah_fitur_data", "-")
                        )

                    with col3:
                        st.metric(
                            "Status Pemeriksaan",
                            laporan_final.get("status_pemeriksaan", "-")
                        )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.success(
                            f"Verifikasi Model: "
                            f"{laporan_final.get('verifikasi_model', '-')}"
                        )

                    with col2:
                        st.success(
                            f"Verifikasi Prediksi: "
                            f"{laporan_final.get('verifikasi_prediksi', '-')}"
                        )

                    file_tidak_tersedia = laporan_final.get(
                        "file_tidak_tersedia", []
                    )

                    if file_tidak_tersedia:
                        st.warning("Terdapat file yang belum tersedia.")

                        st.dataframe(
                            pd.DataFrame({
                                "File Tidak Tersedia": file_tidak_tersedia
                            }),
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info("Seluruh file yang dibutuhkan tersedia.")
                
            except Exception as error:
                st.exception(error)

        if st.session_state.get("tahap_model_terbaik_selesai"):
            st.success("Semua tahap selesai. File hasil dapat dilihat pada menu File Hasil.")

elif menu == "Model Akhir":

    st.title("Model Akhir")
    st.write(
        "Halaman ini menampilkan evaluasi model XGBoost terbaik pada "
        "seluruh data uji 20% menggunakan fitur historis aktual "
        "(one-step-ahead), serta prediksi recursive untuk tujuh hari ke depan."
    )

    if not st.session_state.get("tahap_model_terbaik_selesai"):

        st.info(
            "Model Akhir belum dijalankan. "
            "Buka menu Jalankan Training, selesaikan Tuning 3-Fold, "
            "kemudian klik Jalankan Model Akhir."
        )

    else:

        st.subheader("Evaluasi Model Akhir")

        metrik_final = st.session_state.get("metrik_model_final")

        if metrik_final is None:
            metrik_final = baca_json(
                "10_evaluasi_model_akhir.json"
            )

        if metrik_final:
            tampilkan_metrik(metrik_final)
        else:
            st.warning("File evaluasi Model Akhir belum tersedia.")

        st.divider()

        st.subheader("Parameter Model Akhir")

        metadata = baca_json("12_metadata_model_final.json")

        if metadata:
            parameter = metadata.get("parameter_model", {})

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "N Estimators",
                    parameter.get("n_estimators", "-")
                )

            with col2:
                st.metric(
                    "Max Depth",
                    parameter.get("max_depth", "-")
                )

            with col3:
                st.metric(
                    "Learning Rate",
                    parameter.get("learning_rate", "-")
                )

            with col4:
                st.metric(
                    "Subsample",
                    parameter.get("subsample", "-")
                )

            st.caption(
                f"Objective: {parameter.get('objective', '-')}"
            )

        else:
            st.warning("Metadata model final belum tersedia.")

        st.divider()

        st.subheader("Prediksi 7 Hari ke Depan")
        st.caption(
            "Evaluasi model di atas menggunakan seluruh data uji 20% dengan "
            "fitur historis aktual. Tabel di bawah merupakan prediksi recursive "
            "masa depan dan bukan data untuk menghitung metrik evaluasi. "
            "Nilai aktual resmi hanya tersedia setelah data observasi diterbitkan."
        )

        tanggal_awal_prediksi = st.date_input(
            "Tanggal awal prediksi",
            value=pd.Timestamp("2026-10-01").date(),
            help="Tanggal harus setelah tanggal terakhir pada dataset."
        )

        if st.button(
            "Jalankan Prediksi 7 Hari",
            type="primary",
            key="jalankan_prediksi_model_akhir"
        ):
            try:
                model_final = joblib.load(
                    FOLDER_OUTPUT / "12_model_xgboost_final.joblib"
                )
                df_historis = baca_csv("03_target_validasi.csv")
                if df_historis is None:
                    raise ValueError("Data historis belum tersedia.")

                prediksi_7_hari_ke_depan(
                    model_final,
                    df_historis,
                    tanggal_mulai=tanggal_awal_prediksi
                )
                st.success("Prediksi 7 hari berhasil dibuat.")
            except Exception as error:
                st.error(f"Prediksi gagal dijalankan: {error}")

        tampilkan_csv("14_prediksi_7_hari_ke_depan.csv")

        file_prediksi_akhir = (
            FOLDER_OUTPUT / "14_prediksi_7_hari_ke_depan.csv"
        )
        if file_prediksi_akhir.exists():
            with open(file_prediksi_akhir, "rb") as file:  # noqa: SIM115
                st.download_button(
                    label="Download Prediksi 7 Hari ke Depan",
                    data=file,
                    file_name="prediksi_7_hari_ke_depan.csv",
                    mime="text/csv",
                    key="download_prediksi_model_akhir",
                )

        st.divider()

        st.subheader("Laporan Pemeriksaan Model")

        laporan_final = st.session_state.get("laporan_model_final")

        if laporan_final is None:
            laporan_final = baca_json(
                "13_laporan_pemeriksaan_final.json"
            )

        if laporan_final:

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "File Wajib",
                    laporan_final.get(
                        "jumlah_file_wajib",
                        "-"
                    )
                )

            with col2:
                st.metric(
                    "File Tersedia",
                    laporan_final.get(
                        "jumlah_file_tersedia",
                        "-"
                    )
                )

            with col3:
                st.metric(
                    "File Tidak Tersedia",
                    laporan_final.get(
                        "jumlah_file_tidak_tersedia",
                        "-"
                    )
                )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Fitur Model",
                    laporan_final.get(
                        "jumlah_fitur_model",
                        "-"
                    )
                )

            with col2:
                st.metric(
                    "Fitur Data",
                    laporan_final.get(
                        "jumlah_fitur_data",
                        "-"
                    )
                )

            with col3:
                status = laporan_final.get(
                    "status_pemeriksaan",
                    "-"
                )

                if status == "Lengkap":
                    st.success(
                        f"Status Pemeriksaan: {status}"
                    )
                else:
                    st.warning(
                        f"Status Pemeriksaan: {status}"
                    )

            col1, col2 = st.columns(2)

            with col1:
                verifikasi_model = laporan_final.get(
                    "verifikasi_model",
                    "-"
                )

                if verifikasi_model == "Berhasil":
                    st.success(
                        f"Verifikasi Model: {verifikasi_model}"
                    )
                else:
                    st.warning(
                        f"Verifikasi Model: {verifikasi_model}"
                    )

            with col2:
                verifikasi_prediksi = laporan_final.get(
                    "verifikasi_prediksi",
                    "-"
                )

                if verifikasi_prediksi == "Berhasil":
                    st.success(
                        f"Verifikasi Prediksi: {verifikasi_prediksi}"
                    )
                else:
                    st.warning(
                        f"Verifikasi Prediksi: {verifikasi_prediksi}"
                    )

            file_tidak_tersedia = laporan_final.get(
                "file_tidak_tersedia",
                []
            )

            if file_tidak_tersedia:
                st.warning("Terdapat file yang belum tersedia.")

                st.dataframe(
                    pd.DataFrame({
                        "File Tidak Tersedia":
                            file_tidak_tersedia
                    }),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(
                    "Seluruh file yang dibutuhkan tersedia."
                )

        else:
            st.warning(
                "Laporan pemeriksaan belum tersedia."
            )

# ============================================================
# DATASET AWAL
# ============================================================

elif menu == "Dataset Awal":

    st.title("Dataset Awal")

    st.write(
        "Dataset awal merupakan data yang digunakan sebagai masukan "
        "sebelum masuk ke tahap prapemrosesan."
    )

    # Membuat template dataset kosong
    template_dataset = pd.DataFrame(columns=[
        "periode_data",
        "tanggal",
        "jenis_moda",
        "jumlah_penumpang_per_hari"
    ])

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        template_dataset.to_excel(
            writer,
            index=False,
            sheet_name="Data"
        )

    output.seek(0)

    st.subheader("Keterangan Kolom")

    keterangan_kolom = pd.DataFrame({
        "Kolom": [
            "periode_data",
            "tanggal",
            "jenis_moda",
            "jumlah_penumpang_per_hari"
        ],
        "Keterangan": [
            "Periode data yang menunjukkan periode atau bulan data.",
            "Tanggal data jumlah penumpang.",
            "Jenis moda transportasi yang digunakan.",
            "Jumlah penumpang Transjakarta pada tanggal tersebut."
        ]
    })

    st.dataframe(
        keterangan_kolom,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Dataset yang Telah Diunggah")

    df_awal = st.session_state.get("df_dataset_upload")

    if df_awal is None:

        st.info(
            "Dataset belum diunggah. Download template di atas, "
            "isi dataset, kemudian upload melalui menu Jalankan Training."
        )

    else:

        st.write("Data sebelum prapemrosesan")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Jumlah baris",
            f"{len(df_awal):,}"
        )

        col2.metric(
            "Jumlah kolom",
            f"{len(df_awal.columns):,}"
        )

        col3.metric(
            "Nilai kosong",
            f"{int(df_awal.isna().sum().sum()):,}"
        )

        st.subheader("Seluruh data awal")

        st.dataframe(
            df_awal,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Tipe data")

        tipe_data = pd.DataFrame({
            "Kolom": df_awal.columns,
            "Tipe Data": df_awal.dtypes.astype(str).values,
            "Jumlah Kosong": df_awal.isna().sum().values,
        })

        st.dataframe(
            tipe_data,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# PRAPEMROSESAN
# ============================================================

elif menu == "Prapemrosesan":

    st.title("Prapemrosesan Data")

    tahap = st.selectbox(
        "Pilih hasil tahap prapemrosesan",
        [
            "Data terurut",
            "Target validasi",
            "Fitur kalender",
            "Fitur historis",
            "Data pemodelan",
        ],
    )

    file_tahap = {
        "Data terurut": "02_data_terurut.csv",
        "Target validasi": "03_target_validasi.csv",
        "Fitur kalender": "04_data_fitur_kalender.csv",
        "Fitur historis": "05_data_fitur_historis.csv",
        "Data pemodelan": "06_data_pemodelan.csv",
    }

    tampilkan_csv(file_tahap[tahap])


# ============================================================
# PEMBAGIAN DATA 80:20
# ============================================================

elif menu == "Pembagian Data 80:20":

    st.title("Pembagian Data 80:20")

    data_latih = baca_csv("06_data_latih.csv")
    data_uji = baca_csv("06_data_uji.csv")

    if data_latih is None or data_uji is None:
        st.warning("Data latih dan data uji belum tersedia.")

    else:
        jumlah_latih = len(data_latih)
        jumlah_uji = len(data_uji)
        jumlah_total = jumlah_latih + jumlah_uji

        col1, col2, col3 = st.columns(3)

        col1.metric("Data latih", f"{jumlah_latih:,}")
        col2.metric("Data uji", f"{jumlah_uji:,}")
        col3.metric("Total data", f"{jumlah_total:,}")

        st.write(
            f"Proporsi data latih: "
            f"{jumlah_latih / jumlah_total * 100:.2f}%"
        )

        st.write(
            f"Proporsi data uji: "
            f"{jumlah_uji / jumlah_total * 100:.2f}%"
        )

        st.subheader("Data Latih")
        tampilkan_csv("06_data_latih.csv")

        st.subheader("Data Uji")
        tampilkan_csv("06_data_uji.csv")


# ============================================================
# MODEL AWAL
# ============================================================

elif menu == "Model Awal":

    st.title("Pelatihan dan Evaluasi Model Awal")

    st.subheader("Evaluasi Model Awal")

    metrik_awal = baca_json(
        "07_evaluasi_model_awal.json"
    )

    tampilkan_metrik(metrik_awal)

    st.subheader("Detail metrik")

    st.subheader("Hasil Prediksi Model Awal")

    tampilkan_csv(
        "07_prediksi_model_awal.csv"
    )


# ============================================================
# PERBANDINGAN MODEL
# ============================================================

elif menu == "Perbandingan Model":

    st.title("Perbandingan Model Sebelum dan Sesudah Tuning")

    st.write(
        "Halaman ini membandingkan performa Model Awal "
        "dengan model hasil Tuning 3-Fold berdasarkan "
        "metrik evaluasi pada data pengujian yang sama."
    )

    metrik_awal = baca_json(
        "07_evaluasi_model_awal.json"
    )

    metrik_tuning = baca_json(
        "08_evaluasi_model_tuning.json"
    )

    if metrik_awal is None or metrik_tuning is None:

        st.warning(
            "Hasil evaluasi belum tersedia. "
            "Jalankan Model Awal dan Tuning 3-Fold "
            "terlebih dahulu."
        )

    else:

        daftar_metrik = [
            "RMSE",
            "MAE",
            "MSE",
            "R2",
        ]

        nama_model = [
            "Model Awal",
            "Model Tuning 3-Fold",
        ]

        # ----------------------------------------------------
        # RINGKASAN METRIK
        # ----------------------------------------------------

        st.subheader("Ringkasan Performa Model")

        kolom = st.columns(4)

        for kolom_ui, nama_metrik in zip(
            kolom,
            daftar_metrik
        ):

            nilai_awal = float(
                metrik_awal[nama_metrik]
            )

            nilai_tuning = float(
                metrik_tuning[nama_metrik]
            )

            kolom_ui.metric(
                label=nama_metrik,
                value=f"{nilai_tuning:,.4f}",
                delta=f"{nilai_tuning - nilai_awal:,.4f}",
                delta_color=(
                    "inverse"
                    if nama_metrik != "R2"
                    else "normal"
                ),
            )

        st.divider()

        # ----------------------------------------------------
        # TABEL PERBANDINGAN
        # ----------------------------------------------------

        st.subheader("Tabel Perbandingan Sebelum dan Sesudah Tuning")

        data_perbandingan = []

        for nama_metrik in daftar_metrik:

            nilai_awal = float(
                metrik_awal[nama_metrik]
            )

            nilai_tuning = float(
                metrik_tuning[nama_metrik]
            )

            perubahan = nilai_tuning - nilai_awal

            if nama_metrik in ["RMSE", "MAE", "MSE"]:

                if nilai_awal != 0:
                    persentase = (
                        (nilai_awal - nilai_tuning)
                        / nilai_awal
                    ) * 100
                else:
                    persentase = None

                if perubahan < 0:
                    status = "Membaik"
                elif perubahan > 0:
                    status = "Memburuk"
                else:
                    status = "Tidak berubah"

            else:

                persentase = None

                if perubahan > 0:
                    status = "Membaik"
                elif perubahan < 0:
                    status = "Memburuk"
                else:
                    status = "Tidak berubah"

            data_perbandingan.append({
                "Metrik": nama_metrik,
                "Model Awal": nilai_awal,
                "Model Tuning 3-Fold": nilai_tuning,
                "Perubahan": perubahan,
                "Persentase Perbaikan (%)": persentase,
                "Status": status,
            })

        df_perbandingan = pd.DataFrame(
            data_perbandingan
        )

        st.dataframe(
            df_perbandingan,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Model Awal": st.column_config.NumberColumn(
                    format="%.12f"
                ),
                "Model Tuning 3-Fold": st.column_config.NumberColumn(
                    format="%.12f"
                ),
                "Perubahan": st.column_config.NumberColumn(
                    format="%.12f"
                ),
                "Persentase Perbaikan (%)": st.column_config.NumberColumn(
                    format="%.6f%%"
                ),
            },
        )

        st.caption(
            "Persentase perbaikan dihitung untuk RMSE, MAE, "
            "dan MSE. Nilai positif menunjukkan penurunan "
            "kesalahan. R² dibandingkan berdasarkan perubahan "
            "nilai koefisien determinasi."
        )

        st.divider()

        # ----------------------------------------------------
        # GRAFIK RMSE
        # ----------------------------------------------------

        st.subheader("Perbandingan RMSE")

        df_rmse = pd.DataFrame({
            "RMSE": [
                float(metrik_awal["RMSE"]),
                float(metrik_tuning["RMSE"]),
            ]
        }, index=nama_model)

        st.bar_chart(
            df_rmse,
            use_container_width=True,
        )

        st.caption(
            "RMSE yang lebih rendah menunjukkan "
            "kesalahan prediksi yang lebih kecil."
        )

        # ----------------------------------------------------
        # GRAFIK MAE
        # ----------------------------------------------------

        st.subheader("Perbandingan MAE")

        df_mae = pd.DataFrame({
            "MAE": [
                float(metrik_awal["MAE"]),
                float(metrik_tuning["MAE"]),
            ]
        }, index=nama_model)

        st.bar_chart(
            df_mae,
            use_container_width=True,
        )

        st.caption(
            "MAE menunjukkan rata-rata besar kesalahan "
            "prediksi tanpa memperhatikan arah kesalahan."
        )

        # ----------------------------------------------------
        # GRAFIK MSE
        # ----------------------------------------------------

        st.subheader("Perbandingan MSE")

        df_mse = pd.DataFrame({
            "MSE": [
                float(metrik_awal["MSE"]),
                float(metrik_tuning["MSE"]),
            ]
        }, index=nama_model)

        st.bar_chart(
            df_mse,
            use_container_width=True,
        )

        st.caption(
            "MSE memberikan penalti lebih besar "
            "terhadap kesalahan prediksi yang besar."
        )

        # ----------------------------------------------------
        # GRAFIK R2
        # ----------------------------------------------------

        st.subheader("Perbandingan R²")

        df_r2 = pd.DataFrame({
            "R²": [
                float(metrik_awal["R2"]),
                float(metrik_tuning["R2"]),
            ]
        }, index=nama_model)

        st.bar_chart(
            df_r2,
            use_container_width=True,
        )

        st.caption(
            "R² yang lebih tinggi menunjukkan "
            "kemampuan model menjelaskan variasi "
            "nilai aktual yang lebih baik."
        )

        st.divider()

        # ----------------------------------------------------
        # DETAIL METRIK LENGKAP
        # ----------------------------------------------------

        st.subheader("Detail Nilai Metrik")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Model Awal")

            metrik1, metrik2 = st.columns(2)

            with metrik1:
                st.metric(
                    "RMSE",
                    f"{metrik_awal['RMSE']:,.2f}"
                )

            with metrik2:
                st.metric(
                    "MAE",
                    f"{metrik_awal['MAE']:,.2f}"
                )

            metrik3, metrik4 = st.columns(2)

            with metrik3:
                st.metric(
                    "MSE",
                    f"{metrik_awal['MSE']:,.2f}"
                )

            with metrik4:
                st.metric(
                    "R²",
                    f"{metrik_awal['R2']:.4f}"
                )


        with col2:

            st.markdown("#### Model Tuning 3-Fold")

            metrik1, metrik2 = st.columns(2)

            with metrik1:
                st.metric(
                    "RMSE",
                    f"{metrik_tuning['RMSE']:,.2f}"
                )

            with metrik2:
                st.metric(
                    "MAE",
                    f"{metrik_tuning['MAE']:,.2f}"
                )

            metrik3, metrik4 = st.columns(2)

            with metrik3:
                st.metric(
                    "MSE",
                    f"{metrik_tuning['MSE']:,.2f}"
                )

            with metrik4:
                st.metric(
                    "R²",
                    f"{metrik_tuning['R2']:.4f}"
                )


# ============================================================
# TUNING 3-FOLD
# ============================================================

elif menu == "Tuning 3-Fold":

    st.title("Hyperparameter Tuning 3-Fold")

    st.write(
        "Tuning menggunakan GridSearchCV dengan "
        "TimeSeriesSplit sebanyak 3 fold. "
        "Parameter terbaik dipilih berdasarkan "
        "rata-rata RMSE validasi."
    )

    hasil_grid = baca_csv(
        "08_hasil_grid_search.csv"
    )

    if hasil_grid is None:
        st.warning("Hasil Grid Search belum tersedia.")

    else:
        st.metric(
            "Jumlah kombinasi parameter",
            f"{len(hasil_grid):,}",
        )

        st.metric(
            "Jumlah fold",
            "3",
        )

        st.metric(
            "Total evaluasi fold",
            f"{len(hasil_grid) * 3:,}",
        )

        # Mengubah skor negatif dari sklearn
        # menjadi nilai RMSE positif
        kolom_fold = [
            "split0_test_score",
            "split1_test_score",
            "split2_test_score",
        ]

        hasil_grid["RMSE_Rata_Rata_CV"] = (
            -hasil_grid["mean_test_score"]
        )

        hasil_grid["RMSE_Std_CV"] = (
            hasil_grid["std_test_score"]
        )

        for nomor, kolom in enumerate(kolom_fold, start=1):
            if kolom in hasil_grid.columns:
                hasil_grid[f"RMSE_Fold_{nomor}"] = (
                    -hasil_grid[kolom]
                )

        hasil_grid["Parameter"] = (
            hasil_grid["params"].astype(str)
        )

        tabel_ringkasan = hasil_grid[
            [
                "rank_test_score",
                "Parameter",
                "RMSE_Fold_1",
                "RMSE_Fold_2",
                "RMSE_Fold_3",
                "RMSE_Rata_Rata_CV",
                "RMSE_Std_CV",
            ]
        ].sort_values("rank_test_score")

        st.subheader("Seluruh kombinasi parameter")

        st.dataframe(
            tabel_ringkasan,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Unduh seluruh hasil tuning",
            data=tabel_ringkasan.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="hasil_tuning_3_fold.csv",
            mime="text/csv",
        )

        # Menampilkan setiap kombinasi dan fold
        st.subheader("Detail evaluasi setiap fold")

        detail_fold = []

        for _, baris in hasil_grid.iterrows():

            for nomor, kolom in enumerate(
                kolom_fold,
                start=1,
            ):

                if kolom in hasil_grid.columns:

                    detail_fold.append({
                        "Parameter": str(baris["params"]),
                        "Fold": nomor,
                        "RMSE": -float(baris[kolom]),
                    })

        df_detail_fold = pd.DataFrame(
            detail_fold
        )

        st.dataframe(
            df_detail_fold,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Evaluasi model hasil tuning")

        metrik_tuning = baca_json(
            "08_evaluasi_model_tuning.json"
        )

        tampilkan_metrik(metrik_tuning)

        st.subheader("Prediksi model hasil tuning")

        tampilkan_csv(
            "08_prediksi_model_tuning.csv"
        )


# ============================================================
# ANALISIS KESALAHAN
# ============================================================

elif menu == "Analisis Kesalahan":

    st.title("Analisis Kesalahan Prediksi")

    st.caption(
        "Analisis kesalahan dihitung dari seluruh data uji 20% "
        "menggunakan prediksi one-step-ahead dan fitur historis aktual."
    )
    st.subheader("Analisis Kesalahan Per Bulan")

    tampilkan_csv(
        "11_analisis_kesalahan_one_step.csv"
    )

    st.subheader("10 Kesalahan Prediksi Terbesar")

    tampilkan_csv(
        "11_kesalahan_prediksi_terbesar.csv"
    )

    st.subheader("Ringkasan Bias Prediksi pada Data Uji")

    ringkasan_kesalahan = baca_json(
    "11_ringkasan_kesalahan_one_step.json"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "MAE",
            f"{ringkasan_kesalahan.get('MAE', 0):,.2f}"
        )

    with col2:
        st.metric(
            "MSE",
            f"{ringkasan_kesalahan.get('MSE', 0):,.2f}"
        )

    with col3:
        st.metric(
            "RMSE",
            f"{ringkasan_kesalahan.get('RMSE', 0):,.2f}"
        )

    with col4:
        st.metric(
            "R²",
            f"{ringkasan_kesalahan.get('R2', 0):.4f}"
        )

# ============================================================
# REKOMENDASI LAYANAN
# ============================================================

elif menu == "Rekomendasi Layanan":

    st.title("Rekomendasi Penyediaan Layanan Bus")

    st.write(
        "Modul ini menggunakan hasil prediksi jumlah "
        "penumpang dan parameter operasional untuk "
        "menghitung kebutuhan layanan bus."
    )

    st.info(
        "XGBoost berperan pada prediksi jumlah penumpang. "
        "Perhitungan kebutuhan armada dilakukan menggunakan "
        "parameter operasional."
    )

    st.subheader("Parameter Operasional")

    kolom1, kolom2 = st.columns(2)

    with kolom1:

        prediksi_penumpang = st.number_input(
            "Prediksi jumlah penumpang",
            min_value=0,
            value=0,
            step=1
        )

        kapasitas_bus = st.number_input(
            "Kapasitas bus",
            min_value=1,
            value=80,
            step=1
        )

        headway_menit = st.number_input(
            "Headway (menit)",
            min_value=1.0,
            value=10.0,
            step=1.0
        )

    with kolom2:

        waktu_putaran_menit = st.number_input(
            "Waktu putaran (menit)",
            min_value=1.0,
            value=60.0,
            step=1.0
        )

        armada_tersedia = st.number_input(
            "Armada tersedia",
            min_value=0,
            value=1,
            step=1
        )

    if st.button(
        "Hitung Rekomendasi Layanan",
        type="primary",
        use_container_width=True
    ):

        try:

            hasil_rekomendasi = (
                hitung_rekomendasi_layanan(
                    prediksi_penumpang=(
                        prediksi_penumpang
                    ),
                    kapasitas_bus=(
                        kapasitas_bus
                    ),
                    headway_menit=(
                        headway_menit
                    ),
                    waktu_putaran_menit=(
                        waktu_putaran_menit
                    ),
                    armada_tersedia=(
                        armada_tersedia
                    )
                )
            )

            st.subheader(
                "Hasil Rekomendasi"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Prediksi Penumpang",
                f"{hasil_rekomendasi['prediksi_penumpang']:,}"
            )

            col2.metric(
                "Kebutuhan Armada",
                f"{hasil_rekomendasi['kebutuhan_armada']:,}"
            )

            col3.metric(
                "Armada Tersedia",
                f"{hasil_rekomendasi['armada_tersedia']:,}"
            )

            st.write(
                "**Status Armada:** "
                + hasil_rekomendasi[
                    "status_armada"
                ]
            )

            st.write(
                "**Status Kapasitas:** "
                + hasil_rekomendasi[
                    "status_kapasitas"
                ]
            )

            st.write(
                "**Estimasi Kapasitas Layanan:** "
                + f"{hasil_rekomendasi['estimasi_kapasitas_layanan']:,}"
                + " penumpang"
            )

        except Exception as error:

            st.error(
                f"Perhitungan gagal: {error}"
            )


# ============================================================
# FILE HASIL
# ============================================================

elif menu == "File Hasil":

    st.title("Daftar File Hasil Training")

    daftar_status = []

    for nama, file in FILE_HASIL.items():

        path = FOLDER_OUTPUT / file

        daftar_status.append({
            "Tahap": nama,
            "Nama File": file,
            "Status": (
                "Tersedia"
                if path.exists()
                else "Belum tersedia"
            ),
        })

    df_status = pd.DataFrame(
        daftar_status
    )

    st.dataframe(
        df_status,
        use_container_width=True,
        hide_index=True,
    )

    jumlah_ada = sum(
        (FOLDER_OUTPUT / file).exists()
        for file in FILE_HASIL.values()
    )

    st.metric(
        "File tersedia",
        f"{jumlah_ada} / {len(FILE_HASIL)}",
    )

    st.divider()
    st.subheader("Laporan Excel: Hasil Tuning dan Prediksi 7 Hari")
    st.caption(
        "Tabel tuning memuat nomor parameter dan metrik Model Awal vs Tuning. "
        "Tabel prediksi menampilkan 1–7 Oktober 2026. Estimasi Aktual merupakan "
        "pembanding berdasarkan rata-rata historis hari yang sama, bukan "
        "observasi aktual resmi. Metrik di bawahnya berasal dari evaluasi data "
        "uji 20%, bukan dari tanggal prediksi masa depan."
    )

    st.markdown("**Parameter operasional untuk kolom Rekomendasi**")
    kolom_ops1, kolom_ops2, kolom_ops3, kolom_ops4 = st.columns(4)
    with kolom_ops1:
        kapasitas_bus_laporan = st.number_input(
            "Kapasitas penumpang per bus", min_value=0, value=0, step=1,
            key="laporan_kapasitas_bus"
        )
    with kolom_ops2:
        headway_laporan = st.number_input(
            "Headway (menit)", min_value=0.0, value=0.0, step=1.0,
            key="laporan_headway"
        )
    with kolom_ops3:
        waktu_putaran_laporan = st.number_input(
            "Waktu putaran (menit)", min_value=0.0, value=0.0, step=5.0,
            key="laporan_waktu_putaran"
        )
    with kolom_ops4:
        armada_laporan = st.number_input(
            "Armada tersedia", min_value=0, value=0, step=1,
            key="laporan_armada"
        )

    try:
        tabel_tuning_laporan, tabel_prediksi_laporan = buat_data_tabel_laporan(
            kapasitas_bus=kapasitas_bus_laporan,
            headway_menit=headway_laporan,
            waktu_putaran_menit=waktu_putaran_laporan,
            armada_tersedia=armada_laporan,
        )

        st.markdown("**Tabel Hasil Tuning Parameter XGBoost**")
        st.dataframe(
            tabel_tuning_laporan,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Tabel Hasil Prediksi 7 Hari ke Depan**")
        st.caption(
            "Periode prediksi: 1–7 Oktober 2026. Kolom Estimasi Aktual "
            "menggunakan rata-rata historis pada hari dalam minggu yang sama; "
            "bukan observasi aktual lembaga. Metrik evaluasi berasal dari 7 hari data uji."
        )

        # Tabel Streamlit native dengan teks rekomendasi dibungkus ke bawah
        # dalam sel yang sama. Tidak membuat tabel rekomendasi terpisah.
        tabel_prediksi_style = (
            tabel_prediksi_laporan.style
            .set_properties(
                subset=["Rekomendasi"],
                **{
                    "white-space": "pre-wrap",
                    "overflow-wrap": "anywhere",
                    "min-width": "360px",
                    "vertical-align": "top",
                    "padding": "10px 12px",
                },
            )
            .set_properties(
                **{
                    "vertical-align": "middle",
                    "padding": "10px 12px",
                }
            )
        )
        st.table(tabel_prediksi_style)

        # Grafik gabungan untuk seluruh hasil prediksi 7 hari.
        # Grafik dibuat dari tujuh baris prediksi aktual yang disusun oleh fungsi laporan.
        st.divider()
        st.subheader("Grafik Prediksi Jumlah Penumpang TransJakarta 7 Hari ke Depan")
        st.caption(
            "Grafik ini memperlihatkan estimasi jumlah penumpang yang dihasilkan "
            "model XGBoost untuk setiap tanggal selama tujuh hari setelah periode "
            "data historis. Nilai pada grafik merupakan hasil prediksi, bukan "
            "jumlah penumpang aktual yang telah tercatat."
        )

        grafik_prediksi_7_hari = tabel_prediksi_laporan.loc[
            :6, ["Tanggal", "XGBoost"]
        ].copy()
        grafik_prediksi_7_hari["XGBoost"] = pd.to_numeric(
            grafik_prediksi_7_hari["XGBoost"],
            errors="coerce",
        )
        grafik_prediksi_7_hari = grafik_prediksi_7_hari.dropna(
            subset=["XGBoost"]
        )

        if len(grafik_prediksi_7_hari) == 7:
            grafik_prediksi_7_hari["Tanggal"] = (
                grafik_prediksi_7_hari["Tanggal"].astype(str)
            )
            grafik_prediksi_7_hari["Label"] = grafik_prediksi_7_hari[
                "XGBoost"
            ].map(lambda nilai: f"{nilai:,.0f}".replace(",", "."))
            grafik_prediksi_7_hari["Keterangan"] = "Prediksi XGBoost"

            # Grafik native Altair: tidak dikirim sebagai file gambar seperti pyplot.
            garis_prediksi = alt.Chart(grafik_prediksi_7_hari).mark_line(
                point=alt.OverlayMarkDef(size=90),
                strokeWidth=3,
            ).encode(
                x=alt.X(
                    "Tanggal:N",
                    sort=None,
                    title="Tanggal Prediksi",
                    axis=alt.Axis(labelAngle=-30),
                ),
                y=alt.Y(
                    "XGBoost:Q",
                    title="Jumlah Penumpang",
                    axis=alt.Axis(format=",.0f"),
                ),
                color=alt.Color(
                    "Keterangan:N",
                    title="Keterangan",
                    scale=alt.Scale(range=["#3B82F6"]),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("Tanggal:N", title="Tanggal"),
                    alt.Tooltip("XGBoost:Q", title="Prediksi", format=",.0f"),
                ],
            )

            label_prediksi = alt.Chart(grafik_prediksi_7_hari).mark_text(
                dy=-14,
                fontSize=11,
                fontWeight="bold",
            ).encode(
                x=alt.X("Tanggal:N", sort=None),
                y=alt.Y("XGBoost:Q"),
                text=alt.Text("Label:N"),
            )

            grafik_final = (garis_prediksi + label_prediksi).properties(
                title=alt.TitleParams(
                    text="Prediksi Jumlah Penumpang TransJakarta Selama 7 Hari",
                    anchor="start",
                ),
                height=400,
            ).interactive()

            st.altair_chart(grafik_final, use_container_width=True)
            st.caption(
                "Keterangan: garis dan titik menunjukkan hasil prediksi model "
                "XGBoost; angka di atas setiap titik merupakan estimasi jumlah "
                "penumpang pada tanggal tersebut. Sumbu horizontal menunjukkan "
                "tanggal prediksi, sedangkan sumbu vertikal menunjukkan jumlah "
                "penumpang. Arah garis memperlihatkan perubahan estimasi dari "
                "hari ke hari."
            )
        else:
            st.warning(
                "Grafik belum dapat ditampilkan karena data prediksi "
                "tidak berjumlah tepat tujuh hari."
            )

        # Ruang tambahan setelah grafik sebelum tombol download.
        st.write("")
        st.write("")

        excel_laporan = buat_file_excel_laporan(
            tabel_tuning_laporan,
            tabel_prediksi_laporan,
        )
        st.download_button(
            label="Download Laporan Excel Tuning dan Prediksi 7 Hari",
            data=excel_laporan,
            file_name="15_laporan_tuning_prediksi.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_laporan_tuning_prediksi",
            use_container_width=True,
        )

        # Simpan laporan agar ikut masuk ke ZIP hasil training.
        FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
        with open(FOLDER_OUTPUT / "15_laporan_tuning_prediksi.xlsx", "wb") as file_excel:
            file_excel.write(excel_laporan)

    except (FileNotFoundError, ValueError, KeyError) as error:
        st.info(str(error))

    st.subheader("Download Hasil Training")

    if FOLDER_OUTPUT.exists():

        daftar_file = [
            file
            for file in FOLDER_OUTPUT.rglob("*")
            if file.is_file()
        ]

        if daftar_file:

            buffer_zip = io.BytesIO()

            with zipfile.ZipFile(
                buffer_zip,
                "w",
                zipfile.ZIP_DEFLATED
            ) as zip_file:

                for file in daftar_file:
                    zip_file.write(
                        file,
                        arcname=file.relative_to(FOLDER_OUTPUT)
                    )

            buffer_zip.seek(0)

            st.download_button(
                label="Download Folder Hasil Training",
                data=buffer_zip.getvalue(),
                file_name="hasil_xgboost.zip",
                mime="application/zip",
                use_container_width=True
            )

        else:
            st.info("Belum ada file hasil training.")

    else:
        st.info("Folder hasil training belum tersedia.")