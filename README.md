# Dashboard Mesin Pencari Fashion (Streamlit) - versi VS Code

## 1. Siapkan data (sekali saja)
1. Di Colab, jalankan notebook Tugas 3 sampai sel **bagian 24**, lalu unduh `streamlit_data.zip`.
2. Ekstrak zip itu. Salin isi folder `data/`, `index/`, dan `evaluation/` ke folder dengan nama sama di proyek ini
   (timpa file `LETAKKAN_DATA_DI_SINI.txt` tidak perlu, biarkan saja).

Struktur akhir:
```
fashion_search_app/
  app.py
  requirements.txt
  run.bat
  data/dataset_preprocessed.csv
  index/embeddings_chunks.npz
  evaluation/*.csv
```

## 2. Jalankan

**Cara cepat (Windows):** double-click `run.bat`. Pertama kali ia membuat `.venv`, memasang library, lalu membuka dashboard.

**Lewat VS Code:**
1. File > Open Folder > pilih `fashion_search_app`.
2. Buka terminal: Terminal > New Terminal. Pilih jenis **Command Prompt** (panah kecil di sebelah tombol +).
3. Ketik satu per satu:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Browser terbuka di http://localhost:8501. Hentikan dengan Ctrl+C di terminal.

Kali berikutnya cukup: `.venv\Scripts\activate` lalu `streamlit run app.py`.

## Syarat dan masalah umum
| Hal | Keterangan |
|---|---|
| Python | Versi 3.10 sampai 3.12 (centang "Add python.exe to PATH" saat install) |
| Internet | Diperlukan pertama kali untuk memasang library dan mengunduh model embedding (sekitar 470 MB) |
| `python` tidak dikenali | Python belum terpasang atau belum masuk PATH |
| `activate` ditolak di PowerShell | Pakai Command Prompt, atau jalankan `Set-ExecutionPolicy -Scope Process Bypass` lebih dulu |
| "Dataset tidak ditemukan" | `data/dataset_preprocessed.csv` belum ada di tempatnya |
| Start lambat | `index/embeddings_chunks.npz` tidak ada, atau dibuat dengan model berbeda |
| Memori kurang | Matikan toggle "Aktifkan Semantic & Hybrid" di sidebar (BM25 tetap jalan) |
