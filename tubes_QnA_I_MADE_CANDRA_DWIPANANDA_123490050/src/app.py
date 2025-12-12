import os
import traceback
import re
import base64
from flask import Flask, request, jsonify, render_template, send_from_directory
from semantic_model import SemanticQAModelV4
import requests

# === Path Dataset ===
DATA_PATH = os.path.join(os.path.dirname(__file__), "dataset_qna.csv")

# === Folder file download ===
FILES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "files"))

app = Flask(__name__, template_folder="templates", static_folder="templates")

# === OLLAMA URL ===
OLLAMA_URL = "http://localhost:11434/api/generate"

# === Mapping keyword permintaan file → file yang akan dikirim ===
FILE_MAP = {
    "template persetujuan penguji ta": "1.-Form-Persetujuan-Penguji-TA.docx",
    "template pengajuan seminar proposal": "2.-Form-Pengajuan-Jadwal-Seminar-Proposal-1.docx",
    "template daftar hadir peserta seminar proposal": "3.-Daftar-Hadir-Peserta-Seminar-Proposal.docx",
    "template rubrik penilaian seminar proposal": "4.-Rubrik-Penilaian-Seminar-Proposal.docx",
    "template rekapitulasi penilaian seminar proposal": "5.-Rekapitulasi-Penilaian-Seminar-Proposal.docx",
    "template berita acara seminar proposal": "6.-Berita-Acara-Seminar-Proposal-3.docx",
    "template pengajuan jadwal seminar hasil": "1.-Form-Pengajuan-Jadwal-Seminar-Hasil.docx",
    "template daftar hadir peserta seminar hasil": "2.-Daftar-Hadir-Peserta-Seminar-Hasil.docx",
    "template rubrik penilaian seminar hasil": "3.-Rubrik-Penilaian-Seminar-Hasil.docx",
    "template rekapitulasi penilaian seminar hasil": "4.-Rekapitulasi-Penilaian-Seminar-Hasil.docx",
    "template berita acara seminar hasil": "5.-Berita-Acara-Seminar-Hasil.docx",
    "template laporan praktikum": "Format-Laporan-Praktikum.docx",
    "template rangkuman SG(stadium generale)": "Format-Rangkuman-SG_IA.docx",
}

# ============================================================
# LOAD SEMANTIC MODEL
# ============================================================
model = None
try:
    model = SemanticQAModelV4(DATA_PATH)
    print("[OK] Model berhasil dimuat.")
except Exception as e:
    print("[ERROR] Gagal memuat model:", e)
    traceback.print_exc()
    model = None


# ============================================================
# ROUTE HALAMAN UTAMA
# ============================================================
@app.route("/")
def index():
    return render_template("index.html")


# ============================================================
# ROUTE DOWNLOAD FILE
# ============================================================
@app.route("/download/<path:filename>")
def download_file(filename):
    return send_from_directory(FILES_DIR, filename, as_attachment=True)


# ============================================================
# CEK PERMINTAAN FILE
# ============================================================
def check_file_request(user_msg: str):
    text = user_msg.lower()
    candidate_scores = []

    for key, filename in FILE_MAP.items():
        score = 0
        for word in key.split():
            if word in text:
                score += 1

        if score > 0:
            candidate_scores.append((score, filename))

    if candidate_scores:
        candidate_scores.sort(reverse=True)
        return candidate_scores[0][1]

    return None


# ============================================================
# ROUTE TANYA JAWAB (QnA)
# ============================================================
@app.route("/ask", methods=["POST"])
def ask():
    try:
        if not request.is_json:
            return jsonify({"error": "Bad request: expected JSON"}), 400

        data = request.get_json()
        msg = data.get("message", "").strip()

        if not msg:
            return jsonify({"error": "Empty message"}), 400

        msg_lower = msg.lower()

        # 1️⃣ Semester
        semester_match = re.search(r"semester\s*(\d+)", msg_lower)
        if semester_match:
            sem_num = semester_match.group(1)
            response = model.answer(f"Semester {sem_num}")
            return jsonify({"reply": response.get("answer", "Data semester tidak ditemukan."), "score": 1.0})

        # 2️⃣ Semua Mata Kuliah
        if "semua mata kuliah" in msg_lower or "daftar mata kuliah" in msg_lower:
            response = model.answer("semua mata kuliah rekayasa instrumentasi dan automasi")
            return jsonify({"reply": response.get("answer", "Data mata kuliah tidak tersedia."), "score": 1.0})

        # 3️⃣ Cek File Template
        file_match = check_file_request(msg)

        if not file_match:
            semantic_guess = model.answer("file " + msg)
            guessed_text = semantic_guess.get("answer", "").lower()

            for key, filename in FILE_MAP.items():
                if key.split()[0] in guessed_text:
                    file_match = filename
                    break

        if file_match:
            return jsonify({
                "reply": "Silakan download file berikut:",
                "download_url": f"/download/{file_match}",
                "filename": file_match
            })

        # 4️⃣ Semantic Model Q&A
        if model is None:
            return jsonify({"error": "Model tidak dimuat"}), 500

        response = model.answer(msg)
        return jsonify({
            "reply": response.get("answer", "Tidak ada jawaban."),
            "score": response.get("score", 0)
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": "Internal server error", "detail": str(e)}), 500


# ============================================================
# ANALISA GAMBAR MENGGUNAKAN OLLAMA (llama3.2-vision)
# ============================================================
@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        img = request.files["file"]
        img_bytes = img.read()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        prompt = request.form.get("prompt", "Jelaskan isi gambar ini secara lengkap dan detail.")

        payload = {
            "model": "llava:7b",
            "prompt": prompt,
            "images": [img_b64],
            "stream": False
        }

        res = requests.post("http://localhost:11434/api/generate", json=payload)

        if res.status_code != 200:
            return jsonify({"error": "Model error", "detail": res.text}), 500

        data = res.json()
        reply = data.get("response", "Tidak ada respon dari model.")

        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"error": "Internal error", "detail": str(e)}), 500



# ============================================================
# HEALTH CHECK
# ============================================================
@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "model_loaded": model is not None,
        "files_dir": os.path.exists(FILES_DIR)
    })


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
