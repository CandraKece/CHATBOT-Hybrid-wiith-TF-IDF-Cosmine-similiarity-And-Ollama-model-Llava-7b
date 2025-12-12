# src/lockmap.py (FIXED — match exact only)

KEYWORD_MAP = {
    "ia": "Program Studi Rekayasa Instrumentasi dan Automasi (IA) di ITERA: kunjungi https://ia.itera.ac.id/ untuk profil lengkap.",
    "ria": "RIA = Rekayasa Instrumentasi dan Automasi. Prodi fokus pada sensor, kontrol, dan otomasi industri.",
    "rekinsa": "Rekinsa adalah singkatan Rekayasa Instrumentasi dan Automasi (IA).",
    "automasi": "Automasi: topik utama prodi mencakup PLC, SCADA, kontrol PID, dan integrasi sistem."
}

def check_keyword_lock(query: str):
    if not query:
        return None
    q = query.strip().lower()

    # Hanya cocokkan EXACT
    # Bukan karena kata muncul di tengah kalimat
    if q in KEYWORD_MAP:
        return KEYWORD_MAP[q]

    # Tidak ada match → lanjut ke model
    return None
