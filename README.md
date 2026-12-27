Sistem Bantuan Pasca-Bencana Banjir Berbasis Machine Learning

Deskripsi

Program ini adalah aplikasi web untuk membantu petugas kebencanaan melakukan kaji cepat setelah banjir. Petugas memasukkan kondisi lapangan satu wilayah, lalu program menaksir tingkat risiko banjirnya dan menyarankan paket bantuan berdasarkan kasus historis yang paling mirip.
Aplikasi dibuat dengan Python dan Streamlit, tersedia dalam bahasa Indonesia dan Inggris, dan berstatus prototipe.

Cara kerja
1. Taksiran risiko. Delapan parameter lapangan dipetakan ke nilai numerik (Ringan = 2, Sedang = 5, Tinggi = 8) lalu diberikan ke model Ridge Regression. Hasilnya skor risiko 0 sampai 100% dengan label:
    - di bawah 40% untuk Risiko Rendah
    - 40% sampai di bawah 60% untuk Risiko Sedang (Siaga)
    - 60% ke atas untuk Risiko Tinggi (Awas)
2. Pencarian kasus serupa (CBR, Retrieve). Skor risiko dan kepadatan penduduk (dinormalisasi) wilayah dibandingkan dengan basis kasus historis memakai jarak berbobot
3. Rekomendasi (Reuse). Jika kemiripan kasus terdekat minimal 50%, paket bantuan kasus itu ditampilkan. Jika kurang, program tidak memberi rekomendasi otomatis dan menyarankan keputusan manual petugas.

Menjalankan

Membutuhkan Python 3.11 atau yang kompatibel.

bash
pip install -r requirements.txt
streamlit run app.py

*Catatan: flood_model.pkl dibuat dengan scikit-learn 1.6.1, sedangkan requirements.txt menetapkan 1.8.0. Versi yang berbeda dapat memunculkan peringatan saat model dimuat. Jika hasil tampak janggal, latih ulang model dengan versi yang terpasang.

Sumber data

Dataset pelatihan model: Flood Prediction dari Kaggle. Basis kasus dan tabel kerentanan disusun untuk wilayah studi.
