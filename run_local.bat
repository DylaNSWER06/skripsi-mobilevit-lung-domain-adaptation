@echo off
cd /d "%~dp0"
echo Menjalankan Aplikasi Prototipe Streamlit MobileViT-XS (E1-E8)...
echo Jangan tutup jendela CMD ini selama aplikasi digunakan. Jika browser tidak terbuka otomatis, buka Local URL yang tampil di bawah.
python -m streamlit run app.py --server.headless false
pause
