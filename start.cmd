@echo off
chcp 65001 > nul
echo Starting 10_ContradictoryWatson_NLP on port 8510...
cd /d "C:\Users\Yusuf\Veri Bilimi Projeleri\Homework\KagglePro_v2\10_ContradictoryWatson_NLP"
streamlit run streamlit_app.py --server.port=8510 --server.headless false
pause
