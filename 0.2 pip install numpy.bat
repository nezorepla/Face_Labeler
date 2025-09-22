

@echo off
 
call facenet_env\Scripts\activate.bat

python -m pip install --upgrade pip setuptools wheel


pip uninstall -y numpy
 
pip install numpy==1.26.4


pause
