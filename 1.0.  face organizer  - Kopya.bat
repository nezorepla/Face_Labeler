

@echo off
 
call facenet_env\Scripts\activate.bat

python "C:\Users\alper\Documents\facenet\face_organizer.py" --root "C:\Users\alper\Documents\resler" --out output_dir\ --threshold 0.6


pause
