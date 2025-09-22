

@echo off
 
call facenet_env\Scripts\activate.bat

python "C:\Users\alper\Documents\facenet\insightface_organizer.py" --root "C:\Users\alper\Documents\resler" --out output_dir_2\ --threshold 0.6


pause
