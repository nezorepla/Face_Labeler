

@echo off
 
call facenet_env\Scripts\activate.bat

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
 


pip install facenet-pytorch
pip install tqdm





pause
