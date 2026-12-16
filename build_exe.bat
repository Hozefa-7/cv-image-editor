@echo off
REM Builds dist\CV_Image_Editor.exe (single file, no console window)
cd /d "%~dp0"
python -m pip install --upgrade opencv-python numpy pyinstaller
python -m PyInstaller --noconfirm --clean --onefile --windowed --name CV_Image_Editor --distpath . ^
  --exclude-module PIL --exclude-module matplotlib --exclude-module IPython ^
  app.py
echo.
echo Done: CV_Image_Editor.exe
pause
