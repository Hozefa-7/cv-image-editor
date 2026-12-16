# CV Image Editor

A desktop photo, webcam and video editor I built with OpenCV and Tkinter during my Computer Vision course at FAST-NUCES. Every lab topic we covered (geometry, noise, morphology, thresholding, contours) ended up as a section in the app, so I could play with each idea on a live camera instead of a single test image.

![Editor window](docs/ui.png)

## What it can do

- Open an image or a video, or use the webcam live
- 26 one-click presets such as Pencil Sketch, Cartoon, Thermal and Neon Edges. A preset only moves the sliders, so you can keep adjusting after it
- Adjust brightness, contrast, gamma, HSV, histogram equalisation and CLAHE
- Add noise (salt and pepper, Gaussian) and remove it with mean, Gaussian, median or bilateral filters
- Resize, rotate, flip, crop and fix perspective by clicking 4 corners
- Threshold (binary, Otsu, adaptive), morphology (erode, dilate, open, close, top hat and more), contours, object counting and watershed
- Motion detection on camera or video
- Record video, take snapshots, batch process a whole folder, save and load settings
- Undo and redo, a before/after compare view and a live histogram

![Presets](docs/presets.jpg)

## How it works

All the image processing is in `cv_ops.py` and uses only OpenCV and NumPy. The pipeline never edits the photo in place. It starts from the original every time and runs each setting in order, so sliders can move freely in real time.

The preview is a smaller copy of the image. Kernel sizes and other pixel values are set on the preview and scaled up when you export, so the full-size result looks the same as what you saw.

The UI is in `app.py`. The camera runs in its own thread, and frames go to Tkinter through `cv2.imencode`, so the app doesn't need Pillow.

## Run it

```
pip install -r requirements.txt
python app.py
```

You can also pass an image path: `python app.py photo.jpg`

To build a single Windows .exe, run `build_exe.bat` (needs PyInstaller).

## Shortcuts

| Key | Action |
|---|---|
| Ctrl+O | Open image |
| Ctrl+S | Export image |
| Ctrl+Z / Ctrl+Y | Undo / redo |
| Ctrl+R | Reset all settings |
| Enter | Apply edits |
| F11 | Full screen |

Made by Mohammad Hozefa, BS Artificial Intelligence, FAST-NUCES Peshawar.
