# MedScan AI

## Intelligent Medicine Label Recognition and Prescription Reminder Assistant

MedScan AI is a B.Tech 2nd-year IT academic project that combines OpenCV, Tesseract OCR, Streamlit, and SQLite. It reads printable text from uploaded medicine labels, allows manual correction, checks readable printed expiry dates, provides limited educational reference information, and organizes user-entered prescription schedules.

The project does not use a trained machine-learning model, diagnose diseases, recommend medicine, independently prescribe dosage, or determine that a medicine is safe.

## Problem Statement

Students and patients may find printed medicine-label information difficult to read or manually organize. This project provides a local, transparent workflow for OCR text extraction, manual verification, expiry-date review, prescription record entry, and reminder display.

## Objectives

- Improve access to readable printed medicine-label text.
- Separate OCR output from curated reference information.
- Allow manual correction of uncertain OCR results.
- Compare readable printed expiry dates with the current date.
- Store existing prescription details exactly as entered.
- Provide a simple reminder and status interface.
- Keep all core features local and free to use.

## Technologies Used

- Python
- OpenCV
- Tesseract OCR LSTM
- Pytesseract
- Pandas
- Streamlit
- SQLite
- Regular expressions
- Matplotlib
- Google Colab
- Git and GitHub

## System Requirements

- Windows 10/11 or a compatible environment
- Python 3.10 or later
- Tesseract OCR 5.0 or later
- Internet connection only for package installation and Colab
- Camera access is optional

## Project Folder Structure

```text
MedScan-AI/
|-- app.py
|-- ocr_utils.py
|-- medicine_database.py
|-- reminder_utils.py
|-- database.py
|-- MediScan_AI.ipynb
|-- requirements.txt
|-- README.md
|-- .gitignore
`-- sample_images/
    |-- demo_label_01.png
    `-- demo_label_02.png
```

The formatted viva documentation PDF is saved separately at
`C:\Users\Lenovo\OneDrive\Desktop\MedScan_AI_Viva_Documentation.pdf`.

## Installation

Open a terminal in the project folder.

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install Tesseract OCR on Windows. The project checks these common locations and the system
`PATH`; it also verifies the engine version and English trained data:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
C:\Program Files (x86)\Tesseract-OCR\tesseract.exe
```

You can install it with winget:

```powershell
winget install --id UB-Mannheim.TesseractOCR --exact
```

## Run the Streamlit Application

```powershell
python -m streamlit run app.py --server.port 8513
```

Open `http://localhost:8513`.

## Google Colab Notebook

1. Open `MediScan_AI.ipynb` in Google Colab.
2. Run the cells from top to bottom.
3. Upload a JPG, JPEG, or PNG medicine image when prompted.
4. Review the OCR text and manually correct uncertain values.
5. The notebook includes a generated demonstration image if no upload is selected.

The notebook demonstrates the processing workflow. It does not run the Streamlit interface inside Colab.

## Features

- Responsive blue-and-teal medical dashboard with quick navigation cards
- Medicine image upload and camera capture
- Two fictional, clearly labelled demo medicine images for OCR testing
- Resizing, OCR-based orientation correction, deskewing, grayscale, CLAHE contrast enhancement,
  denoising, and adaptive/Otsu threshold preprocessing
- Full-frame and side-trimmed OCR attempts with several Tesseract page-segmentation modes,
  ranked by recognized-word confidence and merged to retain label details near the edges
- Tesseract installation diagnostics, including executable, version, PATH, and language data
- Tesseract OCR text extraction
- Label field extraction
- Manual correction
- Limited exact-match educational database
- Printed expiry-date detection and status
- SQLite prescription records
- Morning, afternoon, evening, and night groups
- Taken and Skipped reminder status
- Scan and prescription history
- CSV exports

## Screenshots

Add screenshots of the following after running the application locally:

1. Home Dashboard
2. Upload and Scan Medicine
3. Medicine Information
4. Expiry Checker
5. Prescription Organizer
6. Reminder Schedule
7. Scan History

Store screenshots in `docs/screenshots/` and insert them here.

The demo images in `sample_images/` are synthetic OCR fixtures, not real products.
The viva PDF is generated separately on the Desktop and is not stored in this project folder.

## Working Methodology

1. The uploaded image is converted to a numeric OpenCV image array.
2. OpenCV resizes and enhances the image, tests likely orientations using OCR confidence,
   deskews text, and creates full-frame, side-trimmed, denoised, and thresholded variants.
3. Tesseract OCR tests suitable page-segmentation modes; the strongest results are combined
   without discarding readable information found near label edges.
4. Regular expressions identify supported label labels and date patterns.
5. The user manually verifies or corrects uncertain values.
6. A small curated database is searched only for exact, conservative matches.
7. SQLite stores prescription text, schedule status, and scan metadata.
8. The interface groups schedule times but never changes medical instructions.

## OCR, Image Processing, NLP, and Machine Learning

- **Image processing:** OpenCV changes and enhances pixels.
- **OCR:** Tesseract recognizes printed characters in processed images.
- **Regular expressions:** Python patterns extract fields and dates from OCR text.
- **NLP:** This project uses limited text cleanup and pattern matching, not a trained language model.
- **Machine learning:** The project is not ML-based unless a future model is trained and documented.

## Limitations

- OCR accuracy depends on lighting, blur, angle, print quality, and label format.
- OCR cannot prove medicine identity.
- The curated database contains limited educational records.
- A future printed expiry date does not prove a medicine is safe.
- Camera behavior depends on browser and device permissions.
- Reminders are local schedule records, not guaranteed push notifications.
- This project is not a medical device.

## Future Scope

- Larger community-reviewed educational database
- Better OCR region and document detection
- Barcode/QR verification
- Multilingual OCR
- User review and correction feedback
- Secure local notifications
- Unit tests and automated interface tests

## Conclusion

MedScan AI demonstrates a beginner-friendly workflow for local OCR, educational medicine-label information, expiry review, and prescription schedule organization. Manual verification and qualified professional guidance remain essential.
