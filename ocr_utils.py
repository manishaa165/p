import logging
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytesseract


LOGGER = logging.getLogger(__name__)
TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]
TESSERACT_TIMEOUT_SECONDS = 30


class OCRError(RuntimeError):
    """An OCR failure with a concise user message and technical details."""

    def __init__(self, user_message, diagnostics):
        super().__init__(user_message)
        self.user_message = user_message
        self.diagnostics = diagnostics


class OCRNoTextError(OCRError):
    pass


class UnsupportedImageFormatError(OCRError):
    pass


class TesseractConfigurationError(OCRError):
    pass


def validate_image_format(filename):
    extension = Path(filename).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png"}:
        raise UnsupportedImageFormatError(
            "Please upload a JPG, JPEG or PNG image.",
            f"Unsupported file: {filename!r}\n"
            "Supported extensions: .jpg, .jpeg, .png",
        )


def _configure_child_environment(executable):
    executable_dir = str(Path(executable).resolve().parent)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if not any(os.path.normcase(entry) == os.path.normcase(executable_dir) for entry in path_entries):
        os.environ["PATH"] = os.pathsep.join(
            [executable_dir] + [entry for entry in path_entries if entry]
        )

    tessdata_dir = Path(executable_dir) / "tessdata"
    if (tessdata_dir / "eng.traineddata").is_file():
        configured_tessdata = os.environ.get("TESSDATA_PREFIX")
        if not configured_tessdata or not Path(configured_tessdata).is_dir():
            os.environ["TESSDATA_PREFIX"] = str(tessdata_dir)


def configure_tesseract():
    """Find Tesseract and configure Pytesseract and the child-process PATH."""
    override = os.environ.get("TESSERACT_CMD", "").strip()
    if override:
        override_path = shutil.which(override) if not Path(override).is_file() else override
        if not override_path or not Path(override_path).is_file():
            raise TesseractConfigurationError(
                "Tesseract OCR is not configured correctly. Please verify its installation.",
                f"TESSERACT_CMD points to a missing executable: {override!r}\n"
                f"PATH: {os.environ.get('PATH', '')}",
            )
        candidates = [override_path]
    else:
        candidates = list(TESSERACT_CANDIDATES)
        path_executable = shutil.which("tesseract")
        if path_executable:
            candidates.append(path_executable)

    for candidate in candidates:
        executable = Path(candidate)
        if executable.is_file():
            resolved_path = str(executable.resolve())
            pytesseract.pytesseract.tesseract_cmd = resolved_path
            _configure_child_environment(resolved_path)
            LOGGER.debug("Using Tesseract executable at %s", resolved_path)
            return resolved_path

    searched = "\n".join(str(Path(path)) for path in candidates)
    diagnostics = (
        "Tesseract executable was not found.\n"
        f"Candidates checked:\n{searched or '(none)'}\n"
        f"PATH lookup: {shutil.which('tesseract')!r}\n"
        f"TESSERACT_CMD: {override!r}\n"
        f"PATH: {os.environ.get('PATH', '')}"
    )
    raise TesseractConfigurationError(
        "Tesseract OCR is not configured correctly. Please verify its installation.",
        diagnostics,
    )


def check_tesseract():
    """Check that the configured engine starts and has English OCR data."""
    executable = configure_tesseract()
    environment = os.environ.copy()
    commands = [
        ([executable, "--version"], "version check"),
        ([executable, "--list-langs"], "language-data check"),
    ]
    results = []
    for command, label in commands:
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                env=environment,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            LOGGER.exception("Tesseract %s failed to start", label)
            raise TesseractConfigurationError(
                "Tesseract OCR is not configured correctly. Please verify its installation.",
                f"Executable: {executable}\n"
                f"Check: {label}\n"
                f"Exception: {type(error).__name__}: {error}\n"
                f"PATH: {environment.get('PATH', '')}\n"
                f"TESSDATA_PREFIX: {environment.get('TESSDATA_PREFIX', '(not set)')}",
            ) from error

        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            LOGGER.error("Tesseract %s returned %s: %s", label, result.returncode, output.strip())
            raise TesseractConfigurationError(
                "Tesseract OCR is not configured correctly. Please verify its installation.",
                f"Executable: {executable}\n"
                f"Check: {label}\n"
                f"Return code: {result.returncode} ({_format_windows_status(result.returncode)})\n"
                f"Output: {output.strip() or '(no output)'}\n"
                f"PATH: {environment.get('PATH', '')}\n"
                f"TESSDATA_PREFIX: {environment.get('TESSDATA_PREFIX', '(not set)')}",
            )
        results.append(output.strip())

    language_output = results[1]
    languages = [line.strip() for line in language_output.splitlines()[1:] if line.strip()]
    if "eng" not in languages:
        LOGGER.error("Tesseract English trained data is missing: %s", language_output)
        raise TesseractConfigurationError(
            "Tesseract OCR is not configured correctly. Please verify its installation.",
            f"Executable: {executable}\n"
            "The Tesseract process started, but the English 'eng' trained-data file "
            f"was not listed.\nLanguage output: {language_output}",
        )
    return executable, results[0].splitlines()[0]


def _format_windows_status(status_code):
    try:
        numeric_code = int(status_code)
    except (TypeError, ValueError):
        return "not a Windows status code"
    if numeric_code == 0xC0000142:
        return "0xC0000142 (Windows DLL initialization failure)"
    if numeric_code > 0x7FFFFFFF:
        return f"0x{numeric_code:08X}"
    return str(numeric_code)


def _is_windows_dll_failure(status_code):
    try:
        return int(status_code) == 0xC0000142
    except (TypeError, ValueError):
        return False


def _to_gray(image):
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("No readable image was provided.")
    if image.ndim == 2:
        return image.copy()
    if image.ndim != 3:
        raise ValueError("The image must have two or three dimensions.")
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("The image must have one, three, or four color channels.")


def _resize_for_ocr(gray):
    height, width = gray.shape
    longest_side = max(height, width)
    if longest_side > 2400:
        scale = 2400 / longest_side
    elif longest_side < 1200:
        scale = min(2.5, 1200 / longest_side)
    else:
        scale = 1.0
    if scale == 1.0:
        return gray.copy()
    return cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )


def _deskew(gray):
    """Correct small rotations using long near-horizontal label/text edges."""
    height, width = gray.shape
    binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    lines = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 180,
        threshold=max(40, width // 24),
        minLineLength=max(60, width // 5),
        maxLineGap=max(15, width // 50),
    )
    if lines is None:
        return gray, 0.0

    angles = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if -15 <= angle <= 15:
            angles.append(float(angle))
    if not angles:
        return gray, 0.0

    skew_angle = float(np.median(angles))
    if abs(skew_angle) < 0.5:
        return gray, skew_angle

    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, skew_angle, 1.0)
    cos_angle = abs(matrix[0, 0])
    sin_angle = abs(matrix[0, 1])
    new_width = int(height * sin_angle + width * cos_angle)
    new_height = int(height * cos_angle + width * sin_angle)
    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]
    rotated = cv2.warpAffine(
        gray,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return rotated, skew_angle


def _orientation_correct(image):
    """Choose the orientation that yields the most confident readable text."""
    rotation_flags = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    candidates = [(0, image.copy())] + [
        (rotation, cv2.rotate(image, flag))
        for rotation, flag in rotation_flags.items()
    ]
    scored_candidates = []
    for rotation, candidate in candidates:
        data = pytesseract.image_to_data(
            candidate,
            lang="eng",
            config="--oem 3 --psm 6",
            output_type=pytesseract.Output.DICT,
            timeout=TESSERACT_TIMEOUT_SECONDS,
        )
        text, score, confidence, word_count = _text_and_score(data)
        LOGGER.debug(
            "Orientation candidate %d degrees: words=%d confidence=%.1f score=%.1f",
            rotation,
            word_count,
            confidence,
            score,
        )
        scored_candidates.append((score, rotation, candidate))

    _, rotation, oriented = max(scored_candidates, key=lambda candidate: candidate[0])
    return oriented, rotation


def _preprocessing_variants(image):
    gray = _resize_for_ocr(_to_gray(image))
    oriented, orientation = _orientation_correct(gray)
    deskewed, skew_angle = _deskew(oriented)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(deskewed)
    denoised = cv2.fastNlMeansDenoising(enhanced, h=8)
    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9,
    )
    otsu = cv2.threshold(
        denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]
    crop_variants = []
    for crop_ratio in (0.08, 0.15):
        margin = round(deskewed.shape[1] * crop_ratio)
        if margin and deskewed.shape[1] - margin * 2 >= 400:
            crop_variants.append(
                (f"Side trim {crop_ratio:.0%}", deskewed[:, margin:-margin])
            )

    diagnostics = (
        f"Selected orientation correction: {orientation} degrees\n"
        f"Estimated deskew angle: {skew_angle:.2f} degrees\n"
        f"Processed dimensions: {deskewed.shape[1]}x{deskewed.shape[0]}"
    )
    variants = [
        ("Grayscale", deskewed),
        ("CLAHE grayscale", enhanced),
        ("Denoised CLAHE", denoised),
        ("Adaptive threshold", adaptive),
        ("Otsu threshold", otsu),
    ] + crop_variants
    return variants, diagnostics


def preprocess_image(image):
    """Return the default enhanced image as BGR for existing display callers."""
    variants, _ = _preprocessing_variants(image)
    return cv2.cvtColor(variants[2][1], cv2.COLOR_GRAY2BGR)


def _text_and_score(ocr_data):
    grouped_words = {}
    confidences = []
    for index, word in enumerate(ocr_data["text"]):
        word = word.strip()
        if not word:
            continue
        try:
            confidence = float(ocr_data["conf"][index])
        except (TypeError, ValueError):
            confidence = -1
        if confidence >= 0:
            confidences.append(confidence)
        key = (
            ocr_data["block_num"][index],
            ocr_data["par_num"][index],
            ocr_data["line_num"][index],
        )
        grouped_words.setdefault(key, []).append(word)

    text = "\n".join(" ".join(words) for words in grouped_words.values()).strip()
    word_count = sum(len(words) for words in grouped_words.values())
    mean_confidence = float(np.mean(confidences)) if confidences else 0.0
    label_terms = set(
        re.findall(
            r"\b(?:tablet|capsule|mg|mcg|µg|ml|iu|batch|expiry|exp|"
            r"manufacturer|manufactured|mfd|mfg|dosage|dose|warning|"
            r"caution|contains|ingredient|ibuprofen|paracetamol)\b",
            text,
            flags=re.IGNORECASE,
        )
    )
    strengths = re.findall(
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|ml|iu)\b",
        text,
        flags=re.IGNORECASE,
    )
    score = (
        mean_confidence * 0.8
        + min(word_count, 100) * 0.35
        + min(len(label_terms), 10) * 1.5
        + min(len(strengths), 4) * 2
    )
    return text, score, mean_confidence, word_count


def _merge_ocr_text(primary_text, supplemental_text):
    merged_lines = []
    seen_lines = set()
    for line in (primary_text + "\n" + supplemental_text).splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        normalized = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
        if cleaned and normalized and normalized not in seen_lines:
            merged_lines.append(cleaned)
            seen_lines.add(normalized)
    return "\n".join(merged_lines)


def _ocr_failure_details(error, executable, variant_name, prior_errors):
    status = error.args[0] if error.args else "unknown"
    detail = (
        f"Tesseract executable: {executable}\n"
        f"Preprocessing attempt: {variant_name}\n"
        f"Exit status: {status} ({_format_windows_status(status)})\n"
        f"Engine output: {error.args[1] if len(error.args) > 1 else '(no output)'}"
    )
    if prior_errors:
        detail += "\nEarlier attempt errors:\n" + "\n".join(prior_errors)
    if _is_windows_dll_failure(status):
        detail += (
            "\nWindows reports DLL initialization failure. The direct executable/path "
            "and dependent runtime libraries should be checked or Tesseract reinstalled."
        )
    return detail


def run_ocr(image):
    """Run multi-pass, confidence-ranked OCR and return text and its processed image."""
    if image is None:
        raise ValueError("No image was provided.")

    executable, version = check_tesseract()
    try:
        variants, preprocessing_details = _preprocessing_variants(image)
    except pytesseract.TesseractNotFoundError as error:
        LOGGER.exception("Tesseract executable could not be found during orientation detection")
        raise TesseractConfigurationError(
            "Tesseract OCR is not configured correctly. Please verify its installation.",
            f"Executable: {executable}\n"
            f"PATH: {os.environ.get('PATH', '')}\n"
            f"Exception: {type(error).__name__}: {error}",
        ) from error
    except pytesseract.TesseractError as error:
        status = error.args[0] if error.args else "unknown"
        LOGGER.exception("Tesseract failed during orientation detection")
        raise OCRError(
            "The OCR engine encountered an internal error. Please check the installation and try again.",
            f"Executable: {executable}\n"
            f"Orientation detection exit status: {status} ({_format_windows_status(status)})\n"
            f"Engine output: {error.args[1] if len(error.args) > 1 else '(no output)'}\n"
            f"PATH: {os.environ.get('PATH', '')}",
        ) from error
    except (ValueError, cv2.error, OSError, subprocess.TimeoutExpired) as error:
        LOGGER.exception("Image preprocessing failed")
        raise OCRError(
            "The OCR engine encountered an internal error. Please check the installation and try again.",
            f"Image preprocessing or orientation detection failed: "
            f"{type(error).__name__}: {error}\n"
            f"Executable: {executable}\n"
            f"PATH: {os.environ.get('PATH', '')}",
        ) from error

    results = []
    attempt_errors = []
    for variant_name, processed in variants:
        page_modes = (
            (3, 11)
            if variant_name in {"Grayscale", "CLAHE grayscale"}
            or variant_name.startswith("Side trim")
            else (6,)
        )
        for page_segmentation_mode in page_modes:
            attempt_name = f"{variant_name} (PSM {page_segmentation_mode})"
            try:
                data = pytesseract.image_to_data(
                    processed,
                    lang="eng",
                    config=f"--oem 3 --psm {page_segmentation_mode}",
                    output_type=pytesseract.Output.DICT,
                    timeout=TESSERACT_TIMEOUT_SECONDS,
                )
                text, score, confidence, word_count = _text_and_score(data)
                LOGGER.debug(
                    "OCR attempt %s: words=%d confidence=%.1f score=%.1f",
                    attempt_name,
                    word_count,
                    confidence,
                    score,
                )
                results.append(
                    (
                        score,
                        text,
                        processed,
                        variant_name,
                        page_segmentation_mode,
                        confidence,
                        word_count,
                    )
                )
            except pytesseract.TesseractNotFoundError as error:
                LOGGER.exception("Pytesseract could not start the configured Tesseract executable")
                raise TesseractConfigurationError(
                    "Tesseract OCR is not configured correctly. Please verify its installation.",
                    f"Configured executable: {executable}\n"
                    f"PATH: {os.environ.get('PATH', '')}\n"
                    f"Exception: {type(error).__name__}: {error}",
                ) from error
            except pytesseract.TesseractError as error:
                status = error.args[0] if error.args else "unknown"
                details = _ocr_failure_details(
                    error,
                    executable,
                    attempt_name,
                    attempt_errors,
                )
                if _is_windows_dll_failure(status):
                    LOGGER.exception("Tesseract failed during OCR with Windows DLL initialization status")
                    raise OCRError(
                        "The OCR engine encountered an internal error. Please check the installation and try again.",
                        details,
                    ) from error
                LOGGER.warning("Tesseract OCR attempt failed: %s", details)
                attempt_errors.append(details)
            except subprocess.TimeoutExpired as error:
                LOGGER.exception("Tesseract OCR timed out on preprocessing attempt %s", attempt_name)
                attempt_errors.append(
                    f"{attempt_name}: timed out after {TESSERACT_TIMEOUT_SECONDS} seconds"
                )
            except OSError as error:
                LOGGER.exception("Tesseract process could not be initialized")
                raise OCRError(
                    "The OCR engine encountered an internal error. Please check the installation and try again.",
                    f"Tesseract executable: {executable}\n"
                    f"Preprocessing attempt: {attempt_name}\n"
                    f"Operating-system error: {type(error).__name__}: {error}\n"
                    f"PATH: {os.environ.get('PATH', '')}\n"
                    f"TESSDATA_PREFIX: {os.environ.get('TESSDATA_PREFIX', '(not set)')}",
                ) from error

    if not results:
        LOGGER.error("All Tesseract preprocessing attempts failed: %s", attempt_errors)
        raise OCRError(
            "The OCR engine encountered an internal error. Please check the installation and try again.",
            f"Tesseract version: {version}\n"
            f"Executable: {executable}\n"
            f"{preprocessing_details}\n"
            + "\n".join(attempt_errors),
        )

    best = max(results, key=lambda result: result[0])
    _, text, processed, variant_name, page_segmentation_mode, confidence, word_count = best
    full_frame_results = [
        result for result in results if not result[3].startswith("Side trim")
    ]
    cropped_results = [
        result for result in results if result[3].startswith("Side trim")
    ]
    if full_frame_results and cropped_results:
        best_full_frame = max(full_frame_results, key=lambda result: result[0])
        best_cropped = max(cropped_results, key=lambda result: result[0])
        text = _merge_ocr_text(best_full_frame[1], best_cropped[1])
    LOGGER.info(
        "OCR completed with %d words (confidence %.1f) using %s (PSM %d)",
        word_count,
        confidence,
        variant_name,
        page_segmentation_mode,
    )
    readable_words = re.findall(r"\b[A-Za-z0-9]{2,}\b", text)
    if not text or not readable_words:
        gray = _to_gray(image)
        contrast = float(np.std(gray))
        if contrast < 12 or (text and not readable_words):
            message = "Text is not clearly visible. Please upload a sharper, well-lit image."
        else:
            message = "No readable text found. Please try another image."
        raise OCRNoTextError(
            message,
            f"Tesseract version: {version}\n"
            f"Executable: {executable}\n"
            f"Best attempt: {variant_name} (PSM {page_segmentation_mode})\n"
            f"Best confidence: {confidence:.1f}\n"
            f"Readable word count: {len(readable_words)}\n"
            f"Image grayscale standard deviation: {contrast:.2f}\n"
            f"{preprocessing_details}\n"
            f"Attempt errors: {attempt_errors or '(none)'}",
        )

    return text, cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)


def extract_expiry_date(text):
    """Find a likely printed expiry date and return (date_text, date_object)."""
    patterns = [
        r"\b(?:EXP|EXPIRY|EXPIRATION|EXP\.?)\s*(?:DATE)?\s*[:\-]?\s*"
        r"(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4})",
        r"\b(?:EXP|EXPIRY|EXPIRATION|EXP\.?)\s*(?:DATE)?\s*[:\-]?\s*"
        r"(\d{4}[\/\-.]\d{1,2}[\/\-.]\d{1,2})",
        r"\b(?:EXP|EXPIRY|EXPIRATION|EXP\.?)\s*(?:DATE)?\s*[:\-]?\s*"
        r"(\d{1,2}[\/\-.]\d{4})",
        r"\b(?:EXP|EXPIRY|EXPIRATION|EXP\.?)\s*(?:DATE)?\s*[:\-]?\s*"
        r"([A-Za-z]{3,9}\.?\s*\d{2,4})",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            date_text = match.group(1).strip()
            parsed_date = parse_printed_date(date_text)
            if parsed_date:
                return date_text, parsed_date
    return "Not detected", None


def parse_printed_date(date_text):
    """Parse common medicine label date formats without guessing missing fields."""
    date_text = re.sub(r"\s+", " ", date_text.strip().replace(".", " "))
    formats = (
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%Y/%m/%d",
        "%Y-%m-%d",
        "%Y.%m.%d",
        "%m/%Y",
        "%m-%Y",
        "%B %Y",
        "%b %Y",
        "%B %y",
        "%b %y",
    )

    for date_format in formats:
        try:
            parsed = datetime.strptime(date_text, date_format)
            if date_format in (
                "%m/%Y", "%m-%Y", "%B %Y", "%b %Y", "%B %y", "%b %y"
            ):
                return parsed.replace(day=1)
            return parsed
        except ValueError:
            continue
    return None


def extract_fields(text):
    """Extract only label information present in OCR text; never fill missing values."""
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]
    fields = {
        "medicine_name": "Not detected",
        "active_ingredient": "Not detected",
        "active_ingredients": "Not detected",
        "strength_composition": "Not detected",
        "manufacturer": "Not detected",
        "batch_number": "Not detected",
        "manufacturing_date": "Not detected",
        "expiry_date": "Not detected",
        "printed_instructions": "Not detected",
        "warnings_and_precautions": "Not detected",
        "other_label_information": "Not detected",
    }

    consumed_lines = set()
    active_pattern = re.compile(
        r"(?:active\s*ingredients?|composition|each\s+"
        r"(?:uncoated\s+)?(?:tablet|capsule|5\s*ml)\s+contains?|contains?)"
        r"\s*[:\-]?\s*(.*)",
        flags=re.IGNORECASE,
    )
    manufacturer_pattern = re.compile(
        r"(?:manufacturer|anufacturer|manufactured|manutactured)\s*"
        r"(?:(?:by|for)\s*)?[:\-]?\s*(.*)"
        r"|(?:mfg\.?|mfd\.?|m[i1]d\.?)\s*(?:by|for)\s*[:\-]?\s*(.*)",
        flags=re.IGNORECASE,
    )
    batch_pattern = re.compile(
        r"(?:batch(?:\s*(?:no\.?|number))?|lot|b\.?\s*no\.?)"
        r"\s*[:\-]?\s*([A-Z0-9][A-Z0-9./-]*)",
        flags=re.IGNORECASE,
    )
    strength_pattern = re.compile(
        r"(?:strength|composition|each\s+(?:tablet|capsule|5\s*ml)\s+contains?)"
        r"\s*[:\-]?\s*(.+)",
        flags=re.IGNORECASE,
    )
    warning_pattern = re.compile(
        r"\b(?:warning|caution|precaution|do\s+not|keep\s+out\s+of\s+reach|"
        r"keep\s+away|not\s+for\s+(?:human\s+or\s+animal|human|animal)\s+use|"
        r"for\s+external\s+use\s+only|schedule\s+h|taking\s+more\s+than|"
        r"serious\s+(?:liver\s+)?damage|bronchospasm|should\s+not\s+be\s+given|"
        r"consult|avoid|allergic|allergy)\b",
        flags=re.IGNORECASE,
    )
    composition_end_pattern = re.compile(
        r"^(?:dosage|dose|directions?|instructions?|warning|caution|precaution|"
        r"store|storage|keep|(?:b|j)atch|lot|b\.?\s*no|mfg|mfd|exp|expiry|manufacturer|"
        r"manufactured|marketed)\b",
        flags=re.IGNORECASE,
    )
    date_pattern = (
        r"(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4}|"
        r"\d{4}[\/\-.]\d{1,2}[\/\-.]\d{1,2}|"
        r"\d{1,2}[\/\-.]\d{4}|[A-Za-z]{3,9}\.?\s*\d{2,4})"
    )

    for index, line in enumerate(lines):
        active_match = active_pattern.search(line)
        if active_match:
            value = active_match.group(1).strip(" :-")
            consumed_lines.add(index)
            if not value:
                composition_lines = []
                for next_index in range(index + 1, min(index + 8, len(lines))):
                    next_line = lines[next_index]
                    if composition_end_pattern.search(next_line):
                        break
                    has_composition_word = any(
                        len(word) > 3
                        for word in re.findall(r"[A-Za-z]+", next_line)
                    )
                    has_strength = re.search(
                        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|ml|iu|units?)\b",
                        next_line,
                        flags=re.IGNORECASE,
                    )
                    if not has_composition_word and not has_strength:
                        continue
                    composition_lines.append(next_line)
                    consumed_lines.add(next_index)
                    if len(composition_lines) >= 5:
                        break
                value = " | ".join(composition_lines)
            if value:
                fields["active_ingredient"] = value
                fields["active_ingredients"] = value
        manufacturer_match = manufacturer_pattern.search(line)
        if manufacturer_match:
            consumed_lines.add(index)
            manufacturer = next(
                (value for value in manufacturer_match.groups() if value is not None),
                "",
            ).strip(" :-")
            if not manufacturer:
                for next_index in range(index + 1, min(index + 3, len(lines))):
                    next_line = lines[next_index]
                    if (
                        composition_end_pattern.search(next_line)
                        or re.search(r"\b(?:plot|sector|road|address|india)\b", next_line, re.IGNORECASE)
                        or re.search(r"\d", next_line)
                    ):
                        break
                    if re.search(r"[A-Za-z]{2}", next_line):
                        manufacturer = next_line
                        consumed_lines.add(next_index)
                        break
            if manufacturer:
                fields["manufacturer"] = manufacturer
        batch_match = batch_pattern.search(line)
        if batch_match:
            batch_number = batch_match.group(1).strip(" .:-")
            if batch_number.lower() not in {"no", "number"}:
                fields["batch_number"] = batch_number
                consumed_lines.add(index)
        strength_match = strength_pattern.search(line)
        if strength_match:
            fields["strength_composition"] = strength_match.group(1).strip()
            consumed_lines.add(index)
        if warning_pattern.search(line):
            consumed_lines.add(index)

    if fields["strength_composition"] == "Not detected":
        ingredient_text = fields["active_ingredients"]
        if ingredient_text != "Not detected" and re.search(
            r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|ml|iu|units?)\b",
            ingredient_text,
            flags=re.IGNORECASE,
        ):
            fields["strength_composition"] = ingredient_text

    manufacturing_match = re.search(
        rf"\b(?:MFG|MANUFACTURED|MFD)\s*(?:DATE)?\s*[:.\-]?\s*{date_pattern}",
        text,
        flags=re.IGNORECASE,
    )
    if manufacturing_match:
        fields["manufacturing_date"] = manufacturing_match.group(1).strip()
        for index, line in enumerate(lines):
            if re.search(r"\b(?:MFG|MANUFACTURED|MFD)\b", line, flags=re.IGNORECASE):
                consumed_lines.add(index)

    expiry_text, _ = extract_expiry_date(text)
    fields["expiry_date"] = expiry_text
    for index, line in enumerate(lines):
        if re.search(r"\b(?:EXP|EXPIRY|EXPIRATION)\b", line, flags=re.IGNORECASE):
            consumed_lines.add(index)

    warning_lines = list(dict.fromkeys(
        line for line in lines if warning_pattern.search(line)
    ))
    if warning_lines:
        fields["warnings_and_precautions"] = " | ".join(warning_lines)

    instruction_keywords = (
        "tablet", "capsule", "oral", "before", "after", "with", "once",
        "twice", "daily", "dose", "store", "keep", "instruction", "direction",
    )
    instruction_lines = [
        line for line in lines
        if any(keyword in line.lower() for keyword in instruction_keywords)
    ]
    if instruction_lines:
        fields["printed_instructions"] = " | ".join(instruction_lines[:5])

    explicit_name_pattern = re.compile(
        r"^(?:brand|medicine|product)\s*(?:name)?\s*[:\-]\s*(.+)$",
        flags=re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        match = explicit_name_pattern.search(line)
        if match and match.group(1).strip():
            fields["medicine_name"] = match.group(1).strip()
            consumed_lines.add(index)
            break
    if fields["medicine_name"] == "Not detected":
        dosage_form_pattern = re.compile(
            r"\b(?:tablets?|capsules?|syrup|suspension|injection)\b",
            flags=re.IGNORECASE,
        )
        excluded_name_prefixes = (
            "batch", "lot", "expiry", "exp", "mfg", "mfd", "manufacturer",
            "manufactured", "marketed", "cipla", "rx", "dosage", "dose",
            "store", "each", "active ingredient", "ctive ingredient",
            "composition", "strength",
            "warning", "caution", "precaution", "instructions", "analgesic",
        )

        def name_candidate(candidate_line):
            candidate = re.sub(r"[^A-Za-z0-9 .&+\-]", " ", candidate_line)
            candidate = re.sub(r"\s+", " ", candidate).strip()
            lowered = candidate.lower()
            if (
                len(candidate) < 3
                or len(candidate.split()) > 3
                or re.search(r"\d", candidate)
                or re.search(r"\b(?:ip|usp|bp)\b", candidate, flags=re.IGNORECASE)
                or re.search(
                    r"\b(?:directed|physician|prescription|practitioner|retail|sold)\b",
                    candidate,
                    flags=re.IGNORECASE,
                )
                or warning_pattern.search(candidate)
                or re.match(r"^(?:m?anuf|manut|m[i1]d)\b", lowered)
                or any(lowered.startswith(prefix) for prefix in excluded_name_prefixes)
                or any(
                    term in lowered
                    for term in (
                        "sample", "demo only", "not for human",
                        "synthetic label", "ocr test fixture",
                    )
                )
            ):
                return None
            return candidate

        for index, line in enumerate(lines):
            if active_pattern.search(line) or not dosage_form_pattern.search(line):
                continue
            for candidate_index in range(index + 1, min(index + 4, len(lines))):
                candidate = name_candidate(lines[candidate_index])
                if candidate:
                    fields["medicine_name"] = candidate
                    consumed_lines.add(candidate_index)
                    break
            if fields["medicine_name"] != "Not detected":
                break

    if fields["medicine_name"] == "Not detected":
        ignored_prefixes = (
            "batch", "lot", "expiry", "exp", "mfg", "mfd", "manufacturer",
            "manufactured", "marketed", "cipla", "rx", "active ingredient",
            "composition", "strength", "warning", "caution", "precaution",
            "instructions", "dosage", "dose", "store",
        )
        candidates = [
            (name_candidate(line), index)
            for index, line in enumerate(lines[:20])
        ]
        candidates = [
            (candidate, index)
            for candidate, index in candidates
            if candidate
            and not any(candidate.lower().startswith(prefix) for prefix in ignored_prefixes)
        ]
        if candidates:
            candidate, index = max(candidates, key=lambda item: len(item[0]))
            fields["medicine_name"] = candidate
            consumed_lines.add(index)

    other_lines = [
        line for index, line in enumerate(lines)
        if index not in consumed_lines
    ]
    if other_lines:
        fields["other_label_information"] = " | ".join(other_lines)
    return fields


def expiry_status(expiry_date):
    """Compare a parsed printed expiry date with today's date."""
    if expiry_date is None:
        return "Unable to determine"

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    if expiry_date < today:
        return "Expired"
    return "Not expired according to the printed date"
