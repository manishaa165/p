import json
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from database import (
    add_prescription,
    add_reminder,
    add_scan_history,
    delete_prescription,
    delete_scan_history,
    export_to_csv,
    get_prescriptions,
    get_reminders,
    get_scan_history,
    initialize_database,
    update_prescription,
    update_reminder_status,
)
from medicine_database import EDUCATIONAL_NOTICE, search_medicine
from ocr_utils import (
    OCRError,
    extract_expiry_date,
    extract_fields,
    expiry_status,
    parse_printed_date,
    run_ocr,
    validate_image_format,
)
from reminder_utils import (
    get_schedule_period,
    get_upcoming_reminders,
    group_prescription_times,
)


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGES = {
    "Nebulora — fictional demo": PROJECT_ROOT / "sample_images" / "demo_label_01.png",
    "Orbitalis — fictional demo": PROJECT_ROOT / "sample_images" / "demo_label_02.png",
}

PAGE_LABELS = {
    "Home Dashboard": "🏠  Home",
    "Upload and Scan Medicine": "🔎  Scan Medicine",
    "Prescription Organizer": "💊  Prescriptions",
    "Scan History": "📂  Saved Scans",
    "Reminder Schedule": "⏰  Reminders",
    "Medicine Information": "📖  Medicine Information",
    "Expiry Checker": "📅  Expiry Checker",
}

PAGE_ORDER = list(PAGE_LABELS)

st.set_page_config(
    page_title="MedScan AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="auto",
)

initialize_database()

st.markdown(
    """
    <style>
    :root {
        --ink: #17324d;
        --muted: #40586f;
        --blue: #1769aa;
        --blue-dark: #104c7d;
        --cyan: #38a9bb;
        --line: #dce8f1;
        --surface: #ffffff;
        --canvas: #f3f8fc;
            --primary-color: #1769aa;
            --text-color: #17324d;
            --background-color: #f3f8fc;
            --secondary-background-color: #ffffff;
    }

    .stApp {
        background:
            radial-gradient(circle at 90% 0%, rgba(56, 169, 187, .08), transparent 25rem),
            var(--canvas);
        color: var(--ink);
    }
    .stApp, [data-testid="stAppViewContainer"] { color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(243, 248, 252, .88); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eaf5fb 0%, #f6faff 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.025em; }
    h1 { font-weight: 750; }
    p, label, .stCaption { color: var(--muted); }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #233f56;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stTextInput"] label,
    [data-testid="stTextArea"] label,
    [data-testid="stSelectbox"] label,
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] p,
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] p {
        color: #233f56 !important;
        font-weight: 650;
        opacity: 1 !important;
    }
    input, textarea, [data-baseweb="select"] {
        background-color: #ffffff !important;
        color: #17324d !important;
    }
    [data-testid="stTextArea"] textarea:disabled {
        background-color: #ffffff !important;
        color: #17324d !important;
        -webkit-text-fill-color: #17324d !important;
        opacity: 1 !important;
    }
    [data-testid="stText"] {
        max-height: 16rem;
        overflow: auto;
        padding: .8rem;
        border: 1px solid var(--line);
        border-radius: .65rem;
        background: #ffffff !important;
        color: #17324d !important;
    }
    [data-testid="stText"] span {
        color: #17324d !important;
        -webkit-text-fill-color: #17324d !important;
        font-family: inherit;
        font-size: .9rem;
        line-height: 1.55;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    [data-testid="stExpander"] summary {
        background: #ffffff !important;
        color: #17324d !important;
        border: 1px solid var(--line);
        border-radius: .65rem;
    }
    [data-testid="stExpander"] summary * {
        color: #17324d !important;
        -webkit-text-fill-color: #17324d !important;
    }
    input::placeholder, textarea::placeholder {
        color: #586f84 !important;
        opacity: 1;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: .75rem;
        margin: .25rem 0 1.8rem;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 2.8rem;
        height: 2.8rem;
        border-radius: .9rem;
        color: white;
        font-size: 1.35rem;
        background: linear-gradient(135deg, var(--blue), var(--cyan));
        box-shadow: 0 8px 18px rgba(23, 105, 170, .2);
    }
    .brand-title { color: var(--ink); font-size: 1.2rem; font-weight: 750; }
    .brand-caption { color: var(--muted); font-size: .78rem; margin-top: .12rem; }
    .page-kicker {
        color: var(--blue);
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }
    .hero-card {
        background: linear-gradient(120deg, #124f83 0%, #1677a9 65%, #30a4b7 100%);
        border-radius: 1.25rem;
        color: white;
        padding: clamp(1.4rem, 3vw, 2.5rem);
        margin: .5rem 0 1.4rem;
        box-shadow: 0 16px 36px rgba(16, 76, 125, .17);
    }
    .hero-card h1, .hero-card p, .hero-card span { color: white; }
    .hero-card h1 { font-size: clamp(1.8rem, 4vw, 2.75rem); margin: .25rem 0 .45rem; }
    .hero-eyebrow { font-size: .78rem; font-weight: 700; letter-spacing: .12em; opacity: .8; }
    .hero-copy { max-width: 52rem; line-height: 1.6; opacity: .91; margin-bottom: 0; }
    .trust-strip {
        display: flex;
        gap: .6rem;
        flex-wrap: wrap;
        margin-top: 1.2rem;
    }
    .trust-pill {
        padding: .38rem .72rem;
        border: 1px solid rgba(255,255,255,.32);
        background: rgba(255,255,255,.1);
        border-radius: 99px;
        font-size: .76rem;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 1rem;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 5px 16px rgba(27, 73, 110, .045);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); font-weight: 750; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 1rem;
        border-color: var(--line);
        background: var(--surface);
        box-shadow: 0 5px 16px rgba(27, 73, 110, .04);
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border-radius: .7rem;
        border: 1px solid #cfe0ed;
        background-color: #ffffff;
        color: var(--blue-dark);
        font-weight: 650;
        transition: .16s ease;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        border-color: var(--blue);
        color: var(--blue-dark);
        transform: translateY(-1px);
        box-shadow: 0 5px 14px rgba(23, 105, 170, .12);
    }
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(120deg, var(--blue), #1684ad);
        border-color: transparent;
        color: white;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover { color: white; }
    [data-testid="stFileUploader"], [data-testid="stCameraInput"] {
        border-radius: .85rem;
    }
    [data-testid="stAlert"] { border-radius: .8rem; }
    [data-testid="stAlert"][kind="error"] { border-left: 4px solid #b42318; }
    [data-testid="stAlert"][kind="warning"] { border-left: 4px solid #b7791f; }
    [data-testid="stAlert"][kind="success"] { border-left: 4px solid #16845b; }
    [data-testid="stRadio"] input[type="radio"] { accent-color: var(--blue); }
    .sample-warning {
        border: 1px solid #f1d49a;
        background: #fff8e9;
        color: #775319;
        border-radius: .75rem;
        padding: .7rem .9rem;
        font-size: .88rem;
        margin: .5rem 0 1rem;
    }
    @media (max-width: 700px) {
        .block-container { padding: 1.1rem 1rem 2rem; }
        .hero-card { border-radius: 1rem; }
        [data-testid="stMetric"] { padding: .85rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_uploaded_image(uploaded_file):
    filename = getattr(uploaded_file, "name", "")
    validate_image_format(filename)
    image_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
    try:
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise OCRError(
            "The image could not be decoded. Please upload a valid JPG, JPEG or PNG image.",
            f"{type(error).__name__}: {error}",
        ) from error
    if image is None:
        raise OCRError(
            "The image could not be decoded. Please upload a valid JPG, JPEG or PNG image.",
            f"OpenCV returned no image for {filename or 'the supplied image bytes'}.",
        )
    return image


def render_page_header(title, description, icon=""):
    st.markdown(f'<div class="page-kicker">{icon} MedScan AI</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def set_page(page):
    st.session_state.navigation = page


def show_feedback():
    message = st.session_state.pop("medscan_feedback", None)
    if message:
        st.success(message)


def show_processing_error(error):
    if isinstance(error, OCRError):
        st.error(error.user_message)
        technical_details = error.diagnostics
    elif isinstance(error, cv2.error):
        st.error("The image could not be decoded. Please upload a valid JPG, JPEG or PNG image.")
        technical_details = f"{type(error).__name__}: {error}"
    else:
        st.error("The scan could not be completed. Please review the image and try again.")
        technical_details = f"{type(error).__name__}: {error}"

    with st.expander("Developer diagnostics"):
        st.code(technical_details or "No additional technical details were provided.")


def show_scan_history_table():
    history = get_scan_history()
    if not history:
        st.info("No saved scans yet. Start with a medicine label or a clearly marked demo image.")
        return
    display_rows = [
        {
            "Scanned": record["scanned_at"],
            "Medicine (corrected)": record["medicine_name"] or "Not detected",
            "Printed expiry": record["expiry_date"] or "Not detected",
            "OCR text": record["complete_ocr_text"] or "",
        }
        for record in history
    ]
    st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)


with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">✚</div>
            <div>
                <div class="brand-title">MedScan AI</div>
                <div class="brand-caption">Label recognition workspace</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Workspace")
    page = st.radio(
        "Main navigation",
        PAGE_ORDER,
        format_func=lambda item: PAGE_LABELS[item],
        label_visibility="collapsed",
        key="navigation",
    )
    st.divider()

show_feedback()


if page == "Home Dashboard":
    prescriptions = get_prescriptions()
    history = get_scan_history()
    reminders = get_reminders()
    upcoming_count = sum(
        reminder["status"] == "Upcoming"
        for reminder in reminders
    )

    st.markdown(
        """
        <section class="hero-card">
            <div class="hero-eyebrow">SMARTER LABEL READING</div>
            <h1>Welcome to MedScan AI</h1>
            <p class="hero-copy">
                Read printed medicine-label text, check what the label says,
                and keep existing prescription schedules organized — all in one place.
            </p>
            <div class="trust-strip">
                <span class="trust-pill">🔒 Local-first workflow</span>
                <span class="trust-pill">🔎 OCR, not diagnosis</span>
                <span class="trust-pill">✍️ Manual verification</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric("Prescription records", len(prescriptions))
    metric_columns[1].metric("Saved scans", len(history))
    metric_columns[2].metric("Upcoming reminders", upcoming_count)

    st.markdown("### What would you like to do?")
    action_columns = st.columns(4)
    actions = [
        ("🔎", "Scan Medicine", "Upload, capture, or load a demo label", "Upload and Scan Medicine"),
        ("💊", "Prescriptions", "Organize details from a prescription", "Prescription Organizer"),
        ("📂", "Saved Scans", "Review or export previous scan text", "Scan History"),
        ("⏰", "Reminders", "View schedule and update reminder status", "Reminder Schedule"),
    ]
    for column, (icon, label, description, target) in zip(action_columns, actions):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {icon} {label}")
                st.caption(description)
                st.button(
                    f"Open {label}",
                    key=f"home_{target}",
                    width="stretch",
                    on_click=set_page,
                    args=(target,),
                )

    st.markdown("### Quick status")
    if reminders:
        next_reminder = get_upcoming_reminders(reminders)
        if next_reminder:
            item = next_reminder[0]
            st.info(
                f"Next entered schedule: **{item['medicine_name']}** at "
                f"**{item['scheduled_for']}**. Follow the prescription as written."
            )
        else:
            st.success("There are no upcoming reminder entries.")
    else:
        st.info("No reminder schedule yet. Add details from an existing prescription.")
    st.warning(
        "OCR can make mistakes. Verify label information with a qualified pharmacist "
        "or doctor. An unexpired printed date does not prove a medicine is safe."
    )


elif page == "Upload and Scan Medicine":
    render_page_header(
        "Scan a medicine label",
        "Choose an image source. OCR output and extracted fields remain editable for verification.",
        "01 / SCAN",
    )
    source = st.radio(
        "Image source",
        ["Upload image", "Demo image", "Camera"],
        horizontal=True,
        key="scan_source",
    )

    uploaded_file = None
    sample_choice = None
    camera_capture = None
    if source == "Upload image":
        uploaded_file = st.file_uploader(
            "Choose a JPG, JPEG, or PNG label image",
            type=["jpg", "jpeg", "png"],
            key="medicine_upload",
        )
    elif source == "Demo image":
        sample_choice = st.selectbox("Choose a synthetic OCR demo", list(SAMPLE_IMAGES))
        st.markdown(
            '<div class="sample-warning"><strong>DEMO ONLY:</strong> These labels use fictional names and sample text. '
            'They do not represent real medicines and must not be used.</div>',
            unsafe_allow_html=True,
        )
    else:
        camera_capture = st.camera_input("Capture a label with your camera", key="medicine_camera")

    selected_image = None
    selected_caption = "Original medicine image"
    try:
        if uploaded_file is not None:
            selected_image = read_uploaded_image(uploaded_file)
        elif sample_choice:
            sample_path = SAMPLE_IMAGES[sample_choice]
            if not sample_path.is_file():
                st.error(f"Sample image is missing: {sample_path.name}")
            else:
                selected_image = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
                selected_caption = f"{sample_choice} — DEMO ONLY"
        elif camera_capture is not None:
            selected_image = read_uploaded_image(camera_capture)

        if selected_image is not None:
            st.image(
                cv2.cvtColor(selected_image, cv2.COLOR_BGR2RGB),
                caption=selected_caption,
                width="stretch",
            )
            if st.button("🔎 Run OCR scan", type="primary"):
                with st.spinner("Preprocessing image and recognizing printed text..."):
                    ocr_text, processed_image = run_ocr(selected_image)
                    detected_fields = extract_fields(ocr_text)
                st.session_state.scan_result = {
                    "ocr_text": ocr_text,
                    "processed_image": processed_image,
                    "source_name": selected_caption,
                }
                st.session_state.scan_corrected_fields = detected_fields
                st.session_state.scan_save_feedback = None
                for field_name, field_value in detected_fields.items():
                    st.session_state[f"corrected_{field_name}"] = field_value
                st.session_state.medscan_feedback = "OCR scan completed. Please verify every extracted field."
                st.rerun()
    except (ValueError, OCRError, cv2.error) as error:
        show_processing_error(error)

    scan_result = st.session_state.get("scan_result")
    if scan_result:
        processed_column, text_column = st.columns([1, 1])
        with processed_column:
            st.markdown("#### Preprocessed image")
            st.image(
                cv2.cvtColor(scan_result["processed_image"], cv2.COLOR_BGR2RGB),
                width="stretch",
            )
        with text_column:
            st.markdown("#### OCR text")
            st.text_area(
                "Complete text recognized by OCR",
                scan_result["ocr_text"] or "No readable text detected.",
                height=230,
                disabled=True,
                key="complete_ocr_text",
            )

        st.markdown("### Verify extracted fields")
        st.caption("Correct errors or keep “Not detected” where the label is unclear.")
        fields = st.session_state.get("scan_corrected_fields", {})
        if fields.get("medicine_name") == "Not detected":
            st.warning("Medicine name not detected. Please upload a clearer image or correct it manually.")
        with st.form("correct_scan_form"):
            field_columns = st.columns(2)
            field_labels = {
                "medicine_name": "Medicine name",
                "active_ingredients": "Active ingredients",
                "strength_composition": "Strength / composition",
                "manufacturer": "Manufacturer",
                "warnings_and_precautions": "Warnings and precautions",
                "batch_number": "Batch number",
                "manufacturing_date": "Manufacturing date",
                "expiry_date": "Expiry date",
                "printed_instructions": "Printed instructions",
                "other_label_information": "Other readable label information",
            }
            long_text_fields = {
                "active_ingredients",
                "strength_composition",
                "warnings_and_precautions",
                "printed_instructions",
                "other_label_information",
            }
            corrected = {}
            for index, (field_name, label) in enumerate(field_labels.items()):
                column = field_columns[index % 2]
                with column:
                    with st.container(border=True):
                        st.markdown(f"#### {label}")
                        if field_name in long_text_fields:
                            corrected[field_name] = st.text_area(
                                label,
                                key=f"corrected_{field_name}",
                                label_visibility="collapsed",
                                height=90,
                            )
                        else:
                            corrected[field_name] = st.text_input(
                                label,
                                key=f"corrected_{field_name}",
                                label_visibility="collapsed",
                            )
            save_scan = st.form_submit_button("Save verified scan", type="primary")

        if save_scan:
            add_scan_history(
                corrected["medicine_name"],
                corrected["expiry_date"],
                scan_result["ocr_text"],
                json.dumps(corrected, ensure_ascii=False),
            )
            st.session_state.medscan_feedback = "Verified scan saved to local history."
            st.rerun()


elif page == "Medicine Information":
    render_page_header(
        "Medicine information",
        "Look up a limited educational reference by an exact readable name.",
        "REFERENCE",
    )
    st.warning(EDUCATIONAL_NOTICE)
    query = st.text_input("Medicine name or active ingredient")
    if st.button("Search reference database", type="primary"):
        record = search_medicine(query)
        if record is None:
            st.info(
                "No exact reference record found. This does not confirm medicine identity. "
                "Verify the label with a pharmacist or doctor."
            )
        else:
            st.subheader(record["medicine_name"])
            reference_columns = st.columns(2)
            with reference_columns[0]:
                with st.container(border=True):
                    st.markdown("**Active ingredient**")
                    st.write(record["active_ingredient"])
                    st.markdown("**Common documented uses**")
                    st.write(record["uses"])
            with reference_columns[1]:
                with st.container(border=True):
                    st.markdown("**Commonly documented side effects**")
                    st.write(record["side_effects"])
                    st.markdown("**Reference**")
                    st.write(record["source"])
            st.caption("Educational reference only. Verify with a qualified professional.")


elif page == "Expiry Checker":
    render_page_header(
        "Expiry checker",
        "Check only a readable printed date. This is not a medicine safety assessment.",
        "LABEL REVIEW",
    )
    input_method = st.radio(
        "Date source",
        ["Type or paste OCR text", "Read from image"],
        horizontal=True,
    )
    text_for_check = ""
    if input_method == "Type or paste OCR text":
        text_for_check = st.text_area("OCR text or expiry date", height=110)
    else:
        uploaded = st.file_uploader(
            "Upload label image",
            type=["jpg", "jpeg", "png"],
            key="expiry_upload",
        )
        if uploaded is not None:
            try:
                with st.spinner("Reading the printed date..."):
                    text_for_check, _ = run_ocr(read_uploaded_image(uploaded))
                with st.expander("OCR text used"):
                    st.text(text_for_check or "No text detected.")
            except (ValueError, OCRError, cv2.error) as error:
                show_processing_error(error)

    detected_text, parsed_date = extract_expiry_date(text_for_check)
    with st.form("expiry_check_form"):
        expiry_input = st.text_input(
            "Detected expiry date — correct it if needed",
            value=detected_text,
        )
        check_expiry = st.form_submit_button("Check printed date", type="primary")

    if check_expiry:
        corrected_date = parse_printed_date(expiry_input)
        if corrected_date is None:
            st.error("Unable to determine. Please verify the printed date manually.")
        else:
            status = expiry_status(corrected_date)
            st.metric("Printed-date status", status)
            st.write(f"Date interpreted as: {corrected_date.strftime('%d-%m-%Y')}")
            if status == "Expired":
                st.warning("The printed date appears to have passed.")
            else:
                st.info(
                    "A printed date that has not passed does not prove a medicine is safe to use."
                )


elif page == "Prescription Organizer":
    render_page_header(
        "Prescription organizer",
        "Record details from an existing prescription exactly as written.",
        "PRESCRIPTION",
    )
    st.warning(
        "This organizer does not recommend, calculate, or change dose, frequency, or duration. "
        "Ask a qualified professional if prescription details are unclear."
    )

    edit_id = st.session_state.get("editing_prescription")
    edit_record = next(
        (record for record in get_prescriptions() if record["id"] == edit_id),
        None,
    ) if edit_id else None

    with st.form("prescription_form"):
        medicine_name = st.text_input(
            "Medicine name",
            value=edit_record["medicine_name"] if edit_record else "",
        )
        prescribed_dose = st.text_input(
            "Prescribed dose exactly as written",
            value=edit_record["prescribed_dose"] if edit_record else "",
        )
        existing_times = edit_record["prescribed_times"] if edit_record else ["08:00"]
        time_count = st.number_input(
            "Number of prescribed times",
            min_value=1,
            max_value=6,
            value=max(1, len(existing_times)),
            step=1,
        )
        time_columns = st.columns(3)
        times = [
            time_columns[index % 3].text_input(
                f"Prescribed time {index + 1} (24-hour HH:MM)",
                value=existing_times[index] if index < len(existing_times) else "",
                key=f"prescription_time_{edit_id}_{index}",
            )
            for index in range(time_count)
        ]
        duration = st.text_input(
            "Prescription duration",
            value=edit_record["duration"] if edit_record else "",
        )
        notes = st.text_area(
            "Additional notes",
            value=edit_record["additional_notes"] if edit_record else "",
        )
        submitted = st.form_submit_button(
            "Update prescription" if edit_record else "Save prescription",
            type="primary",
        )

    if submitted:
        valid_times = [item.strip() for item in times if item.strip()]
        if not valid_times:
            st.error("Enter at least one time exactly as stated on the prescription.")
        elif any(get_schedule_period(item) == "Please verify" for item in valid_times):
            st.error("A time is unclear or invalid. Please verify it with your pharmacist or doctor.")
        else:
            try:
                if edit_record:
                    update_prescription(
                        edit_record["id"],
                        medicine_name,
                        prescribed_dose,
                        valid_times,
                        duration,
                        notes,
                    )
                    st.session_state.editing_prescription = None
                    st.session_state.medscan_feedback = "Prescription updated."
                else:
                    prescription_id = add_prescription(
                        medicine_name,
                        prescribed_dose,
                        valid_times,
                        duration,
                        notes,
                    )
                    for entered_time in valid_times:
                        add_reminder(
                            prescription_id,
                            f"{date.today().isoformat()} {entered_time}",
                        )
                    st.session_state.medscan_feedback = "Prescription saved and schedule entries created."
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    st.markdown("### Saved prescriptions")
    prescriptions = get_prescriptions()
    if not prescriptions:
        st.info("No prescription records yet.")
    else:
        for record in prescriptions:
            with st.container(border=True):
                details_column, action_column = st.columns([4, 1])
                with details_column:
                    st.markdown(f"#### 💊 {record['medicine_name']}")
                    st.write(f"**Dose:** {record['prescribed_dose']}")
                    st.write(f"**Times:** {', '.join(record['prescribed_times'])}")
                    st.write(f"**Duration:** {record['duration'] or 'Please verify manually'}")
                    if record["additional_notes"]:
                        st.caption(record["additional_notes"])
                with action_column:
                    if st.button("Edit", key=f"edit_{record['id']}", width="stretch"):
                        st.session_state.editing_prescription = record["id"]
                        st.rerun()
                    if st.button("Delete", key=f"delete_{record['id']}", width="stretch"):
                        delete_prescription(record["id"])
                        st.session_state.medscan_feedback = "Prescription deleted."
                        st.rerun()


elif page == "Reminder Schedule":
    render_page_header(
        "Reminder schedule",
        "View entered schedule times and mark status. These are local records, not push notifications.",
        "SCHEDULE",
    )
    prescriptions = get_prescriptions()
    grouped = group_prescription_times(prescriptions)
    periods = ["Morning", "Afternoon", "Evening", "Night"]
    schedule_columns = st.columns(4)
    for column, period in zip(schedule_columns, periods):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {period}")
                if not grouped[period]:
                    st.caption("No entries")
                for item in grouped[period]:
                    st.markdown(f"**{item['medicine_name']}**")
                    st.caption(f"{item['time']} · {item['prescribed_dose']}")
    if grouped["Please verify"]:
        st.error("One or more saved times need manual verification.")

    reminders = get_reminders()
    st.markdown("### Reminder status")
    if not reminders:
        st.info("No reminder entries yet. Save a prescription schedule to create them.")
    else:
        for reminder in reminders:
            with st.container(border=True):
                info_column, status_column, taken_column, skipped_column = st.columns([3, 1.2, 1, 1])
                with info_column:
                    st.markdown(f"**{reminder['medicine_name']}** · {reminder['prescribed_dose']}")
                    st.caption(reminder["scheduled_for"])
                with status_column:
                    st.markdown(f"**Status:** {reminder['status']}")
                if taken_column.button("✓ Taken", key=f"taken_{reminder['id']}", width="stretch"):
                    update_reminder_status(reminder["id"], "Taken")
                    st.session_state.medscan_feedback = "Reminder marked Taken."
                    st.rerun()
                if skipped_column.button("↷ Skipped", key=f"skipped_{reminder['id']}", width="stretch"):
                    update_reminder_status(reminder["id"], "Skipped")
                    st.session_state.medscan_feedback = "Reminder marked Skipped."
                    st.rerun()

    upcoming = get_upcoming_reminders(get_reminders())
    st.markdown("### Upcoming")
    if upcoming:
        upcoming_rows = [
            {
                "Medicine": item["medicine_name"],
                "Dose as entered": item["prescribed_dose"],
                "Scheduled for": item["scheduled_for"],
                "Status": item["status"],
            }
            for item in upcoming
        ]
        st.dataframe(pd.DataFrame(upcoming_rows), width="stretch", hide_index=True)
    else:
        st.info("No upcoming reminders.")


elif page == "Scan History":
    render_page_header(
        "Saved scans",
        "Review or export verified text from previous scans. Uploaded photographs are not stored.",
        "HISTORY",
    )
    history = get_scan_history()
    show_scan_history_table()

    if history:
        st.markdown("### Manage saved scans")
        for record in history:
            with st.expander(
                f"{record['medicine_name'] or 'Not detected'} · {record['scanned_at']}"
            ):
                st.write(f"**Printed expiry:** {record['expiry_date'] or 'Not detected'}")
                st.text_area(
                    "OCR text",
                    record["complete_ocr_text"] or "",
                    key=f"history_text_{record['id']}",
                    disabled=True,
                )
                if record["manually_corrected"]:
                    st.caption(f"Verified fields: {record['manually_corrected']}")
                if st.button("Delete saved scan", key=f"delete_scan_{record['id']}"):
                    delete_scan_history(record["id"])
                    st.session_state.medscan_feedback = "Saved scan deleted."
                    st.rerun()

    st.markdown("### Export records")
    export_type = st.selectbox(
        "Record type",
        ["prescriptions", "scan_history", "reminders"],
        format_func=lambda value: {
            "prescriptions": "Prescriptions",
            "scan_history": "Saved scans",
            "reminders": "Reminder schedule",
        }[value],
    )
    if st.button("Prepare CSV export"):
        try:
            output_path = export_to_csv(
                PROJECT_ROOT / f"medscan_{export_type}.csv",
                export_type,
            )
            with open(output_path, "rb") as export_file:
                st.download_button(
                    "Download CSV",
                    data=export_file.read(),
                    file_name=Path(output_path).name,
                    mime="text/csv",
                    type="primary",
                )
        except (OSError, ValueError) as error:
            st.error(f"Could not prepare the CSV export: {error}")
