from datetime import datetime, time


def get_schedule_period(time_text):
    """Classify a user-entered time into morning, afternoon, evening, or night."""
    try:
        hour, minute = [int(part) for part in time_text.split(":")]
        entered_time = time(hour=hour, minute=minute)
    except (ValueError, AttributeError):
        return "Please verify"

    if time(5, 0) <= entered_time < time(12, 0):
        return "Morning"
    if time(12, 0) <= entered_time < time(17, 0):
        return "Afternoon"
    if time(17, 0) <= entered_time < time(21, 0):
        return "Evening"
    return "Night"


def group_prescription_times(prescriptions):
    """Group saved prescription entries into simple schedule sections."""
    grouped = {
        "Morning": [],
        "Afternoon": [],
        "Evening": [],
        "Night": [],
        "Please verify": [],
    }

    for prescription in prescriptions:
        for time_text in prescription.get("prescribed_times", []):
            period = get_schedule_period(time_text)
            grouped[period].append(
                {
                    "prescription_id": prescription["id"],
                    "medicine_name": prescription["medicine_name"],
                    "prescribed_dose": prescription["prescribed_dose"],
                    "time": time_text,
                    "duration": prescription["duration"],
                    "notes": prescription.get("additional_notes", ""),
                }
            )
    return grouped


def format_reminder_datetime(date_text, time_text):
    """Combine a date and entered time for display only."""
    try:
        date_value = datetime.strptime(date_text, "%Y-%m-%d").date()
        hour, minute = [int(part) for part in time_text.split(":")]
        return datetime.combine(date_value, time(hour=hour, minute=minute))
    except (ValueError, AttributeError, TypeError):
        return None


def get_upcoming_reminders(reminders, now=None):
    """Return reminders not marked Taken or Skipped, sorted chronologically."""
    if now is None:
        now = datetime.now()

    upcoming = []
    for reminder in reminders:
        if reminder["status"] in ("Taken", "Skipped"):
            continue
        try:
            scheduled = datetime.strptime(
                reminder["scheduled_for"], "%Y-%m-%d %H:%M"
            )
        except (ValueError, TypeError):
            continue
        if scheduled >= now:
            upcoming.append((scheduled, reminder))

    upcoming.sort(key=lambda item: item[0])
    return [reminder for _, reminder in upcoming]
