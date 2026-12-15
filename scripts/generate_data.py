"""Generate a realistic multi-month college canteen meal preparation and consumption dataset."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

MEAL_TYPES = ("breakfast", "lunch", "snacks", "dinner")

# Base fraction of enrolled students who eat each meal on a typical weekday
MEAL_BASE_RATE = {
    "breakfast": 0.52,
    "lunch": 0.78,
    "snacks": 0.44,
    "dinner": 0.68,
}

# Naive historical over-preparation factor used by canteen staff without ML forecasting
NAIVE_PREP_RATIO = {
    "breakfast": 0.62,
    "lunch": 0.88,
    "snacks": 0.56,
    "dinner": 0.79,
}

WEEKDAY_MULTIPLIER = {
    "Monday": 1.03,
    "Tuesday": 1.02,
    "Wednesday": 1.00,
    "Thursday": 0.99,
    "Friday": 0.92,
    "Saturday": 0.66,
    "Sunday": 0.58,
}

EVENT_MULTIPLIER = {
    "none": 1.00,
    "exam_week": 1.09,
    "tech_fest": 1.22,
    "sports_day": 1.15,
    "orientation": 1.18,
}

PUBLIC_HOLIDAYS = {
    date(2025, 10, 2),
    date(2025, 10, 20),
    date(2025, 11, 5),
    date(2025, 12, 25),
    date(2026, 1, 1),
    date(2026, 1, 26),
}


def _campus_event_for_date(day: date) -> str:
    if date(2025, 9, 1) <= day <= date(2025, 9, 5):
        return "orientation"
    if date(2025, 10, 10) <= day <= date(2025, 10, 12):
        return "tech_fest"
    if date(2025, 11, 17) <= day <= date(2025, 11, 26):
        return "exam_week"
    if date(2026, 1, 16) <= day <= date(2026, 1, 18):
        return "sports_day"
    if date(2026, 2, 16) <= day <= date(2026, 2, 24):
        return "exam_week"
    return "none"


def generate_canteen_dataset(
    start_date: date = date(2025, 9, 1),
    end_date: date = date(2026, 2, 28),
    seed: int = 42,
) -> pd.DataFrame:
    """Create a multi-month synthetic yet realistic campus canteen dataset."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    total_days = (end_date - start_date).days + 1
    for offset in range(total_days):
        current_day = start_date + timedelta(days=offset)
        weekday = current_day.strftime("%A")
        is_weekend = weekday in ("Saturday", "Sunday")
        is_holiday = int(is_weekend or current_day in PUBLIC_HOLIDAYS)
        campus_event = _campus_event_for_date(current_day)

        # Seasonal temperature wave (Sept ~30C -> Jan ~14C -> Feb ~21C)
        seasonal_temp = 22.0 + 8.5 * np.cos(2 * np.pi * (offset - 15) / 365.0)
        base_temp = float(np.clip(seasonal_temp + rng.normal(0.0, 2.1), 8.0, 39.0))

        # Higher rain probability in Sept-Oct and mid-Jan
        rain_prob = 0.34 if current_day.month in (9, 10) else 0.14
        is_rainy = int(rng.random() < rain_prob)

        # Slight semester enrollment drift
        enrolled_students = int(1240 + (35 if current_day.year == 2026 else 0) + rng.integers(-15, 16))

        for meal_type in MEAL_TYPES:
            meal_temp = round(
                base_temp
                + {"breakfast": -3.5, "lunch": 2.5, "snacks": 1.0, "dinner": -1.5}[meal_type],
                1,
            )

            expected_rate = MEAL_BASE_RATE[meal_type]
            expected_rate *= WEEKDAY_MULTIPLIER[weekday]
            expected_rate *= EVENT_MULTIPLIER[campus_event]

            if is_holiday and not is_weekend:
                expected_rate *= 0.62

            if is_rainy:
                # Rain reduces breakfast/snacks footfall, slightly nudges hostel lunch/dinner
                rain_factor = 0.87 if meal_type in ("breakfast", "snacks") else 0.94
                expected_rate *= rain_factor

            # Hot days lower hot breakfast/snacks slightly; mild cold boosts dinner slightly
            if meal_temp > 30.0 and meal_type in ("breakfast", "snacks"):
                expected_rate *= 0.95
            elif meal_temp < 16.0 and meal_type == "dinner":
                expected_rate *= 1.04

            expected_consumed = enrolled_students * expected_rate
            noisy_consumed = expected_consumed + rng.normal(0.0, 22.0)
            consumed_qty = int(np.clip(round(noisy_consumed), 40, enrolled_students))

            # Historical naive canteen prep (often over-prepares on holidays/rain/Friday)
            naive_prep = enrolled_students * NAIVE_PREP_RATIO[meal_type]
            if is_weekend:
                naive_prep *= 0.82
            if is_holiday and not is_weekend:
                naive_prep *= 0.85
            if campus_event != "none":
                naive_prep *= 1.10
            prepared_qty = int(max(60, round(naive_prep + rng.normal(0.0, 18.0))))
            wasted_qty = max(0, prepared_qty - consumed_qty)

            rows.append(
                {
                    "date": current_day.isoformat(),
                    "meal_type": meal_type,
                    "weekday": weekday,
                    "is_holiday": is_holiday,
                    "temperature_c": meal_temp,
                    "is_rainy": is_rainy,
                    "campus_event": campus_event,
                    "enrolled_students": enrolled_students,
                    "prepared_qty": prepared_qty,
                    "consumed_qty": consumed_qty,
                    "wasted_qty": wasted_qty,
                }
            )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "canteen_meals.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_canteen_dataset()
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows at {output_path}")
