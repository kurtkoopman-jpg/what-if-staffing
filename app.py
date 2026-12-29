import calendar
import datetime as dt
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SA_PUBLIC_HOLIDAYS_2027: Set[dt.date] = {
    dt.date(2027, 1, 1),    # New Year's Day
    dt.date(2027, 3, 21),   # Human Rights Day
    dt.date(2027, 3, 22),   # Public Holiday (Observed)
    dt.date(2027, 3, 26),   # Good Friday
    dt.date(2027, 3, 29),   # Family Day
    dt.date(2027, 4, 27),   # Freedom Day
    dt.date(2027, 5, 1),    # Workers' Day
    dt.date(2027, 6, 16),   # Youth Day
    dt.date(2027, 8, 9),    # National Women's Day
    dt.date(2027, 9, 24),   # Heritage Day
    dt.date(2027, 12, 16),  # Day of Reconciliation
    dt.date(2027, 12, 25),  # Christmas Day
    dt.date(2027, 12, 26),  # Day of Goodwill
}

SHIFT_HOURS = 9.0
BASELINE_STAFF = 14         # 10 attendants + 4 drivers
BASELINE_OT_FORTNIGHT = 600.0
BASELINE_OT_SHIFTS = 145
HOURS_PER_MONTH_REF = 45.0 * 52.0 / 12.0  # 195.0


def format_zar(amount: float) -> str:
    return f"R {amount:,.0f}"


def format_delta_zar(delta: float) -> str:
    sign = "+" if delta > 0 else "-" if delta < 0 else ""
    return f"{sign}R {abs(delta):,.0f}"


def is_peak(d: dt.date) -> bool:
    """Peak days: every Tuesday, the 15th, 25th through 2nd, and SA public holidays."""
    in_month_end_window = d.day >= 25 or d.day <= 2
    in_mid_month_peak = d.day == 15
    is_tuesday = d.weekday() == 1
    return bool(is_tuesday or in_mid_month_peak or in_month_end_window or d in SA_PUBLIC_HOLIDAYS_2027)


def _distribute_leave_days(
    dates: List[dt.date],
    total_leave_days: float,
    block_25_to_2: bool,
) -> np.ndarray:
    n = len(dates)
    leave = np.zeros(n, dtype=float)
    if total_leave_days <= 0:
        return leave

    if block_25_to_2:
        eligible = [i for i, d in enumerate(dates) if not (d.day >= 25 or d.day <= 2)]
        if not eligible:
            eligible = list(range(n))
    else:
        eligible = list(range(n))

    share = total_leave_days / len(eligible)
    for i in eligible:
        leave[i] = share
    return leave


def _flexible_available_before_leave(
    staff: int,
    needed: np.ndarray,
) -> np.ndarray:
    """Place total rest days on quietest days so spare staff level above need."""
    n = len(needed)
    if staff <= 0:
        return np.zeros(n, dtype=float)

    total_rest_days = staff * (2.0 / 7.0) * n
    total_work_slots = staff * n - total_rest_days
    target_need = np.minimum(needed.astype(float), float(staff))
    total_need = float(target_need.sum())

    if total_work_slots <= total_need:
        ratio = total_work_slots / max(total_need, 1e-9)
        return np.clip(target_need * ratio, 0.0, float(staff))

    spare = total_work_slots - total_need
    avail = target_need.copy()
    room = np.maximum(0.0, float(staff) - avail)
    total_room = float(room.sum())
    if total_room > 0:
        avail += np.minimum(room, spare * (room / total_room))
    return np.clip(avail, 0.0, float(staff))


def _largest_remainder_round(values: np.ndarray) -> np.ndarray:
    """Round daily floats to whole shifts while preserving the monthly sum."""
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=int)
    floors = np.floor(np.maximum(values, 0.0) + 1e-9).astype(int)
    target_sum = int(round(float(np.maximum(values, 0.0).sum())))
    rem_shifts = target_sum - int(floors.sum())
    if rem_shifts > 0:
        fracs = np.maximum(values, 0.0) - floors
        order = np.argsort(-fracs, kind="mergesort")
        for idx in order[:rem_shifts]:
            floors[idx] += 1
    elif rem_shifts < 0:
        fracs = np.maximum(values, 0.0) - floors
        order = np.argsort(fracs, kind="mergesort")
        for idx in order[: abs(rem_shifts)]:
            if floors[idx] > 0:
                floors[idx] -= 1
    return floors


def build_month(
    year: int,
    month: int,
    attendants: int,
    drivers: int,
    normal_n: int,
    peak_p: int,
    leave_pct: float,
    ot_shifts_cap: int,
    salary: float,
    block_25_to_2: bool,
    rest_model: str,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    days_in_month = calendar.monthrange(year, month)[1]
    dates = [dt.date(year, month, day) for day in range(1, days_in_month + 1)]
    peak_flags = np.array([is_peak(d) for d in dates], dtype=bool)
    sun_or_ph = np.array([(d.weekday() == 6) or (d in SA_PUBLIC_HOLIDAYS_2027) for d in dates], dtype=bool)

    target_early_att = np.where(peak_flags, peak_p, normal_n).astype(int)
    target_late_att = np.where(peak_flags, peak_p, normal_n).astype(int)
    target_night_att = np.full(days_in_month, int(normal_n), dtype=int)
    needed_att = (target_early_att + target_late_att + target_night_att).astype(float)

    leave_frac = leave_pct / 100.0
    total_att_leave = leave_frac * attendants * (5.0 / 7.0) * days_in_month
    att_leave_daily = _distribute_leave_days(dates, total_att_leave, block_25_to_2)

    if rest_model.startswith("Fixed"):
        avail_att_raw = np.full(days_in_month, attendants * (5.0 / 7.0), dtype=float)
    else:
        avail_att_raw = _flexible_available_before_leave(attendants, needed_att)

    avail_att = np.maximum(0.0, avail_att_raw - att_leave_daily)
    shortfall_att = np.maximum(0.0, needed_att - avail_att)

    ot_used = np.zeros(days_in_month, dtype=float)
    remaining_ot = float(max(0, ot_shifts_cap))
    if remaining_ot > 0 and shortfall_att.sum() > 0:
        order = np.argsort(-shortfall_att)
        for idx in order:
            if remaining_ot <= 0:
                break
            alloc = min(shortfall_att[idx], remaining_ot)
            ot_used[idx] = alloc
            remaining_ot -= alloc

    covered_att = avail_att + ot_used
    unfilled_att = np.maximum(0.0, needed_att - covered_att)
    unfilled_att = np.where(unfilled_att < 0.01, 0.0, unfilled_att)

    covered_int = _largest_remainder_round(covered_att)
    att_early = np.zeros(days_in_month, dtype=int)
    att_late = np.zeros(days_in_month, dtype=int)
    att_night = np.zeros(days_in_month, dtype=int)

    for i in range(days_in_month):
        targets = [int(target_early_att[i]), int(target_late_att[i]), int(target_night_att[i])]
        rem = int(covered_int[i])
        alloc = [0, 0, 0]
        for s in range(3):
            take = min(targets[s], rem)
            alloc[s] = take
            rem -= take
        s = 0
        while rem > 0:
            alloc[s % 3] += 1
            rem -= 1
            s += 1
        att_early[i], att_late[i], att_night[i] = alloc

    covered_whole_sum = att_early + att_late + att_night
    unfilled_whole = np.maximum(0, needed_att.astype(int) - covered_whole_sum)

    avail_drv_daily = float(drivers * (5.0 / 7.0) * (1.0 - leave_frac))
    drv_covered_day = int(np.rint(avail_drv_daily))
    drv_short_daily = np.maximum(0.0, 3.0 - avail_drv_daily)
    drv_short_daily = np.where(drv_short_daily < 0.01, 0.0, drv_short_daily)

    hourly_rate = salary / HOURS_PER_MONTH_REF
    ot_mults = np.where(sun_or_ph, 2.0, 1.5)
    ot_cost_daily = ot_used * SHIFT_HOURS * hourly_rate * ot_mults
    total_ot_cost = float(ot_cost_daily.sum())
    base_cost = float((attendants + drivers) * salary)
    scenario_cost = base_cost + total_ot_cost

    weeks_in_month = days_in_month / 7.0
    ot_hours_per_att_per_week = (
        float(ot_used.sum()) * SHIFT_HOURS / attendants / weeks_in_month
        if attendants > 0
        else 0.0
    )

    df = pd.DataFrame(
        {
            "date": dates,
            "day": [d.day for d in dates],
            "weekday": [d.strftime("%a") for d in dates],
            "peak": np.where(peak_flags, "Peak", "Normal"),
            "is_peak": peak_flags,
            "needed": needed_att.astype(int),
            "base_avail": np.round(avail_att_raw, 1),
            "leave_ded": np.round(att_leave_daily, 1),
            "available": np.round(avail_att, 1),
            "avail_plus_ot": np.round(covered_att, 1),
            "filled_whole": covered_whole_sum,
            "shortfall": np.round(shortfall_att, 1),
            "overtime": np.round(ot_used, 1),
            "unfilled": np.round(unfilled_att, 1),
            "unfilled_whole": unfilled_whole,
            "target_early": target_early_att,
            "target_late": target_late_att,
            "target_night": target_night_att,
            "att_early": att_early,
            "att_late": att_late,
            "att_night": att_night,
            "drv_covered_day": np.full(days_in_month, drv_covered_day, dtype=int),
            "driver_short": np.round(drv_short_daily, 1),
            "ot_cost": np.round(ot_cost_daily, 2),
        }
    )

    summary = {
        "peak_days": int(peak_flags.sum()),
        "normal_days": int((~peak_flags).sum()),
        "needed_shifts": float(needed_att.sum()),
        "base_avail_shifts": float(avail_att_raw.sum()),
        "leave_shifts": float(att_leave_daily.sum()),
        "ot_used": float(ot_used.sum()),
        "filled_shifts": float(covered_whole_sum.sum()),
        "unfilled_shifts": float(unfilled_whole.sum()),
        "driver_shifts_short": float(drv_short_daily.sum()),
        "ot_hrs_per_att_wk": ot_hours_per_att_per_week,
        "base_cost": base_cost,
        "scenario_cost": scenario_cost,
        "ot_cost": total_ot_cost,
        "hourly_rate": hourly_rate,
    }
    return df, summary


def build_proposed_roster(
    df: pd.DataFrame,
    attendants: int,
    drivers: int,
    ot_shifts_cap: int,
    rest_model: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a person-by-day proposed roster following the active model and rules."""
    dates = list(df["date"])
    n_days = len(dates)
    col_labels = [f"{d.day:02d} ({d.strftime('%a')})" for d in dates]
    peak_flags = list(df["is_peak"])

    def _schedule_pool(
        count: int,
        prefix: str,
        target_e: List[int],
        target_l: List[int],
        target_n: List[int],
        ot_budget: int,
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, object]], int]:
        if count <= 0:
            return [], [], ot_budget

        # Build base working matrix: True = available, False = Rest
        is_working = np.ones((count, n_days), dtype=bool)
        if rest_model.startswith("Fixed"):
            for e in range(count):
                rest_start = e % 7
                rest_days = {rest_start, (rest_start + 1) % 7}
                for di, d in enumerate(dates):
                    if d.weekday() in rest_days:
                        is_working[e, di] = False
        else:
            # Flexible: put 2 rest days/week on normal (non-peak) days where possible
            # Group by ISO week
            week_buckets: Dict[Tuple[int, int], List[int]] = {}
            for di, d in enumerate(dates):
                iso = d.isocalendar()
                week_buckets.setdefault((iso[0], iso[1]), []).append(di)

            for _, day_idxs in week_buckets.items():
                normal_idxs = [i for i in day_idxs if not peak_flags[i]]
                peak_idxs = [i for i in day_idxs if peak_flags[i]]
                # Prefer normal days first, staggered across staff
                for e in range(count):
                    pool = normal_idxs[e % max(1, len(normal_idxs)):] + normal_idxs[:e % max(1, len(normal_idxs))]
                    pool += peak_idxs[e % max(1, len(peak_idxs)):] + peak_idxs[:e % max(1, len(peak_idxs))]
                    rest_quota = 2 if len(day_idxs) >= 5 else 1
                    for r_idx in pool[:rest_quota]:
                        is_working[e, r_idx] = False

        grid = [["R" for _ in range(n_days)] for _ in range(count)]
        normal_shifts_done = np.zeros(count, dtype=int)
        ot_shifts_done = np.zeros(count, dtype=int)
        rem_ot = int(max(0, ot_budget))

        # First pass: assign normal working staff to E / L / N up to target
        for di in range(n_days):
            avail_staff = [e for e in range(count) if is_working[e, di]]
            # Fair rotation: fewest shifts worked so far first
            avail_staff.sort(key=lambda e: (normal_shifts_done[e], (e + di) % max(1, count)))
            need_e, need_l, need_n = target_e[di], target_l[di], target_n[di]
            used = set()

            for code, need_cnt in (("E", need_e), ("L", need_l), ("N", need_n)):
                assigned = 0
                for e in avail_staff:
                    if e in used:
                        continue
                    if assigned >= need_cnt:
                        break
                    grid[e][di] = code
                    normal_shifts_done[e] += 1
                    used.add(e)
                    assigned += 1

            # Any remaining working staff beyond target show as "S" (Spare / Standby)
            for e in avail_staff:
                if e not in used:
                    grid[e][di] = "S"

        # Second pass: allocate OT on peak/shortfall days first, pulling resting workers
        day_shortfalls = []
        for di in range(n_days):
            have_e = sum(1 for e in range(count) if grid[e][di] == "E")
            have_l = sum(1 for e in range(count) if grid[e][di] == "L")
            have_n = sum(1 for e in range(count) if grid[e][di] == "N")
            gap = max(0, target_e[di] - have_e) + max(0, target_l[di] - have_l) + max(0, target_n[di] - have_n)
            if gap > 0:
                day_shortfalls.append((gap, 1 if peak_flags[di] else 0, di))

        day_shortfalls.sort(key=lambda x: (-x[0], -x[1], x[2]))

        for _, _, di in day_shortfalls:
            if rem_ot <= 0:
                break
            for code, need_cnt in (("E", target_e[di]), ("L", target_l[di]), ("N", target_n[di])):
                have_cnt = sum(1 for e in range(count) if grid[e][di].startswith(code))
                short_here = need_cnt - have_cnt
                while short_here > 0 and rem_ot > 0:
                    resting = [e for e in range(count) if grid[e][di] == "R"]
                    if not resting:
                        break
                    resting.sort(key=lambda e: (ot_shifts_done[e], normal_shifts_done[e]))
                    chosen = resting[0]
                    grid[chosen][di] = f"{code}*"
                    ot_shifts_done[chosen] += 1
                    rem_ot -= 1
                    short_here -= 1

        roster_rows = []
        summary_rows = []
        for e in range(count):
            name = f"{prefix} {e + 1:02d}"
            row: Dict[str, str] = {"Employee": name, "Role": prefix}
            for di, lbl in enumerate(col_labels):
                row[lbl] = grid[e][di]
            roster_rows.append(row)

            rest_cnt = sum(1 for c in grid[e] if c == "R")
            spare_cnt = sum(1 for c in grid[e] if c == "S")
            norm_cnt = int(normal_shifts_done[e])
            ot_cnt = int(ot_shifts_done[e])
            total_hrs = (norm_cnt + spare_cnt + ot_cnt) * SHIFT_HOURS
            summary_rows.append(
                {
                    "Employee": name,
                    "Role": prefix,
                    "Normal Shifts": norm_cnt,
                    "Spare / Standby": spare_cnt,
                    "OT Shifts (*)": ot_cnt,
                    "Rest Days": rest_cnt,
                    "Total Hours": total_hrs,
                }
            )
        return roster_rows, summary_rows, rem_ot

    att_roster, att_sum, rem_after_att = _schedule_pool(
        attendants,
        "Attendant",
        [int(x) for x in df["target_early"]],
        [int(x) for x in df["target_late"]],
        [int(x) for x in df["target_night"]],
        ot_shifts_cap,
    )
    drv_roster, drv_sum, _ = _schedule_pool(
        drivers,
        "Driver",
        [1] * n_days,
        [1] * n_days,
        [1] * n_days,
        rem_after_att,
    )

    return pd.DataFrame(att_roster + drv_roster), pd.DataFrame(att_sum + drv_sum)


def cost_today(year: int, month: int, salary: float) -> float:
    days_in_month = calendar.monthrange(year, month)[1]
    dates = [dt.date(year, month, day) for day in range(1, days_in_month + 1)]
    sun_or_ph_share = sum(
        1 for d in dates if (d.weekday() == 6) or (d in SA_PUBLIC_HOLIDAYS_2027)
    ) / days_in_month

    hourly_rate = salary / HOURS_PER_MONTH_REF
    blended_rate = 1.5 + 0.5 * sun_or_ph_share
    ot_hours_today = BASELINE_OT_FORTNIGHT * (365.0 / 12.0 / 14.0)
    return BASELINE_STAFF * salary + ot_hours_today * hourly_rate * blended_rate


def _init_state() -> None:
    defaults = {
        "year": 2027,
        "month": 1,
        "attendants": 10,
        "drivers": 4,
        "normal_n": 4,
        "peak_p": 6,
        "leave_pct": 10,
        "ot_shifts_cap": BASELINE_OT_SHIFTS,
        "salary": 5000,
        "block_25_to_2": False,
        "rest_model": "Fixed weekly rest days (realistic)",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_today_preset() -> None:
    st.session_state.attendants = 10
    st.session_state.drivers = 4
    st.session_state.ot_shifts_cap = BASELINE_OT_SHIFTS
    st.session_state.block_25_to_2 = False


def _apply_proposed_preset() -> None:
    st.session_state.attendants = 23
    st.session_state.drivers = 5
    st.session_state.ot_shifts_cap = 0
    st.session_state.block_25_to_2 = True


def _apply_lean_saving_preset() -> None:
    st.session_state.attendants = 18
    st.session_state.drivers = 4
    st.session_state.ot_shifts_cap = 40
    st.session_state.block_25_to_2 = True


def main() -> None:
    st.set_page_config(page_title="Forecourt Staffing What-If", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem;}
        div[data-testid="stMetric"] {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 12px 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    _init_state()

    st.title("Forecourt Staffing What-If")
    st.caption("Plain-English capacity & cost check for a 24/7 South African filling station (9-hour shifts, 45h/week cap).")

    with st.sidebar:
        st.header("Quick Presets")
        p1, p2 = st.columns(2)
        p1.button("Show today", on_click=_apply_today_preset, use_container_width=True)
        p2.button("Full buffer", on_click=_apply_proposed_preset, use_container_width=True)
        st.button("Lean saving (18+4, 40 OT)", on_click=_apply_lean_saving_preset, use_container_width=True)

        st.divider()
        st.header("Inputs")
        year = st.selectbox("Year", options=[2026, 2027, 2028], key="year")
        month = st.selectbox(
            "Month",
            options=list(range(1, 13)),
            format_func=lambda m: calendar.month_name[m],
            key="month",
        )
        attendants = st.slider("Attendants on staff", 8, 30, key="attendants")
        drivers = st.slider("Drivers on staff", 3, 8, key="drivers")
        normal_n = st.slider("Normal day crew / shift (N)", 2, 6, key="normal_n")
        peak_p = st.slider("Peak day crew / shift (P)", 2, 8, key="peak_p")
        st.caption(
            f"Daily targets: Normal = {3*normal_n} shifts ({normal_n}/shift) · "
            f"Peak = {2*peak_p+normal_n} shifts ({peak_p},{peak_p},{normal_n})"
        )
        leave_pct = st.slider("Leave & absence allowance (%)", 0, 20, key="leave_pct")
        ot_shifts_cap = st.slider("Max overtime shifts / month", 0, 250, key="ot_shifts_cap")
        salary = st.number_input("Monthly salary (R)", min_value=1000, max_value=50000, step=500, key="salary")
        block_25_to_2 = st.checkbox("Block annual leave 25th–2nd", key="block_25_to_2")
        rest_model = st.radio(
            "Rest-day model",
            options=[
                "Fixed weekly rest days (realistic)",
                "Flexible (rest moved to quiet days)",
            ],
            key="rest_model",
        )

    df, summary = build_month(
        year=year,
        month=month,
        attendants=attendants,
        drivers=drivers,
        normal_n=normal_n,
        peak_p=peak_p,
        leave_pct=float(leave_pct),
        ot_shifts_cap=ot_shifts_cap,
        salary=float(salary),
        block_25_to_2=block_25_to_2,
        rest_model=rest_model,
    )
    today_cost = cost_today(year, month, float(salary))
    delta_cost = summary["scenario_cost"] - today_cost
    unfilled_val = summary["unfilled_shifts"]
    ot_wk = summary["ot_hrs_per_att_wk"]

    if unfilled_val == 0 and delta_cost <= 0:
        st.success(f"Covers every shift and saves {format_zar(abs(delta_cost))} vs today.")
    elif unfilled_val == 0 and delta_cost > 0:
        st.info(f"Covers every shift (zero unfilled), but costs {format_zar(delta_cost)} more than today.")
    else:
        st.warning(f"Still {unfilled_val:.0f} attendant shifts short this month ({format_delta_zar(delta_cost)} vs today).")

    r1 = st.columns(4)
    r1[0].metric("Peak days", f"{summary['peak_days']}")
    r1[1].metric("Shifts needed", f"{summary['needed_shifts']:.0f}")
    r1[2].metric("Shifts short", f"{unfilled_val:.0f}", delta="OK" if unfilled_val == 0 else "Action needed", delta_color="off")
    r1[3].metric("Driver shifts short", f"{summary['driver_shifts_short']:.0f}")

    r2 = st.columns(3)
    r2[0].metric("Overtime shifts used", f"{summary['ot_used']:.0f}")
    r2[1].metric(
        "OT hrs / attendant / wk",
        f"{ot_wk:.1f}h",
        delta="Over 10h BCEA limit" if ot_wk > 10.0 else "Within 10h limit",
        delta_color="inverse" if ot_wk > 10.0 else "off",
    )
    r2[2].metric(
        "Monthly cost vs today",
        format_zar(summary["scenario_cost"]),
        delta=format_delta_zar(delta_cost),
        delta_color="inverse",
    )

    tab_chart, tab_days, tab_roster, tab_cost, tab_table = st.tabs(
        ["Daily gaps chart", "Day-by-day shifts", "Proposed roster", "Cost breakdown", "Short days table"]
    )

    with tab_chart:
        normal_df = df[~df["is_peak"]]
        peak_df = df[df["is_peak"]]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=normal_df["day"],
                y=normal_df["needed"],
                name="Needed (Normal)",
                marker_color="#93C5FD",
                customdata=normal_df["weekday"],
                hovertemplate="Day %{x} (%{customdata}) — Normal<br>Needed: %{y}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                x=peak_df["day"],
                y=peak_df["needed"],
                name="Needed (Peak)",
                marker_color="#F59E0B",
                customdata=peak_df["weekday"],
                hovertemplate="Day %{x} (%{customdata}) — Peak<br>Needed: %{y}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                x=df["day"],
                y=df["unfilled_whole"],
                name="Shifts short (unfilled)",
                marker_color="#DC2626",
                customdata=df["weekday"],
                hovertemplate="Day %{x} (%{customdata})<br>Short: %{y}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["day"],
                y=df["filled_whole"],
                name="Shifts filled (incl. OT)",
                mode="lines",
                line=dict(color="#0F172A", width=3, shape="hv"),
            )
        )
        fig.update_layout(
            barmode="overlay",
            xaxis=dict(title="Day of month", dtick=1),
            yaxis_title="Shifts / day",
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
            height=450,
            margin=dict(t=70, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab_days:
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Needed", f"{summary['needed_shifts']:.0f}")
        b2.metric("Base avail", f"{summary['base_avail_shifts']:.0f}")
        b3.metric("Less leave", f"-{summary['leave_shifts']:.0f}")
        b4.metric("Plus OT", f"+{summary['ot_used']:.0f}")
        b5.metric("Shifts filled", f"{summary['filled_shifts']:.0f}")

        st.caption(
            f"Needed formula: {summary['normal_days']} normal days × (3×{normal_n}={3*normal_n}) + "
            f"{summary['peak_days']} peak days × (2×{peak_p}+{normal_n}={2*peak_p+normal_n}). "
            f"Filled = Base avail − Leave + OT."
        )

        shift_fig = go.Figure()
        shift_fig.add_trace(go.Bar(x=df["day"], y=df["att_early"], name="Early (06–15)", marker_color="#3B82F6"))
        shift_fig.add_trace(go.Bar(x=df["day"], y=df["att_late"], name="Late (13–22)", marker_color="#F59E0B"))
        shift_fig.add_trace(go.Bar(x=df["day"], y=df["att_night"], name="Night (21–06)", marker_color="#1E293B"))
        shift_fig.update_layout(
            barmode="group",
            xaxis=dict(title="Day of month", dtick=1),
            yaxis_title="Attendants on shift (whole people)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            height=340,
        )
        st.plotly_chart(shift_fig, use_container_width=True)

        day_view = pd.DataFrame(
            {
                "Date": df["date"].astype(str),
                "Day": df["weekday"],
                "Type": df["peak"],
                "Early": [f"{a} / {t}" for a, t in zip(df["att_early"], df["target_early"])],
                "Late": [f"{a} / {t}" for a, t in zip(df["att_late"], df["target_late"])],
                "Night": [f"{a} / {t}" for a, t in zip(df["att_night"], df["target_night"])],
                "Drivers": [f"{d} / 3" for d in df["drv_covered_day"]],
                "Filled": df["filled_whole"],
                "Needed": df["needed"],
                "Short": df["unfilled_whole"],
            }
        )
        styled_days = day_view.style.map(
            lambda v: "background-color: #FEE2E2; color: #991B1B; font-weight: 600;" if int(v) > 0 else "",
            subset=["Short"],
        )
        st.dataframe(styled_days, use_container_width=True, hide_index=True)
        st.download_button(
            "Download day-by-day shifts (CSV)",
            data=day_view.to_csv(index=False).encode("utf-8"),
            file_name=f"day_by_day_shifts_{year}_{month:02d}.csv",
            mime="text/csv",
        )

    with tab_roster:
        roster_df, roster_sum_df = build_proposed_roster(
            df=df,
            attendants=attendants,
            drivers=drivers,
            ot_shifts_cap=ot_shifts_cap,
            rest_model=rest_model,
        )
        st.caption(
            "**Legend:** `E` = Early (06–15) · `L` = Late (13–22) · `N` = Night (21–06) · "
            "`R` = Rest Day · `S` = Spare/Standby · `*` = Overtime shift (e.g. `E*`). "
            f"Active model: **{rest_model}**."
        )

        def _color_roster(val: object) -> str:
            s = str(val)
            if s.endswith("*"):
                return "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"
            if s == "E":
                return "background-color: #DBEAFE; color: #1E3A8A;"
            if s == "L":
                return "background-color: #FEF3C7; color: #92400E;"
            if s == "N":
                return "background-color: #E2E8F0; color: #0F172A;"
            if s == "R":
                return "background-color: #F1F5F9; color: #64748B;"
            if s == "S":
                return "background-color: #DCFCE7; color: #166534;"
            return ""

        day_cols = [c for c in roster_df.columns if c not in ("Employee", "Role")]
        st.dataframe(
            roster_df.style.map(_color_roster, subset=day_cols),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download proposed roster (CSV)",
            data=roster_df.to_csv(index=False).encode("utf-8"),
            file_name=f"proposed_roster_{year}_{month:02d}.csv",
            mime="text/csv",
        )

        st.subheader("Employee hours summary")
        st.dataframe(roster_sum_df, use_container_width=True, hide_index=True)

    with tab_cost:
        c_left, c_right = st.columns([2, 1])
        with c_left:
            cost_fig = go.Figure()
            cost_fig.add_trace(
                go.Bar(
                    name="Base salaries",
                    x=["Today (14 staff)", "This scenario"],
                    y=[BASELINE_STAFF * salary, summary["base_cost"]],
                    marker_color="#334155",
                )
            )
            cost_fig.add_trace(
                go.Bar(
                    name="Overtime pay",
                    x=["Today (est.)", "This scenario"],
                    y=[max(0.0, today_cost - BASELINE_STAFF * salary), summary["ot_cost"]],
                    marker_color="#F59E0B",
                )
            )
            cost_fig.update_layout(barmode="stack", yaxis_title="ZAR (R) / month", height=340)
            st.plotly_chart(cost_fig, use_container_width=True)
        with c_right:
            st.metric("Today total (est.)", format_zar(today_cost))
            st.metric("Scenario base pay", format_zar(summary["base_cost"]))
            st.metric("Scenario overtime", format_zar(summary["ot_cost"]))
            st.metric("Net difference", format_delta_zar(delta_cost))

    with tab_table:
        short_days = df[df["unfilled_whole"] > 0][
            ["date", "weekday", "peak", "needed", "filled_whole", "overtime", "unfilled_whole"]
        ].rename(columns={"filled_whole": "filled", "unfilled_whole": "short"}).copy()
        if short_days.empty:
            st.success("No short days")
        else:
            short_days["date"] = short_days["date"].astype(str)
            styled = short_days.style.map(
                lambda _: "background-color: #FEE2E2; color: #991B1B; font-weight: 600;",
                subset=["short"],
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)
            st.download_button(
                "Download short days (CSV)",
                data=short_days.to_csv(index=False).encode("utf-8"),
                file_name=f"short_days_{year}_{month:02d}.csv",
                mime="text/csv",
            )

    with st.expander("How this works"):
        st.markdown(
            """
            - **Shifts (9 hours each):** Early `06:00–15:00`, Late `13:00–22:00`, Night `21:00–06:00`. Five shifts per week = **45 hours**, with two consecutive rest days.
            - **Peak days:** Every Tuesday, the **15th**, **25th through 2nd**, and South African public holidays. Peak days target **P** attendants on Early and Late, and **N** on Night; normal days target **N** on every shift.
            - **Drivers:** 1 driver per shift, every day (3 driver shifts/day).
            - **Overtime & pay:** **1.5×** Monday–Saturday and **2×** on Sundays and public holidays, with a **10 hours/person/week** BCEA guideline.
            """
        )


if __name__ == "__main__":
    main()
