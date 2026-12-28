import calendar
import datetime as dt
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SA_PUBLIC_HOLIDAYS_2027: Set[dt.date] = {
    dt.date(2027, 1, 1),   # New Year's Day
    dt.date(2027, 3, 21),  # Human Rights Day
    dt.date(2027, 3, 22),  # Public Holiday (Observed)
    dt.date(2027, 3, 26),  # Good Friday
    dt.date(2027, 3, 29),  # Family Day
    dt.date(2027, 4, 27),  # Freedom Day
    dt.date(2027, 5, 1),   # Workers' Day
    dt.date(2027, 6, 16),  # Youth Day
    dt.date(2027, 8, 9),   # National Women's Day
    dt.date(2027, 9, 24),  # Heritage Day
    dt.date(2027, 12, 16), # Day of Reconciliation
    dt.date(2027, 12, 25), # Christmas Day
    dt.date(2027, 12, 26), # Day of Goodwill
}

SHIFT_HOURS = 9.0
BASELINE_STAFF = 14        # 10 attendants + 4 drivers
BASELINE_OT_FORTNIGHT = 600.0
BASELINE_OT_SHIFTS = 145
HOURS_PER_MONTH_REF = 45.0 * 52.0 / 12.0  # 195.0


def format_zar(amount: float) -> str:
    return f"R {amount:,.0f}"


def is_peak(d: dt.date) -> bool:
    """Peak days: every Tuesday, the 15th, and 25th through 2nd."""
    last_day = calendar.monthrange(d.year, d.month)[1]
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
        # Proportionally scale down if even zero-rest couldn't hit need
        ratio = total_work_slots / max(total_need, 1e-9)
        return np.clip(target_need * ratio, 0.0, float(staff))

    spare = total_work_slots - total_need
    avail = target_need.copy()
    room = np.maximum(0.0, float(staff) - avail)
    total_room = float(room.sum())
    if total_room > 0:
        avail += np.minimum(room, spare * (room / total_room))
    return np.clip(avail, 0.0, float(staff))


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

    needed_att = np.where(peak_flags, 2 * peak_p + normal_n, 3 * normal_n).astype(float)
    needed_drv = np.full(days_in_month, 3.0, dtype=float)

    leave_frac = leave_pct / 100.0
    total_att_leave = leave_frac * attendants * (5.0 / 7.0) * days_in_month
    att_leave_daily = _distribute_leave_days(dates, total_att_leave, block_25_to_2)

    if rest_model.startswith("Fixed"):
        avail_att_raw = np.full(days_in_month, attendants * (5.0 / 7.0), dtype=float)
    else:
        avail_att_raw = _flexible_available_before_leave(attendants, needed_att)

    avail_att = np.maximum(0.0, avail_att_raw - att_leave_daily)
    shortfall_att = np.maximum(0.0, needed_att - avail_att)

    # Allocate monthly OT shifts to the largest shortfalls first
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

    unfilled_att = np.maximum(0.0, shortfall_att - ot_used)
    unfilled_att = np.where(unfilled_att < 0.01, 0.0, unfilled_att)

    avail_drv = np.full(days_in_month, drivers * (5.0 / 7.0) * (1.0 - leave_frac), dtype=float)
    drv_short = np.maximum(0.0, needed_drv - avail_drv)
    drv_short = np.where(drv_short < 0.01, 0.0, drv_short)

    hourly_rate = salary / HOURS_PER_MONTH_REF
    ot_mults = np.where(sun_or_ph, 2.0, 1.5)
    ot_cost_daily = ot_used * SHIFT_HOURS * hourly_rate * ot_mults
    total_ot_cost = float(ot_cost_daily.sum())
    scenario_cost = (attendants + drivers) * salary + total_ot_cost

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
            "needed": needed_att,
            "available": np.round(avail_att, 2),
            "avail_plus_ot": np.round(avail_att + ot_used, 2),
            "shortfall": np.round(shortfall_att, 2),
            "overtime": np.round(ot_used, 2),
            "unfilled": np.round(unfilled_att, 2),
            "driver_short": np.round(drv_short, 2),
            "ot_cost": np.round(ot_cost_daily, 2),
        }
    )

    summary = {
        "peak_days": int(peak_flags.sum()),
        "needed_shifts": float(needed_att.sum()),
        "ot_used": float(ot_used.sum()),
        "unfilled_shifts": float(unfilled_att.sum()),
        "driver_shifts_short": float(drv_short.sum()),
        "ot_hrs_per_att_wk": ot_hours_per_att_per_week,
        "scenario_cost": scenario_cost,
        "ot_cost": total_ot_cost,
        "hourly_rate": hourly_rate,
    }
    return df, summary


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


def main() -> None:
    st.set_page_config(page_title="Forecourt Staffing What-If", layout="wide")
    _init_state()

    st.title("Forecourt Staffing What-If")
    st.caption("24/7 South African filling-station capacity, BCEA 45h/week guardrails, and overtime cost comparison.")

    with st.sidebar:
        st.header("Presets")
        c1, c2 = st.columns(2)
        c1.button("Show today", on_click=_apply_today_preset, use_container_width=True)
        c2.button("Show proposed plan", on_click=_apply_proposed_preset, use_container_width=True)

        st.header("Controls")
        year = st.selectbox("Year", options=[2026, 2027, 2028], key="year")
        month = st.selectbox(
            "Month",
            options=list(range(1, 13)),
            format_func=lambda m: calendar.month_name[m],
            key="month",
        )
        attendants = st.slider("Attendants on staff", 8, 30, key="attendants")
        drivers = st.slider("Drivers on staff", 3, 8, key="drivers")
        normal_n = st.slider("Attendants per shift, normal day (N)", 2, 6, key="normal_n")
        peak_p = st.slider("Attendants per shift, peak day (P)", 3, 8, key="peak_p")
        leave_pct = st.slider("Leave and absence allowance (%)", 0, 20, key="leave_pct")
        ot_shifts_cap = st.slider("Overtime shifts allowed per month", 0, 250, key="ot_shifts_cap")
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

    # Headline KPIs
    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("Peak days", f"{summary['peak_days']}")
    m2.metric("Shifts needed", f"{summary['needed_shifts']:.0f}")
    m3.metric("OT shifts used", f"{summary['ot_used']:.1f}")
    unfilled_val = summary["unfilled_shifts"]
    m4.metric("Shifts short (unfilled)", f"{unfilled_val:.1f}")
    if unfilled_val > 0:
        m4.markdown(":red[Unfilled shifts above 0]")
    m5.metric("Driver shifts short", f"{summary['driver_shifts_short']:.1f}")
    ot_wk = summary["ot_hrs_per_att_wk"]
    m6.metric("OT hrs / attendant / wk", f"{ot_wk:.1f}h")
    if ot_wk > 10.0:
        m6.markdown(":red[Exceeds 10h/wk BCEA limit]")
    m7.metric(
        "Monthly cost vs today",
        format_zar(summary["scenario_cost"]),
        delta=f"{delta_cost:+,.0f}".replace("+", "+R ").replace("-", "-R "),
        delta_color="inverse",
    )

    # Main Plotly chart
    st.subheader("Where the gaps are")
    normal_df = df[~df["is_peak"]]
    peak_df = df[df["is_peak"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=normal_df["day"],
            y=normal_df["needed"],
            name="Needed (Normal)",
            marker_color="#7CC6FE",
            customdata=normal_df["weekday"],
            hovertemplate="Day %{x} (%{customdata})<br>Needed: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=peak_df["day"],
            y=peak_df["needed"],
            name="Needed (Peak)",
            marker_color="#F59E0B",
            customdata=peak_df["weekday"],
            hovertemplate="Day %{x} (%{customdata})<br>Needed: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["day"],
            y=df["unfilled"],
            name="Shifts short (unfilled)",
            marker_color="#DC2626",
            customdata=df["weekday"],
            hovertemplate="Day %{x} (%{customdata})<br>Unfilled: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["day"],
            y=df["available"],
            name="Staff available",
            mode="lines",
            line=dict(color="#111827", width=2.5, shape="hv"),
            customdata=df["weekday"],
            hovertemplate="Day %{x} (%{customdata})<br>Available: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["day"],
            y=df["avail_plus_ot"],
            name="Available + overtime",
            mode="lines",
            line=dict(color="#16A34A", width=2, dash="dash", shape="hv"),
            customdata=df["weekday"],
            hovertemplate="Day %{x} (%{customdata})<br>Avail + OT: %{y:.1f}<extra></extra>",
        )
    )
    today_line = BASELINE_STAFF * (5.0 / 7.0) * (1.0 - leave_pct / 100.0) + (BASELINE_OT_SHIFTS / len(df))
    fig.add_trace(
        go.Scatter(
            x=df["day"],
            y=np.full(len(df), today_line),
            name="Today: 10 staff + today's overtime",
            mode="lines",
            line=dict(color="#6B7280", width=2, dash="dot"),
            hovertemplate="Today proxy: %{y:.1f} shifts/day<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Day of month",
        yaxis_title="Shifts",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=440,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Cost comparison bar chart
    st.subheader("Monthly cost comparison")
    cost_fig = go.Figure(
        go.Bar(
            x=["Today", "This scenario"],
            y=[today_cost, summary["scenario_cost"]],
            text=[format_zar(today_cost), format_zar(summary["scenario_cost"])],
            textposition="auto",
            marker_color=["#6B7280", "#2563EB" if delta_cost <= 0 else "#DC2626"],
        )
    )
    cost_fig.update_layout(yaxis_title="ZAR (R)", height=300)
    st.plotly_chart(cost_fig, use_container_width=True)

    # Short days table
    st.subheader("Short days")
    short_days = df[df["unfilled"] > 0][
        ["date", "weekday", "peak", "needed", "available", "overtime", "unfilled"]
    ].copy()
    if short_days.empty:
        st.success("No short days")
    else:
        short_days["date"] = short_days["date"].astype(str)
        styled = short_days.style.applymap(
            lambda _: "background-color: #FEE2E2; color: #991B1B; font-weight: 600;",
            subset=["unfilled"],
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

    # Plain-English explanation
    with st.expander("How this works"):
        st.markdown(
            """
            - **Shifts (9 hours each):** Early `06:00–15:00`, Late `13:00–22:00`, Night `21:00–06:00`. Five shifts per week equals **45 hours**, with two consecutive rest days.
            - **Peak days:** Every Tuesday, the **15th**, **25th through 2nd**, and South African public holidays. On peak days we target **P** attendants on Early and Late, and **N** on Night; on normal days we target **N** on every shift.
            - **Drivers:** 1 driver on every shift, every day (3 driver shifts per day).
            - **Overtime & pay:** Overtime is paid at **1.5×** Monday–Saturday and **2×** on Sundays and public holidays, with a **10 hours/person/week** BCEA guideline.
            - **Leave blocking:** Turning on *Block annual leave 25th–2nd* keeps planned leave off busy pay/month-end periods and spreads it across the rest of the month.
            """
        )


if __name__ == "__main__":
    main()
