import math
import io
import sys
import argparse
import warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import pandas as pd

# Attempt to import Streamlit; fall back to CLI mode if unavailable
try:
    import streamlit as st  # type: ignore
    STREAMLIT_AVAILABLE = True
except ModuleNotFoundError:
    STREAMLIT_AVAILABLE = False
    st = None  # sentinel so we don't accidentally call it

# ----------------------------
# Core Utilities (no Streamlit deps)
# ----------------------------

def monthly_payment(principal: float, apr_percent: float, term_months: int) -> float:
    """Standard amortized monthly payment for principal, APR% and term."""
    r = apr_percent / 100.0 / 12.0
    if r == 0:
        return principal / max(term_months, 1)
    pow_ = (1 + r) ** term_months
    return principal * (r * pow_) / (pow_ - 1)


def simulate(
    principal: float,
    monthly: float,
    apr_percent: float,
    max_months: int = 10_000,
) -> Tuple[int, float, pd.DataFrame]:
    """Simulate month-by-month. Returns (months, total_interest, schedule_df).
    This function is deterministic and independent from UI frameworks.
    """
    r = apr_percent / 100.0 / 12.0
    bal = float(principal)
    months = 0
    total_interest = 0.0
    rows: List[Dict] = []

    while bal > 0 and months < max_months:
        months += 1
        interest = bal * r
        principal_pay = monthly - interest
        if principal_pay <= 0:
            # Payment too small; avoid infinite loop
            warnings.warn(
                "Monthly payment is too small to amortize this loan at the given APR.",
                RuntimeWarning,
            )
            break
        if principal_pay > bal:
            principal_pay = bal
        new_bal = bal - principal_pay
        total_interest += interest
        rows.append(
            {
                "month": months,
                "payment": round(principal_pay + interest, 2),
                "interest": round(interest, 2),
                "principal": round(principal_pay, 2),
                "balance": round(new_bal, 2),
                "year": (months - 1) // 12 + 1,
            }
        )
        bal = new_bal

    df = pd.DataFrame(rows)
    return months, float(total_interest), df


def simulate_horizon(
    principal: float,
    monthly: float,
    apr_percent: float,
    horizon_months: int,
) -> Tuple[int, float, float]:
    """Simulate until horizon; pay remaining balance at horizon plus one month of interest.
    Returns (months, interest_through_horizon_incl_final_interest, balloon_payment).
    """
    r = apr_percent / 100.0 / 12.0
    bal = float(principal)
    months = 0
    interest_acc = 0.0

    for _ in range(horizon_months):
        if bal <= 0:
            break
        months += 1
        interest = bal * r
        principal_pay = monthly - interest
        if principal_pay <= 0:
            warnings.warn(
                "Monthly payment is too small to amortize this loan at the given APR.",
                RuntimeWarning,
            )
            break
        if principal_pay > bal:
            principal_pay = bal
        bal -= principal_pay
        interest_acc += interest

    balloon_interest = 0.0
    balloon_payment = 0.0
    if bal > 0:
        # last month at horizon: add one more month of interest and clear
        balloon_interest = bal * r
        interest_acc += balloon_interest
        months += 1
        balloon_payment = bal
        bal = 0.0

    return months, float(interest_acc), float(balloon_payment)


@dataclass
class ScenarioResult:
    key: str
    name: str
    apr: float
    monthly: float
    months: int
    total_interest: float
    upfront: float
    total_cost: float
    schedule: pd.DataFrame
    horizon_interest: Optional[float] = None
    horizon_total_cost: Optional[float] = None
    balloon_at_horizon: Optional[float] = None


# ----------------------------
# Scenario Builder (shared by UI & CLI)
# ----------------------------

def build_scenarios(
    principal: float,
    current_apr: float,
    current_pmt: float,
    new_apr: float,
    term_years: int,
    refi_fees: float,
    custom_refi_pmt: float,
    payoff_years: Optional[int] = None,
) -> List[ScenarioResult]:
    term_months = term_years * 12
    refi_std_pmt = monthly_payment(principal, new_apr, term_months)

    # Simulations
    months_A, interest_A, sched_A = simulate(principal, current_pmt, current_apr)
    months_B, interest_B, sched_B = simulate(
        principal, refi_std_pmt, new_apr, max_months=term_months + 1
    )
    months_C, interest_C, sched_C = simulate(principal, current_pmt, new_apr)
    months_D, interest_D, sched_D = simulate(principal, custom_refi_pmt, new_apr)

    horizon_months = payoff_years * 12 if payoff_years and payoff_years > 0 else None

    def make_result(
        key: str,
        name: str,
        apr: float,
        monthly: float,
        months: int,
        total_interest: float,
        schedule: pd.DataFrame,
        upfront: float = 0.0,
    ) -> ScenarioResult:
        total_cost = principal + total_interest + (0.0 if key == "A" else upfront)
        res = ScenarioResult(
            key=key,
            name=name,
            apr=apr,
            monthly=monthly,
            months=months,
            total_interest=total_interest,
            upfront=upfront if key != "A" else 0.0,
            total_cost=total_cost,
            schedule=schedule,
        )
        if horizon_months:
            h_months, h_interest, balloon = simulate_horizon(
                principal, monthly, apr, horizon_months
            )
            res.horizon_interest = h_interest
            res.balloon_at_horizon = balloon
            res.horizon_total_cost = principal + h_interest + (
                0.0 if key == "A" else upfront
            )
        return res

    results: List[ScenarioResult] = []
    results.append(
        make_result("A", "A. Current", current_apr, current_pmt, months_A, interest_A, sched_A)
    )
    results.append(
        make_result(
            "B",
            "B. Refi – Standard",
            new_apr,
            refi_std_pmt,
            months_B,
            interest_B,
            sched_B,
            refi_fees,
        )
    )
    results.append(
        make_result(
            "C",
            "C. Refi – Keep Current PMT",
            new_apr,
            current_pmt,
            months_C,
            interest_C,
            sched_C,
            refi_fees,
        )
    )
    results.append(
        make_result(
            "D",
            "D. Refi – Custom PMT",
            new_apr,
            custom_refi_pmt,
            months_D,
            interest_D,
            sched_D,
            refi_fees,
        )
    )

    return results


# ----------------------------
# Streamlit UI (runs only if Streamlit is available)
# ----------------------------

def run_streamlit_app() -> None:
    st.set_page_config(page_title="Refinance Decision Helper", page_icon="🏠", layout="wide")

    st.title("🏠 Refinance Decision Helper")
    st.caption(
        "Compare your current mortgage vs. refinance options. No charts required—pure numbers and tables for fast decisions."
    )

    with st.sidebar:
        st.header("Inputs")
        st.subheader("Current Loan")
        principal = st.number_input(
            "Outstanding Principal ($)",
            min_value=0.0,
            value=2_052_781.83,
            step=1_000.0,
            format="%.2f",
        )
        current_apr = st.number_input(
            "Current APR (%)", min_value=0.0, value=5.375, step=0.001, format="%.3f"
        )
        current_pmt = st.number_input(
            "Current Monthly Payment ($)",
            min_value=0.0,
            value=15_119.22,
            step=100.0,
            format="%.2f",
        )

        st.subheader("Refinance Terms")
        new_apr = st.number_input(
            "New APR (%)", min_value=0.0, value=4.875, step=0.001, format="%.3f"
        )
        term_years = st.number_input("Term (years)", min_value=1, value=30, step=1)
        refi_fees = st.number_input(
            "Upfront Costs (fees; negative = credits) ($)",
            value=-5000.0,
            step=500.0,
            format="%.2f",
        )
        custom_refi_pmt = st.number_input(
            "Custom Refi Monthly ($) — Scenario D",
            min_value=0.0,
            value=20_000.0,
            step=100.0,
            format="%.2f",
        )

        st.subheader("Optional Horizon")
        payoff_years = st.number_input(
            "Plan to fully pay off in N years (optional)",
            min_value=0,
            value=0,
            step=1,
            help="If > 0, we show interest and total cost assuming you clear the loan by this horizon, with a final balloon if needed.",
        )

        calc = st.button("Calculate", type="primary", use_container_width=True)

    if not calc:
        st.info("Enter your numbers on the left and click **Calculate**.")
        return

    results = build_scenarios(
        principal=principal,
        current_apr=current_apr,
        current_pmt=current_pmt,
        new_apr=new_apr,
        term_years=term_years,
        refi_fees=refi_fees,
        custom_refi_pmt=custom_refi_pmt,
        payoff_years=payoff_years if payoff_years > 0 else None,
    )

    # KPIs row
    term_months = term_years * 12
    refi_std_pmt = monthly_payment(principal, new_apr, term_months)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Refi Standard Monthly (B)", f"${refi_std_pmt:,.2f}")
    col2.metric("Monthly Savings vs Current", f"${(current_pmt - refi_std_pmt):,.2f}")
    col3.metric("Fastest Payoff (months)", f"{min(r.months for r in results)}")
    col4.metric("Lowest Total Interest", f"${min(r.total_interest for r in results):,.0f}")

    # Results table
    rows = []
    for r in results:
        rows.append(
            {
                "Scenario": r.name,
                "APR %": r.apr,
                "Monthly $": round(r.monthly, 2),
                "Months": r.months,
                "Total Interest $": round(r.total_interest, 2),
                "Upfront $": round(r.upfront, 2),
                "Total Cost $": round(r.total_cost, 2),
                "Horizon Interest $": (
                    None if r.horizon_interest is None else round(r.horizon_interest, 2)
                ),
                "Horizon Total Cost $": (
                    None if r.horizon_total_cost is None else round(r.horizon_total_cost, 2)
                ),
                "Balloon @ Horizon $": (
                    None if r.balloon_at_horizon is None else round(r.balloon_at_horizon, 2)
                ),
            }
        )

    st.subheader("Results")
    st.dataframe(pd.DataFrame(rows))

    # Downloads: combined schedules and per-scenario CSV
    st.subheader("Download Amortization Schedules")
    opt = st.selectbox(
        "Choose scenario schedule to download",
        [r.name for r in results] + ["All Scenarios (combined)"],
    )

    if opt == "All Scenarios (combined)":
        combined: List[pd.DataFrame] = []
        for r in results:
            df = r.schedule.copy()
            df.insert(0, "scenario", r.name)
            combined.append(df)
        out_df = pd.concat(combined, ignore_index=True)
    else:
        sel = next(r for r in results if r.name == opt)
        out_df = sel.schedule

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name="refinance_schedules.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.caption(
        "All calculations are approximations. Verify with your lender; taxes and deductions are not considered."
    )


# ----------------------------
# CLI App (runs when Streamlit isn't available)
# ----------------------------

def run_cli(args: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Refinance Decision Helper – CLI mode (Streamlit not available)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--principal", type=float, default=2_052_781.83)
    parser.add_argument("--current-apr", type=float, default=5.375)
    parser.add_argument("--current-payment", type=float, default=15_119.22)
    parser.add_argument("--new-apr", type=float, default=4.875)
    parser.add_argument("--term-years", type=int, default=30)
    parser.add_argument("--refi-fees", type=float, default=-5000.0, help="Negative for credits")
    parser.add_argument("--custom-refi-payment", type=float, default=20_000.0)
    parser.add_argument("--payoff-years", type=int, default=0, help="Optional horizon to fully pay off")
    parser.add_argument("--csv-out", type=str, default="", help="Write combined schedules CSV to this path")
    parser.add_argument("--run-tests", action="store_true", help="Run unit tests and exit")

    ns = parser.parse_args(args=args)

    if ns.run_tests:
        _run_tests()
        print("All tests passed.")
        return

    results = build_scenarios(
        principal=ns.principal,
        current_apr=ns.current_apr,
        current_pmt=ns.current_payment,
        new_apr=ns.new_apr,
        term_years=ns.term_years,
        refi_fees=ns.refi_fees,
        custom_refi_pmt=ns.custom_refi_payment,
        payoff_years=ns.payoff_years if ns.payoff_years > 0 else None,
    )

    # Summary table to stdout
    df_rows = []
    for r in results:
        df_rows.append(
            {
                "Scenario": r.name,
                "APR %": r.apr,
                "Monthly $": round(r.monthly, 2),
                "Months": r.months,
                "Total Interest $": round(r.total_interest, 2),
                "Upfront $": round(r.upfront, 2),
                "Total Cost $": round(r.total_cost, 2),
                "Horizon Interest $": (
                    None if r.horizon_interest is None else round(r.horizon_interest, 2)
                ),
                "Horizon Total Cost $": (
                    None if r.horizon_total_cost is None else round(r.horizon_total_cost, 2)
                ),
                "Balloon @ Horizon $": (
                    None if r.balloon_at_horizon is None else round(r.balloon_at_horizon, 2)
                ),
            }
        )
    summary_df = pd.DataFrame(df_rows)
    pd.set_option("display.max_columns", None)
    print("\n=== Refinance Decision Helper (CLI) ===\n")
    print(summary_df.to_string(index=False))

    # Optional CSV export
    if ns.csv_out:
        combined: List[pd.DataFrame] = []
        for r in results:
            df = r.schedule.copy()
            df.insert(0, "scenario", r.name)
            combined.append(df)
        out_df = pd.concat(combined, ignore_index=True)
        out_df.to_csv(ns.csv_out, index=False)
        print(f"\nCombined schedules written to: {ns.csv_out}")


# ----------------------------
# Tests (ALWAYS add when none exist)
# ----------------------------

def _approx_equal(a: float, b: float, tol: float = 1_500.0) -> bool:
    return abs(a - b) <= tol


def _run_tests() -> None:
    """Lightweight correctness checks based on known scenarios from the discussion.
    We use loose tolerances to account for rounding.
    """
    P = 2_052_781.83
    apr_cur = 5.375
    apr_refi = 4.875
    pmt_cur = 15_119.22
    term_months = 30 * 12

    # Monthly payment for standard 30y refi should be ~10863.49
    pmt_refi_std = monthly_payment(P, apr_refi, term_months)
    assert _approx_equal(pmt_refi_std, 10_863.49, tol=2.0), pmt_refi_std

    # Scenario A (current loan): ~210 months, ~1,116,684 interest
    mA, iA, _ = simulate(P, pmt_cur, apr_cur)
    assert mA == 210, mA
    assert _approx_equal(iA, 1_116_684.39, tol=2_000.0), iA

    # Scenario B (refi std): 360 months, ~1,858,075 interest
    mB, iB, _ = simulate(P, pmt_refi_std, apr_refi, max_months=term_months + 1)
    assert mB == 360, mB
    assert _approx_equal(iB, 1_858_075.0, tol=2_000.0), iB

    # Scenario C (refi keep current payment): ~198 months, ~938,123 interest
    mC, iC, _ = simulate(P, pmt_cur, apr_refi)
    assert mC == 198, mC
    assert _approx_equal(iC, 938_123.0, tol=2_000.0), iC

    # Scenario D (refi custom 20k): ~137 months, ~649,501 interest
    mD, iD, _ = simulate(P, 20_000.0, apr_refi)
    assert mD == 137, mD
    assert _approx_equal(iD, 649_501.0, tol=2_000.0), iD


# ----------------------------
# Entrypoint
# ----------------------------
if __name__ == "__main__":
    if STREAMLIT_AVAILABLE:
        # If user runs via `streamlit run streamlit_app.py`, this block won't execute;
        # Streamlit will import the file and call run_streamlit_app() when user interacts.
        # Running `python streamlit_app.py` directly will launch CLI by default.
        # We keep this here for completeness.
        run_cli()  # Prefer CLI when invoked as a regular script
    else:
        run_cli()

# If Streamlit is available and this module is imported by `streamlit run`, expose the UI launcher
if STREAMLIT_AVAILABLE:
    # Streamlit executes the script top-to-bottom; to avoid double-running in import contexts,
    # we only define and call the app function via a simple guard below.
    try:
        # When imported by Streamlit, run the UI once.
        run_streamlit_app()
    except Exception as e:
        # Fallback: show a simple error message within Streamlit, or print in CLI
        import traceback
        if st is not None:
            st.error(f"Unexpected error: {e}")
            st.text("\n" + traceback.format_exc())
        else:
            print("Unexpected error:", e)
