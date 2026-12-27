from datetime import datetime
import altair as alt
import pandas as pd
import streamlit as st

from model import (
    CATEGORIES,
    build_sample_reports,
    classify_complaint,
    find_similar_complaints,
)

STATUS_OPTIONS = ["Pending", "In Progress", "Resolved"]
PRIORITY_OPTIONS = ["High", "Medium", "Normal"]

EXAMPLE_INPUTS = {
    "Leakage": (
        "Kothrud, Pune",
        "Water is leaking from a broken pipe near our building and dripping continuously.",
    ),
    "Water Quality": (
        "Shivajinagar, Pune",
        "Brown dirty water with a bad smell is coming from the kitchen tap.",
    ),
    "Water Shortage": (
        "Wakad, Pune",
        "There is no water supply in our area for two days and the tanker has not arrived.",
    ),
    "Drainage": (
        "Hadapsar, Pune",
        "Drain is blocked with plastic garbage and sewage is overflowing onto the street.",
    ),
}

st.set_page_config(
    page_title="JalRakshak – Water Complaint AI",
    page_icon="💧",
    layout="wide",
)

# Initialize session state once
if "reports" not in st.session_state:
    st.session_state.reports = build_sample_reports()
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "area_input" not in st.session_state:
    st.session_state.area_input = ""
if "complaint_input" not in st.session_state:
    st.session_state.complaint_input = ""
if "last_saved_key" not in st.session_state:
    st.session_state.last_saved_key = None


def fill_example(category_name):
    """Callback to populate the form with a sample complaint."""
    area_val, text_val = EXAMPLE_INPUTS[category_name]
    st.session_state.area_input = area_val
    st.session_state.complaint_input = text_val
    st.session_state.last_analysis = None


# Header
st.title("💧 JalRakshak")
st.caption(
    "AI-Powered Water Complaint Management System | Aligned with UN SDG 6: Clean Water and Sanitation"
)

# Two main tabs
tab_submit, tab_dashboard = st.tabs(["📝 Submit Complaint", "📊 Analytics Dashboard"])

# ---------------------------------------------------------------------------
# TAB 1: Submit & Analyze Complaint
# ---------------------------------------------------------------------------
with tab_submit:
    st.subheader("Report a Water Problem")
    st.write("Try a quick example or type your own complaint below:")

    ex_cols = st.columns(4)
    for col, cat_name in zip(ex_cols, CATEGORIES):
        col.button(
            f"Try: {cat_name}",
            on_click=fill_example,
            args=(cat_name,),
            width="stretch",
        )

    st.text_input(
        "Area / Locality",
        key="area_input",
        placeholder="Example: Kothrud, Pune",
    )
    st.text_area(
        "Describe the problem",
        key="complaint_input",
        height=110,
        placeholder="Example: Water is leaking from a broken pipe near our building.",
    )

    if st.button("Analyze Complaint", type="primary"):
        complaint_text = st.session_state.complaint_input.strip()
        if len(complaint_text) < 5:
            st.warning("Please enter a short description of the problem (at least 5 characters).")
            st.session_state.last_analysis = None
        else:
            result = classify_complaint(complaint_text)
            similar = find_similar_complaints(complaint_text, st.session_state.reports)
            st.session_state.last_analysis = {
                "area": st.session_state.area_input.strip() or "Not specified",
                "complaint": complaint_text,
                "result": result,
                "similar": similar,
                "analysis_id": datetime.now().isoformat(),
            }

    # Display analysis from session state so buttons like "Save Complaint" work reliably
    if st.session_state.last_analysis:
        saved_state = st.session_state.last_analysis
        result = saved_state["result"]
        similar = saved_state["similar"]

        st.divider()
        st.success("Complaint analyzed successfully!")

        # Summary KPI row
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Category", result["category"])
        m2.metric("AI Confidence", f"{result['confidence']}%")
        m3.metric("Priority Level", result["priority"])

        # Priority reasoning & explainable keywords
        reason_col, terms_col = st.columns(2)
        with reason_col:
            st.markdown(f"**Priority reason:** {result['priority_reason']}")
        with terms_col:
            if result["key_terms"]:
                st.markdown(
                    "**Key words detected:** " + ", ".join(f"`{t}`" for t in result["key_terms"])
                )
            else:
                st.markdown("**Key words detected:** General phrasing")

        # Optional probability breakdown chart
        with st.expander("See AI confidence for all categories"):
            prob_df = pd.DataFrame(
                [
                    {"Category": cat, "Confidence (%)": pct}
                    for cat, pct in result["probabilities"].items()
                ]
            )
            prob_chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusEnd=4, color="#1f77b4")
                .encode(
                    x=alt.X("Confidence (%):Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Category:N", sort="-x"),
                    tooltip=["Category", "Confidence (%)"],
                )
                .properties(height=160)
            )
            st.altair_chart(prob_chart, width="stretch")

        # Possible duplicate check
        if similar:
            st.warning(
                f"Possible similar complaint found ({similar[0]['Similarity']}% match in "
                f"{similar[0]['Area']} — Status: {similar[0]['Status']})."
            )
            with st.expander("View similar saved complaint(s)"):
                for match in similar:
                    st.write(
                        f"- **{match['Area']}** ({match['Category']}, {match['Status']}, "
                        f"{match['Similarity']}% similar): {match['Complaint']}"
                    )

        # Suggested action & AI Water Conservation Recommendations side by side
        act_col, tip_col = st.columns(2)
        with act_col:
            st.subheader("🛠️ Suggested Corrective Action")
            st.info(result["action"])
        with tip_col:
            st.subheader("💧 Water Conservation Tips")
            tips_md = "\n".join(f"- {tip}" for tip in result["conservation_tips"])
            st.success(tips_md)

        st.caption(
            "AI suggestions are for demonstration. A human authority should verify urgent or safety-related reports."
        )

        # Save to dashboard
        save_col1, save_col2 = st.columns([1, 2])
        with save_col1:
            initial_status = st.selectbox(
                "Initial Status",
                STATUS_OPTIONS,
                index=0,
                key="initial_status",
            )
        with save_col2:
            st.write("")
            st.write("")
            already_saved = st.session_state.last_saved_key == saved_state["analysis_id"]
            if st.button(
                "Saved to Dashboard" if already_saved else "Save Complaint to Dashboard",
                disabled=already_saved,
                type="secondary",
            ):
                st.session_state.reports.insert(
                    0,
                    {
                        "Date": datetime.now().strftime("%d-%m-%Y %H:%M"),
                        "Area": saved_state["area"],
                        "Complaint": saved_state["complaint"],
                        "Category": result["category"],
                        "Confidence (%)": result["confidence"],
                        "Priority": result["priority"],
                        "Status": initial_status,
                    },
                )
                st.session_state.last_saved_key = saved_state["analysis_id"]
                st.toast("Complaint saved! Check the Analytics Dashboard tab.")
                st.rerun()

# ---------------------------------------------------------------------------
# TAB 2: Improved Analytics Dashboard
# ---------------------------------------------------------------------------
with tab_dashboard:
    st.subheader("Water Complaint Analytics Dashboard")

    if not st.session_state.reports:
        st.info("No complaints saved yet. Submit a complaint or load sample data below.")
        if st.button("Load Sample Complaints"):
            st.session_state.reports = build_sample_reports()
            st.rerun()
    else:
        df = pd.DataFrame(st.session_state.reports)
        df["_row_id"] = df.index

        # KPI Metrics Row
        total_count = len(df)
        pending_count = int((df["Status"] == "Pending").sum())
        in_progress_count = int((df["Status"] == "In Progress").sum())
        resolved_count = int((df["Status"] == "Resolved").sum())
        high_priority_count = int((df["Priority"] == "High").sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Complaints", total_count)
        k2.metric("Pending Complaints", pending_count)
        k3.metric("Resolved Complaints", resolved_count)
        k4.metric("High-Priority Complaints", high_priority_count)

        if in_progress_count > 0:
            st.caption(f"Note: {in_progress_count} complaint(s) are currently marked as **In Progress**.")

        st.divider()

        # Charts side by side
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("#### Complaints by Category")
            cat_counts = (
                df["Category"]
                .value_counts()
                .reindex(CATEGORIES, fill_value=0)
                .reset_index()
            )
            cat_counts.columns = ["Category", "Count"]

            bar_base = alt.Chart(cat_counts).encode(
                x=alt.X("Category:N", sort=CATEGORIES, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Count:Q", axis=alt.Axis(tickMinStep=1, title="Number of Complaints")),
                color=alt.Color(
                    "Category:N",
                    scale=alt.Scale(
                        domain=CATEGORIES,
                        range=["#0083B8", "#2CA02C", "#FF8C00", "#8C564B"],
                    ),
                    legend=None,
                ),
                tooltip=["Category", "Count"],
            )
            bar_chart = (
                bar_base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                + bar_base.mark_text(dy=-8, fontWeight="bold").encode(text="Count:Q")
            ).properties(height=300)

            st.altair_chart(bar_chart, width="stretch")

        with chart_col2:
            st.markdown("#### Complaint Status Distribution")
            status_counts = (
                df["Status"]
                .value_counts()
                .reindex(STATUS_OPTIONS, fill_value=0)
                .reset_index()
            )
            status_counts.columns = ["Status", "Count"]
            status_counts = status_counts[status_counts["Count"] > 0].copy()
            status_counts["Share (%)"] = (
                status_counts["Count"] / status_counts["Count"].sum() * 100
            ).round(1)

            pie_chart = (
                alt.Chart(status_counts)
                .mark_arc(outerRadius=110)
                .encode(
                    theta=alt.Theta(field="Count", type="quantitative"),
                    color=alt.Color(
                        field="Status",
                        type="nominal",
                        scale=alt.Scale(
                            domain=STATUS_OPTIONS,
                            range=["#F59E0B", "#3B82F6", "#10B981"],
                        ),
                        legend=alt.Legend(title="Status", orient="bottom"),
                    ),
                    tooltip=["Status", "Count", "Share (%)"],
                )
                .properties(height=300)
            )

            st.altair_chart(pie_chart, width="stretch")

        st.divider()

        # Filters
        st.markdown("#### Complaint Log & Status Management")
        f1, f2, f3 = st.columns(3)
        selected_cats = f1.multiselect("Filter by Category", CATEGORIES, default=CATEGORIES)
        selected_statuses = f2.multiselect("Filter by Status", STATUS_OPTIONS, default=STATUS_OPTIONS)
        selected_priorities = f3.multiselect(
            "Filter by Priority", PRIORITY_OPTIONS, default=PRIORITY_OPTIONS
        )

        filtered_df = df[
            df["Category"].isin(selected_cats)
            & df["Status"].isin(selected_statuses)
            & df["Priority"].isin(selected_priorities)
        ].copy()

        st.caption("Tip: Click any cell in the **Status** column below to update it—charts update automatically.")

        if filtered_df.empty:
            st.warning("No complaints match the selected filters.")
        else:
            edited_df = st.data_editor(
                filtered_df,
                width="stretch",
                hide_index=True,
                disabled=["_row_id", "Date", "Area", "Complaint", "Category", "Confidence (%)", "Priority"],
                column_config={
                    "_row_id": None,
                    "Confidence (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Status": st.column_config.SelectboxColumn(
                        "Status",
                        options=STATUS_OPTIONS,
                        required=True,
                    ),
                },
                key="complaints_editor",
            )

            # Sync status changes back to session state
            changed = False
            for _, row in edited_df.iterrows():
                row_id = int(row["_row_id"])
                if st.session_state.reports[row_id]["Status"] != row["Status"]:
                    st.session_state.reports[row_id]["Status"] = row["Status"]
                    changed = True
            if changed:
                st.rerun()

        # Utility buttons
        u1, u2, u3 = st.columns(3)
        export_df = df.drop(columns=["_row_id"])
        u1.download_button(
            "⬇️ Download Complaints CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="jalrakshak_complaints.csv",
            mime="text/csv",
            width="stretch",
        )
        if u2.button("🔄 Reset Sample Data", width="stretch"):
            st.session_state.reports = build_sample_reports()
            st.session_state.last_saved_key = None
            st.rerun()
        if u3.button("🗑️ Clear All Complaints", width="stretch"):
            st.session_state.reports = []
            st.session_state.last_saved_key = None
            st.rerun()
