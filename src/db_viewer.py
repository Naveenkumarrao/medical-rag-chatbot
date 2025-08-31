# db_viewer.py
import sqlite3
import pandas as pd
import streamlit as st

def show_db_viewer():
    st.title("📊 Conversations Database Viewer")

    conn = sqlite3.connect("conversations.db")
    cursor = conn.cursor()

    # Show available tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [t[0] for t in cursor.fetchall()]

    if not tables:
        st.warning("⚠️ No tables found in the database.")
        return

    selected_table = st.selectbox("Select a table to view", tables)

    # Load table into pandas DataFrame
    df = pd.read_sql_query(f"SELECT * FROM {selected_table}", conn)

    if df.empty:
        st.warning(f"⚠️ Table `{selected_table}` is empty.")
        return

    # Try to auto-detect datetime column
    datetime_col = None
    for col in df.columns:
        if "time" in col.lower() or "date" in col.lower():
            datetime_col = col
            break

    # Convert detected column to datetime if possible
    if datetime_col:
        try:
            df[datetime_col] = pd.to_datetime(df[datetime_col])
        except Exception:
            datetime_col = None

    # Date filter if datetime column exists
    if datetime_col:
        st.subheader("📅 Date Filter")
        min_date, max_date = df[datetime_col].min(), df[datetime_col].max()
        start_date = st.date_input("Start date", min_date)
        end_date = st.date_input("End date", max_date)

        if start_date > end_date:
            st.error("❌ Start date cannot be after end date.")
        else:
            df = df[(df[datetime_col].dt.date >= start_date) & (df[datetime_col].dt.date <= end_date)]

    # Show data
    st.write(f"### Preview of `{selected_table}`")
    st.dataframe(df)

    # Search/filter
    search = st.text_input("🔍 Search in this table")
    if search:
        mask = df.astype(str).apply(lambda x: x.str.contains(search, case=False, na=False)).any(axis=1)
        df = df[mask]
        st.dataframe(df)

    # Download as CSV
    if st.button("⬇️ Download as CSV"):
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, f"{selected_table}.csv", "text/csv")

    conn.close()
