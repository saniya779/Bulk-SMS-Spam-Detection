
import streamlit as st
import pandas as pd
import pickle
import io

st.set_page_config(
    page_title="Bulk SMS Spam Detection",
    page_icon="📩",
    layout="wide"
)

st.title("Bulk SMS Spam Detection System")
st.write("Machine Learning Based SMS Classification")

@st.cache_resource
def load_model():
    with open("sms_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer

try:
    model, vectorizer = load_model()

    st.success("Spam Detection Model Loaded Successfully!")

    st.subheader("Upload Bulk SMS Data")

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)
        else:
            data = pd.read_excel(uploaded_file)

        st.subheader("Uploaded Dataset")
        st.dataframe(data.head(), use_container_width=True)

        column = st.selectbox(
            "Select SMS Message Column",
            data.columns
        )

        if st.button("Detect Spam Messages"):

            messages = data[column].fillna("").astype(str)
            transformed = vectorizer.transform(messages)
            predictions = model.predict(transformed)

            data["Prediction"] = predictions

            spam_total = (predictions == "spam").sum()
            genuine_total = (predictions == "genuine").sum()

            st.subheader("Classification Results")
            st.dataframe(data, use_container_width=True)

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Messages", len(data))
            col2.metric("Spam Messages", int(spam_total))
            col3.metric("Genuine Messages", int(genuine_total))

            st.subheader("SMS Analysis")

            chart_data = pd.DataFrame({
                "Category": ["Spam", "Genuine"],
                "Count": [spam_total, genuine_total]
            })

            st.bar_chart(chart_data.set_index("Category"))

            st.subheader("Filter Results")

            choice = st.selectbox(
                "Select Category",
                ["All", "Spam", "Genuine"]
            )

            if choice == "All":
                filtered_data = data
            else:
                filtered_data = data[
                    data["Prediction"] == choice.lower()
                ]

            st.dataframe(
                filtered_data,
                use_container_width=True
            )

            csv_data = data.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download CSV Results",
                csv_data,
                "SMS_Results.csv",
                "text/csv"
            )

            excel_output = io.BytesIO()

            with pd.ExcelWriter(
                excel_output,
                engine="openpyxl"
            ) as writer:
                data.to_excel(writer, index=False)

            st.download_button(
                "Download Excel Results",
                excel_output.getvalue(),
                "SMS_Results.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

except FileNotFoundError:
    st.warning(
        "Model files not found. Please run train_model.py first."
    )

except Exception as error:
    st.error("Something went wrong.")
    st.write(str(error))

st.divider()

st.caption(
    "Bulk SMS Spam Detection System | Python Internship Project"
)
