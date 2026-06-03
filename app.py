"""
Interactive ML Data Analyzer
A Streamlit application for interactive machine learning model development and prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os

# Import utility modules
from utils.preprocessing import (
    load_data,
    clean_data,
    prepare_features,
    get_numeric_columns,
    get_data_info
)

from utils.visualization import (
    create_chart,
    create_correlation_heatmap,
    create_actual_vs_predicted,
    create_feature_importance_chart,
    create_residuals_plot
)

from utils.model_training import (
    select_model,
    get_available_models,
    split_data,
    train_model,
    make_predictions,
    get_feature_importance
)

from utils.evaluation import (
    calculate_regression_metrics,
    cross_validate_model,
    get_performance_feedback,
    create_evaluation_report
)

from utils.prediction import (
    save_model,
    load_model,
    save_metrics,
    prepare_batch_predictions,
    create_prediction_summary
)


# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Interactive ML Data Analyzer",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Interactive ML Data Analyzer")
st.write("Upload your dataset and explore machine learning visually!")

# ================= FILE UPLOAD =================
uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    # ================= LOAD DATA =================
    df = load_data(uploaded_file=uploaded_file)
    st.success("Data loaded successfully!")

    # ================= SHOW RAW DATA =================
    if st.checkbox("Show Raw Data"):
        st.dataframe(df, use_container_width=True)

    # ================= DATA INFORMATION =================
    st.subheader("📊 Dataset Information")

    col1, col2, col3, col4 = st.columns(4)
    
    data_info = get_data_info(df)
    col1.metric("Rows", data_info['shape'][0])
    col2.metric("Columns", data_info['shape'][1])
    col3.metric("Duplicate Rows", data_info['duplicates'])
    col4.metric("Total Missing Values", sum(data_info['missing_values'].values()))

    # ================= DATA TYPES =================
    if st.checkbox("Show Column Data Types"):
        st.subheader("Column Data Types")
        dtype_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str)
        })
        st.dataframe(dtype_df, use_container_width=True)

    # ================= BASIC STATISTICS =================
    if st.checkbox("Show Statistics"):
        st.subheader("Quick Statistics")
        st.dataframe(df.describe(), use_container_width=True)

    # ================= DATA CLEANING =================
    if st.checkbox("Clean Data"):
        df = clean_data(df)
        st.success("Data cleaned successfully!")

    # ================= VISUALIZATION =================
    st.subheader("📈 Interactive Charts")

    col1, col2, col3 = st.columns(3)

    with col1:
        x_axis = st.selectbox(
            "X-axis",
            df.columns,
            key="x1"
        )

    with col2:
        chart_type = st.selectbox(
            "Chart Type",
            ["Scatter", "Line", "Bar", "Histogram", "Box Plot"]
        )

    with col3:
        # For Line/Scatter/Bar: allow multiple Y-axis selection
        if chart_type in ["Line", "Scatter", "Bar"]:
            y_columns = st.multiselect(
                "Y-axis (Select Variables)",
                [col for col in df.columns if col != x_axis],
                default=[col for col in df.columns if col != x_axis][:1]
            )
        else:
            y_columns = [st.selectbox(
                "Y-axis",
                [col for col in df.columns if col != x_axis],
                key="y1"
            )]

    if x_axis and y_columns:
        # Import the new function for multi-column charts
        from utils.visualization import create_multi_column_chart
        
        if chart_type in ["Line", "Scatter", "Bar"]:
            # Use multi-column chart for better legend support
            fig = create_multi_column_chart(df, chart_type, x_axis, y_columns)
        else:
            # Use single column chart for other types
            fig = create_chart(df, chart_type, x_axis, y_columns[0])
        
        st.plotly_chart(fig, use_container_width=True)

    # ================= CORRELATION ANALYSIS =================
    if st.button("Show Correlation Heatmap"):
        try:
            fig = create_correlation_heatmap(df)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating heatmap: {str(e)}")

    # ================= MACHINE LEARNING SECTION =================
    st.subheader("🤖 Machine Learning Prediction")

    numeric_cols = get_numeric_columns(df)

    if len(numeric_cols) > 1:

        # ================= MODEL SELECTION =================
        col1, col2 = st.columns(2)
        
        with col1:
            target = st.selectbox(
                "Select Target Variable",
                numeric_cols
            )

        with col2:
            selected_model_name = st.selectbox(
                "Select Model",
                get_available_models()
            )

        # ================= FEATURE SELECTION =================
        all_features = [col for col in df.columns if col != target]

        selected_features = st.multiselect(
            "Select Features",
            all_features,
            default=all_features
        )

        # ================= TRAIN MODEL =================
        if st.button("Train ML Model", key="train_button"):

            with st.spinner("Training model..."):
                try:
                    # Prepare data
                    X, y = prepare_features(df, target, selected_features)

                    # Split data
                    X_train, X_test, y_train, y_test = split_data(X, y)

                    # Select and train model
                    model = select_model(selected_model_name)
                    model = train_model(model, X_train, y_train)

                    # Make predictions
                    predictions = make_predictions(model, X_test)

                    # Calculate metrics
                    metrics = calculate_regression_metrics(y_test, predictions)

                    # Cross-validation
                    cv_results = cross_validate_model(model, X, y, cv=5, scoring='r2')

                    # ================= DISPLAY RESULTS =================
                    st.subheader("📈 Model Performance")

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("MAE", f"{metrics['MAE']:.4f}")
                    col2.metric("MSE", f"{metrics['MSE']:.4f}")
                    col3.metric("RMSE", f"{metrics['RMSE']:.4f}")
                    col4.metric("R² Score", f"{metrics['R2']:.4f}")

                    # Cross-validation info
                    st.write("**Cross-Validation Results:**")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("CV Mean", f"{cv_results['mean']:.4f}")
                    col2.metric("CV Std", f"{cv_results['std']:.4f}")
                    col3.write(f"Folds: 5")

                    # Performance feedback
                    feedback_type, feedback_message = get_performance_feedback(metrics['R2'])
                    if feedback_type == 'success':
                        st.success(feedback_message)
                    elif feedback_type == 'info':
                        st.info(feedback_message)
                    elif feedback_type == 'warning':
                        st.warning(feedback_message)
                    else:
                        st.error(feedback_message)

                    # ================= VISUALIZATIONS =================
                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("Actual vs Predicted")
                        fig = create_actual_vs_predicted(y_test, predictions)
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        st.subheader("Residuals Plot")
                        fig = create_residuals_plot(y_test, predictions)
                        st.plotly_chart(fig, use_container_width=True)

                    # ================= FEATURE IMPORTANCE =================
                    importance_df = get_feature_importance(model, X.columns.tolist())
                    if importance_df is not None:
                        st.subheader("Feature Importance")
                        fig = create_feature_importance_chart(importance_df)
                        st.plotly_chart(fig, use_container_width=True)

                    # ================= SAVE MODEL =================
                    col1, col2 = st.columns(2)

                    with col1:
                        if st.button("Save Model"):
                            model_path = "models/trained_model.pkl"
                            save_model(model, model_path)
                            st.success(f"Model saved to {model_path}")

                    with col2:
                        if st.button("Download Predictions"):
                            result_df = pd.DataFrame({
                                "Actual": y_test.values,
                                "Predicted": predictions
                            })
                            csv = prepare_batch_predictions(result_df, "reports/prediction_results.csv")
                            st.download_button(
                                label="Download CSV",
                                data=csv,
                                file_name="predictions.csv",
                                mime="text/csv"
                            )

                    # ================= NEW PREDICTION =================
                    st.subheader("Make New Prediction")

                    input_data = {}
                    cols = st.columns(5)

                    for idx, col_name in enumerate(X.columns[:5]):
                        with cols[idx % 5]:
                            input_data[col_name] = st.number_input(
                                f"{col_name}",
                                value=float(X[col_name].mean())
                            )

                    if st.button("Predict"):
                        input_df = pd.DataFrame([input_data])
                        
                        for c in X.columns:
                            if c not in input_df.columns:
                                input_df[c] = 0
                        
                        input_df = input_df[X.columns]
                        pred = model.predict(input_df)[0]

                        st.success(f"✅ Predicted {target}: **{pred:.2f}**")

                except Exception as e:
                    st.error(f"Error during model training: {str(e)}")

    else:
        st.warning("Please upload a dataset with at least 2 numeric columns for machine learning.")


# ================= FOOTER =================
st.markdown("---")
st.markdown(
    """
    **Interactive ML Data Analyzer** | Built with Streamlit & Scikit-learn
    """
)
