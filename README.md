# Interactive ML Data Analyzer 🤖

An interactive Streamlit application for machine learning model development and data analysis. Upload your dataset, explore data visually, train multiple ML models, and make predictions.

## Features

✨ **Data Exploration**
- Upload and preview CSV data
- View dataset information (shape, data types, missing values)
- Interactive statistical summaries
- Missing value analysis

📊 **Interactive Visualizations**
- Scatter plots, line charts, bar charts, histograms, box plots
- Correlation heatmaps
- Actual vs predicted plots
- Feature importance visualizations
- Residuals plots

🤖 **Machine Learning**
- Support for multiple models:
  - Linear Regression
  - Decision Tree
  - Random Forest
- Automatic feature engineering (encoding categorical variables)
- Train/test split functionality
- Cross-validation support (5-fold)

📈 **Model Evaluation**
- Comprehensive metrics (MAE, MSE, RMSE, R²)
- Cross-validation scoring
- Feature importance analysis
- Residuals analysis

🔮 **Prediction**
- Make new predictions with trained models
- Download prediction results
- Model persistence (save/load)

## Project Structure

```
interactive-ml-data-analyzer/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .gitignore                  # Git ignore patterns
│
├── data/
│   ├── raw/                    # Raw datasets
│   └── processed/              # Cleaned datasets
│
├── models/
│   ├── trained_model.pkl       # Trained model
│   └── model_metrics.json      # Model metrics
│
├── utils/                      # Utility modules
│   ├── preprocessing.py        # Data loading and cleaning
│   ├── visualization.py        # Chart creation functions
│   ├── model_training.py       # Model selection and training
│   ├── evaluation.py           # Model evaluation metrics
│   └── prediction.py           # Prediction and model saving
│
├── reports/                    # Output reports
│   ├── prediction_results.csv  # Prediction outputs
│   └── cross_validation_results.csv
│
├── assets/
│   ├── screenshots/            # Application screenshots
│   └── icons/                  # Application icons
│
└── notebooks/
    └── experimentation.ipynb   # Jupyter notebook for exploration
```

## Installation

1. Clone or download this repository
2. Navigate to the project directory:
```bash
cd interactive-ml-data-analyzer
```

3. Create a virtual environment:
```bash
python -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

Then:
1. Upload your CSV file
2. Explore your data with interactive visualizations
3. Select a target variable and features
4. Choose a machine learning model
5. Click "Train ML Model" to train and evaluate
6. Make predictions on new data
7. Download results as CSV

## Requirements

- Python 3.8+
- See `requirements.txt` for specific package versions

## Key Libraries

- **Streamlit**: Interactive web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning algorithms
- **Plotly**: Interactive visualizations
- **Joblib**: Model persistence

## Model Performance Feedback

- **R² > 0.9**: Excellent performance ✅
- **R² > 0.7**: Good performance 👍
- **R² > 0.5**: Moderate performance ⚠️
- **R² ≤ 0.5**: Poor performance ❌

## Tips for Best Results

1. **Data Quality**: Clean your data before uploading
2. **Feature Selection**: Choose relevant features for better predictions
3. **Cross-Validation**: Use the built-in 5-fold cross-validation
4. **Model Comparison**: Try different models to find the best fit
5. **Feature Importance**: Use feature importance to understand model decisions

## Troubleshooting

**"No module named X"**: Install missing packages with `pip install -r requirements.txt`

**"No numeric columns"**: Ensure your dataset has at least 2 numeric columns

**"Error during model training"**: Check that your features and target are properly selected

## Future Enhancements

- [ ] Support for classification models
- [ ] Time series forecasting
- [ ] Hyperparameter tuning interface
- [ ] Model comparison dashboard
- [ ] Data preprocessing pipeline builder
- [ ] Export model as API

## License

MIT License - Feel free to use this project for your own purposes.

## Support

For issues or questions, please refer to the documentation or create an issue in the repository.

---

Built with ❤️ using Streamlit and Scikit-learn
