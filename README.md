# 🏥 Obesity Classification Project

A machine learning project for obesity classification using various ML algorithms.

## 📊 Project Overview

This project implements obesity level classification using the Obesity Dataset, which contains 2,111 records with 17 features. The project includes model training, evaluation, and prediction capabilities.

## 📋 Dataset Information

The dataset contains **2,111 records** with **17 features** including:

### Target Variable
- `NObeyesdad`: Obesity levels (7 classes)
  - Insufficient_Weight
  - Normal_Weight
  - Overweight_Level_I
  - Overweight_Level_II
  - Obesity_Type_I
  - Obesity_Type_II
  - Obesity_Type_III

### Features
- **Demographics**: Age, Gender, Height, Weight
- **Lifestyle**: Physical activity frequency, Technology usage
- **Eating Habits**: Meal frequency, Fruit consumption, Calorie monitoring
- **Health**: Family history, Smoking, Alcohol consumption
- **Transportation**: Mode of transportation

## 🎯 Model Performance

| Model | Accuracy | Best For |
|-------|----------|----------|
| XGBoost | 96.2% | Overall best performance |
| Random Forest | 95.0% | Feature importance analysis |
| Gradient Boosting | 95.0% | Robust predictions |
| Decision Tree | 94.6% | Interpretability |

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation Steps

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Interactive Dashboard** (Recommended) ✨
   ```bash
   python run_dashboard.py
   ```
   Or directly with Streamlit:
   ```bash
   streamlit run obesity_dashboard.py
   ```
   The dashboard will open in your web browser at `http://localhost:8501`

3. **Run the demo prediction script**
   ```bash
   python demo_prediction.py
   ```

4. **Open the Jupyter notebook**
   ```bash
   jupyter notebook MINIPROJECT.ipynb
   ```

## 📁 Project Structure

```
├── obesity_dashboard.py                       # Interactive web dashboard (Main feature)
├── run_dashboard.py                           # Dashboard launcher script
├── MINIPROJECT.ipynb                          # Main Jupyter notebook with analysis
├── ObesityDataSet_raw_and_data_sinthetic.csv  # Dataset
├── requirements.txt                            # Python dependencies
└── README.md                                   # This file
```

## 🎨 Interactive Dashboard Features

The dashboard provides a user-friendly interface for obesity level prediction:

### ✨ Key Features
- **📝 Easy Input Forms**: Organized input fields for all 16 features
  - Demographics (Age, Gender, Height, Weight)
  - Lifestyle factors (Physical activity, Technology usage, Transportation)
  - Eating habits (Meal frequency, Fruit consumption, Calorie monitoring)
  - Health information (Family history, Smoking)

- **📏 Real-time BMI Calculation**: Automatically calculates BMI as you adjust height/weight

- **🔮 Instant Predictions**: Get obesity level predictions with confidence scores

- **📊 Visual Results**: 
  - Probability distribution chart for all obesity levels
  - Color-coded prediction results
  - Personalized recommendations

- **⚡ Fast Performance**: Model caching for instant predictions

### 🎯 How to Use the Dashboard

1. **Launch the dashboard** using `python run_dashboard.py`
2. **Fill in the input fields** on the left side
3. **Click "Predict Obesity Level"** button
4. **View results** including:
   - Predicted obesity level
   - Confidence percentage
   - Probability distribution across all levels
   - Health recommendations

## 🔧 Technical Details

### Technologies Used
- **Frontend**: Streamlit (Interactive web interface)
- **ML Libraries**: Scikit-learn, XGBoost
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly (Interactive charts), Matplotlib, Seaborn

## 📝 Usage

### Running the Demo Script

The `demo_prediction.py` script demonstrates how to:
- Load and preprocess the obesity dataset
- Train an XGBoost classifier
- Make predictions on test data
- Evaluate model performance

```bash
python demo_prediction.py
```

### Using the Jupyter Notebook

Open `MINIPROJECT.ipynb` in Jupyter Notebook or JupyterLab for detailed analysis and experimentation.

## 📈 Features

- Data preprocessing and feature engineering
- Model training and evaluation
- Multiple ML algorithms comparison
- Prediction capabilities
- Performance metrics visualization

---

**Happy Analyzing! 🎉**