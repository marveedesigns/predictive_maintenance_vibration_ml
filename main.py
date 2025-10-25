from src.preprocessing import load_and_preprocess
from src.train_model import train_and_evaluate
from src.visualization import plot_vibration
import os

base = os.path.dirname(__file__)
data_path = os.path.join(base, 'data', 'vibration_data.csv')
results_path = os.path.join(base, 'results')
os.makedirs(results_path, exist_ok=True)
model_path = os.path.join(results_path, 'rf_vibration_model.joblib')
plot_path = os.path.join(results_path, 'vibration_scatter.png')

X_train, X_test, y_train, y_test = load_and_preprocess(data_path)
model = train_and_evaluate(X_train, X_test, y_train, y_test, model_path)
# for plotting read the original data
import pandas as pd
df = pd.read_csv(data_path)
plot_vibration(df, plot_path)
print('Project complete. Results saved in', results_path)
