import pandas as pd

def load_and_clean_data(path):
    df = pd.read_csv(path)

    # Replace invalid 0 values
    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols:
        df[col] = df[col].replace(0, df[col].mean())

    return df
