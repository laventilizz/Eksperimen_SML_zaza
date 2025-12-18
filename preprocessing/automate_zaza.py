import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def run_preprocessing():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(base_dir, '../data/water_potability.csv')
    output_dir = os.path.join(base_dir, 'water_preprocessing')
    
    # load Data
    if not os.path.exists(input_path):
        print(f"ERROR: Dataset tidak ditemukan di {input_path}")
        return
        
    print("loading dataset...")
    df = pd.read_csv(input_path)
    
    # handling missing values
    print("handling missing values...")
    df_clean = df.copy()
    df_clean['ph'] = df_clean['ph'].fillna(df_clean['ph'].mean())
    df_clean['Sulfate'] = df_clean['Sulfate'].fillna(df_clean['Sulfate'].mean())
    df_clean['Trihalomethanes'] = df_clean['Trihalomethanes'].fillna(df_clean['Trihalomethanes'].mean())
    
    # Drop sisa missing value jika masih ada (jaga-jaga)
    df_clean = df_clean.dropna()

    # outliers handling, winsorization
    for col in df.select_dtypes(include='number').columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df_clean[col] = df[col].clip(lower, upper)

    # 3. split data
    target_col = 'Potability'
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # split 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    train_df[target_col] = y_train.values
    
    test_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    test_df[target_col] = y_test.values

    # save hasil (artifact)
    os.makedirs(output_dir, exist_ok=True)
    train_save_path = os.path.join(output_dir, 'train_clean.csv')
    test_save_path = os.path.join(output_dir, 'test_clean.csv')
    
    train_df.to_csv(train_save_path, index=False)
    test_df.to_csv(test_save_path, index=False)
    
    print("preprocessing done")
    print(f"train data disimpan di: {train_save_path}")
    print(f"test data disimpan di: {test_save_path}")

if __name__ == "__main__":
    run_preprocessing()