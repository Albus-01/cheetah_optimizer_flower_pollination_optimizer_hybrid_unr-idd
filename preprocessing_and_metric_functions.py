import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.combine import SMOTETomek

def load_and_preprocess_data(file_path, device):
    df = pd.read_csv(file_path)
    df = df.dropna()
    df = df.drop_duplicates()

    le = LabelEncoder()
    df['Switch ID'] = le.fit_transform(df['Switch ID'])
    df['Port Number'] = le.fit_transform(df['Port Number'])
    df['is_valid'] = le.fit_transform(df['is_valid'])
    df['Label'] = le.fit_transform(df['Label'])

    X = df.drop(columns=['Label', 'Binary Label'])
    y = df['Label']

    smote_tomek = SMOTETomek(random_state=42)
    X_res, y_res = smote_tomek.fit_resample(X, y)

    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    X_train_tensor = torch.from_numpy(X_train).float().to(device)
    y_train_tensor = torch.from_numpy(y_train.to_numpy()).long().to(device)
    X_test_tensor = torch.from_numpy(X_test).float().to(device)
    y_test_tensor = torch.from_numpy(y_test.to_numpy()).long().to(device)

    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor