import pandas as pd

def make_dummy_data():
    print("Creating dummy test datasets...")

    # --- Milestone 1 (Regression) ---
    try:
        df_m1 = pd.read_csv("data/milestone1_train.csv")
        # Take 20 random rows
        dummy_m1 = df_m1.sample(n=20, random_state=42)
        dummy_m1.to_csv("dummy_test_regression.csv", index=False)
        print("✅ Created dummy_test_regression.csv")
    except FileNotFoundError:
        print("❌ Could not find data/milestone1_train.csv")

    # --- Milestone 2 (Classification) ---
    try:
        df_m2 = pd.read_csv("data/milestone2_train.csv")
        # Take 20 random rows
        dummy_m2 = df_m2.sample(n=20, random_state=42)
        dummy_m2.to_csv("dummy_test_classification.csv", index=False)
        print("✅ Created dummy_test_classification.csv")
    except FileNotFoundError:
        print("❌ Could not find data/milestone2_train.csv")

if __name__ == "__main__":
    make_dummy_data()