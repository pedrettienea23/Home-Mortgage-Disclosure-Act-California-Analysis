import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import PowerTransformer
from pathlib import Path

class HMDAProcessor:
    def __init__(self, input_path):
        self.input_path = Path(input_path)
        self.df = None
        self.scaler = PowerTransformer(method='yeo-johnson')
        self.mice_imputer = IterativeImputer(
            estimator=BayesianRidge(),
            max_iter=10,
            random_state=42,
            verbose=2
        )

    def load_data(self):
        self.df = pd.read_csv(self.input_path, low_memory=False)
        return self.df

    def process(self):
        # Drop highly missing columns
        limit = len(self.df) * 0.9
        cols_to_drop = self.df.columns[self.df.isnull().sum() > limit]
        cols_to_drop = cols_to_drop.union(['msamd_name', 'msamd'])
        self.df.drop(columns=cols_to_drop, inplace=True)

        # Drop rows with NaNs in any column EXCEPT our target income column
        target_col = 'applicant_income_000s'
        other_cols = [col for col in self.df.columns if col != target_col]
        self.df.dropna(subset=other_cols, inplace=True)

        # Pipeline
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns # Scikit-learn pipelines require numeric inputs
        
        # Transform and Impute
        scaled_data = self.scaler.fit_transform(self.df[numeric_cols])
        imputed_scaled_data = self.mice_imputer.fit_transform(scaled_data)
        imputed_original_scale = self.scaler.inverse_transform(imputed_scaled_data)

        df_nonan = self.df.copy()
        df_nonan[numeric_cols] = imputed_original_scale
        return df_nonan

    def save_data(self, df_processed):
        # save the output csv in the same data directory with no_nans written in its name
        output_filename = self.input_path.stem + "_no_nans.csv"
        output_path = self.input_path.parent / output_filename
        df_processed.to_csv(output_path, index=False)
        return output_path

def run_imputation_pipeline():
    script_dir = Path(__file__).parent
    DATA_PATH = script_dir.parent / "data" / "hmda_2017_ca_all-records_labels.csv"
    
    processor = HMDAProcessor(DATA_PATH)
    processor.load_data()
    df_final = processor.process()
    saved_at = processor.save_data(df_final)
    print(f"Process complete. File saved at: {saved_at}")

if __name__ == "__main__":
    run_imputation_pipeline()