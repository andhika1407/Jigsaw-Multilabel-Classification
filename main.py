"""
Main entry point untuk menjalankan seluruh pipeline klasifikasi toksisitas multi-label
secara berurutan (tanpa EDA).
"""

from src.config import set_seed
from src.download_data import download_file_stream
from src.data_loader import get_train_val_split
from src.eda import run_jigsaw_eda
from src.run_experiments import run_all_hyperparameter_experiments
from src.evaluate_test import run_test_evaluation
from src.error_analysis import run_error_analysis
from src.inference import load_trained_predictor


def main():
    # 1. Set random seed untuk reproduksibilitas
    set_seed()

    # 2. Pastikan dataset tersedia (download jika belum ada)
    print("\n=== 1. MEMERIKSA & MENGUNDUH DATASET ===")
    for filename in ["train.csv", "test.csv", "test_labels.csv"]:
        download_file_stream(filename)

    # Kelupaan EDA, biar ada aja
    # eda = run_jigsaw_eda()

    # 3. Siapkan split train dan validation
    print("\n=== 2. MEMUAT & MEMBAGI DATASET (TRAIN / VAL) ===")
    df_train, df_val = get_train_val_split()
    print(f"Train split: {len(df_train):,} baris | Val split: {len(df_val):,} baris")

    # 4. Jalankan eksperimen hyperparameter & pilih model terbaik
    print("\n=== 3. MENJALANKAN EKSPERIMEN HYPERPARAMETER ===")
    run_all_hyperparameter_experiments()

    # 5. Simpan versi safetensor dari model untuk deployment
    

    # 6. Evaluasi final pada test set menggunakan konfigurasi terbaik
    print("\n=== 5. EVALUASI FINAL TEST SET ===")
    run_test_evaluation()

    # 7. Analisis kesalahan pada hasil prediksi test set
    print("\n=== 6. ANALISIS KESALAHAN (ERROR ANALYSIS) ===")
    run_error_analysis()

    # 8. Uji coba inference dengan model terbaik yang sudah disimpan
    print("\n=== 7. UJI COBA INFERENCE ===")
    predictor = load_trained_predictor()
    sample_text = "Thank you for your helpful explanation and patience!"
    result = predictor.predict_one(sample_text)
    print(f"Sample text : {sample_text}")
    print(f"Prediksi    : {result}")


if __name__ == "__main__":
    main()
