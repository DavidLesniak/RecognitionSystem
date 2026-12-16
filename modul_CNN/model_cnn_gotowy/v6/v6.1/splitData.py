import os
import shutil
import random
from pathlib import Path

TRAIN_DIR = Path('.', 'PTSD_znaki_v6.1', 'train')  # Ścieżka do folderu train
VAL_DIR = Path('.', 'PTSD_znaki_v6.1', 'val')      # Ścieżka do docelowego folder val
VAL_RATIO = 0.2                                    # Podział danych (20%) na zbiór walidacyjny
AUG_PREFIX = None                                  # Wpisz np. "aug_" lub "aug2_", jeśli dogenerowane pliki mają taki znak w nazwie (lub zostaw None)              
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}       # Dozwolone rozszerzenia plików graficznych
RANDOM_SEED = 42       

def split_dataset():
    random.seed(RANDOM_SEED)

    if not TRAIN_DIR.exists():
        print(f"BŁĄD: Folder {TRAIN_DIR} nie istnieje!")
        return

    VAL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Pobieramy listę wszystkich folderów klas (94 klasy)
    class_dirs = [d for d in TRAIN_DIR.iterdir() if d.is_dir()]
    print(f"Znaleziono {len(class_dirs)} folderów klas.\n")

    total_moved = 0

    for class_dir in sorted(class_dirs):
        class_name = class_dir.name
        val_class_dir = VAL_DIR / class_name
        val_class_dir.mkdir(parents=True, exist_ok=True)

        # Pobieramy wszystkie obrazy z folderu klasy
        all_images = [
            f for f in class_dir.iterdir() 
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]

        # Filtrujemy tylko oryginały, jeśli podano AUG_PREFIX
        if AUG_PREFIX:
            candidates = [f for f in all_images if AUG_PREFIX not in f.name]
        else:
            candidates = all_images

        # Obliczamy ile plików przenieść (minimum 1 plik, jeśli folder nie jest pusty)
        num_to_move = max(1, int(len(candidates) * VAL_RATIO)) if len(candidates) > 1 else 0

        if num_to_move == 0:
            print(f"[UWAGA] Klasa '{class_name}' ma za mało zdjęć ({len(candidates)}) - pominięto.")
            continue

        # Losujemy pliki i przenosimy do folderu
        files_to_move = random.sample(candidates, num_to_move)
        
        for file_path in files_to_move:
            dest_path = val_class_dir / file_path.name
            shutil.move(str(file_path), str(dest_path))

        total_moved += len(files_to_move)
        print(f"Klasa '{class_name}': przeniesiono {len(files_to_move)} z {len(candidates)} zdjęć.")

    print(f"\nGotowe! Łącznie przeniesiono {total_moved} obrazów do {VAL_DIR}.")

if __name__ == "__main__":
    split_dataset()
