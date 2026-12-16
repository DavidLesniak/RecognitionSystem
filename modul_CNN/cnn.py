import os
import numpy as np
import json
import pandas as pd

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras import mixed_precision
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)


"""
Optymalizacja obliczeń GPU
    * Aktywacja rdzeni Tensor (FP16)
"""
mixed_precision.set_global_policy('mixed_float16')



"""
Parametry używane do nazw plików
"""
model_version = 'v7'
model_name = f'cnn_znaki_{model_version}'
model_suffix = '.keras'



"""
Ścieżki do folderów z danymi
"""
path_train = os.path.join(os.getcwd(), '..', 'modul_zbiory_danych', 'CNN', 'v5', 'PTSD_znaki_rozszerzona_baza_podzial_i_mocna_agumentacja_dodatkowe_klasy', 'train')
path_test  = os.path.join(os.getcwd(), '..', 'modul_zbiory_danych', 'CNN', 'v5', 'PTSD_znaki_rozszerzona_baza_podzial_i_mocna_agumentacja_dodatkowe_klasy', 'test' )
path_val   = os.path.join(os.getcwd(), '..', 'modul_zbiory_danych', 'CNN', 'v5', 'PTSD_znaki_rozszerzona_baza_podzial_i_mocna_agumentacja_dodatkowe_klasy', 'val'  )


"""
Parametry wejściowe modelu
"""
image_size = (160, 160)
batch_size = 256
seed = 13
epochs = 1000

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    min_delta=0.001,
    restore_best_weights=True,
    verbose=1
)

model_checkpoint = ModelCheckpoint(
    filepath=f'best_{model_name}{model_suffix}',
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)



"""
Wczytanie danych treningowych, rozdzielenie na 3 ziobry typu tf.data.Dataset:
    * treningowy - do trenowania modelu
    * validacyjny - do sprawdzania modelu podczas trenowania
    * testowy - do sprawdzenia gotowego modelu
"""
train_dataset = tf.keras.utils.image_dataset_from_directory(
    path_train,
#    validation_split=0.2,
#    subset="training",
    seed=seed,
    image_size=image_size,
    batch_size=batch_size
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    path_val,
#    validation_split=0.2,
#    subset="validation",
    seed=seed,
    image_size=image_size,
    batch_size=batch_size
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    path_test,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False
)

class_count_train = len(train_dataset.class_names)
class_count_test  = len(test_dataset.class_names)

if class_count_train != class_count_test:
    print('UWAGA niektórych zbior treningowy i testowy roznia sie iloscia klas')
    print('Trening:', class_count_train)
    print('Testowy:', class_count_test)

assert train_dataset.class_names == test_dataset.class_names



"""
Optymalizacja wczytywanych danych do pamięci
"""
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)



"""
Stworzenie modelu CNN
"""
from tensorflow.keras.layers import Input, Rescaling, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization

model = Sequential()

model.add(Input(shape=(image_size[0], image_size[1], 3)))
model.add(Rescaling(1./255))

model.add(Conv2D(32, (3,3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(128, (3,3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(class_count_train, activation='softmax', dtype='float32')) # dtype='float32' jeśli ustawiono mixed_float16

model.compile(
    optimizer='adam',                
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
    jit_compile=True
)

model.summary()



"""
Trenowanie modelu
"""
history = model.fit(
    train_dataset, 
    validation_data=validation_dataset, 
    epochs=epochs,
    callbacks=[
        early_stopping,
        model_checkpoint
    ]
)



"""
Generownaie wykresu podsumowania
"""
plt.figure(figsize=(12,5))

# Accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig(f'model_accuracy_v{model_name}.png')
plt.show()
plt.figure(figsize=(12,5))

# Loss
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(f'model_loss_v{model_name}.png')
plt.show()



"""
Testowanie modelu
"""
model = load_model(f'best_{model_name}{model_suffix}')
loss, accuracy = model.evaluate(test_dataset, verbose=1)

print(f'\nSkuteczność na zbiorze testowym: {accuracy*100:.2f}%')
print(f'Strata na zbiorze testowym: {loss:.6f}')



"""
Zapisanie modelu
"""
model.save(f'{model_name}{model_suffix}')



"""
Zapis do pliku
"""
summary_to_file = {
    'image_size': image_size,
    'batch_size': batch_size,
    'seed': seed,
    'epochs': epochs,
    'model': model_name,
    'test_accuracy': f'{accuracy*100:.2f}%',
    'test_loss': f'{loss:.4f}'
}

with open(f'summary_{model_name}{model_suffix}.json', 'w') as f:
    json.dump(summary_to_file, f, indent=4, ensure_ascii=False)

history_df = pd.DataFrame(history.history)
history_df.to_csv(f'train_history_{model_name}{model_suffix}.csv', index_label='epoch')

"""
Analiza pomyłek
"""

# Nazwy klas zgodne z kolejnością wyjść modelu
class_names = test_dataset.class_names
class_labels = np.arange(len(class_names))

# Rzeczywiste etykiety ze zbioru testowego
y_true = np.concatenate([
    labels.numpy() for images, labels in test_dataset
])

# Predykcje modelu
y_prob = model.predict(test_dataset, verbose=1)
y_pred = np.argmax(y_prob, axis=1)

# Kontrola zgodności
print("Liczba przykładów:", len(y_true))
print("Liczba predykcji:", len(y_pred))
print("Accuracy:", accuracy_score(y_true, y_pred))

# CLASSIFICATION REPORT
report = classification_report(
    y_true,
    y_pred,
    labels=class_labels,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nCLASSIFICATION REPORT:\n")
print(report)

# Zapis raportu do pliku
report_dict = classification_report(
    y_true,
    y_pred,
    labels=class_labels,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(
    f'classification_report_{model_name}.csv',
    encoding='utf-8-sig'
)

# MACIERZ POMYŁEK - ZNORMALIZOWANA
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=class_labels
)

cm_normalized = confusion_matrix(
    y_true,
    y_pred,
    labels=class_labels,
    normalize='true'
)

# Eksport do pliku tekstowego
txt_path = f'confusion_matrix_normalized_{model_name}.txt'

# Szerokość kolumny
column_width = 9

with open(txt_path, 'w', encoding='utf-8') as file:

    file.write("ZNORMALIZOWANA MACIERZ POMYŁEK - CNN\n")
    file.write("=" * 120 + "\n\n")

    file.write("Wiersze: klasy rzeczywiste\n")
    file.write("Kolumny: klasy przewidziane przez model\n")
    file.write("Wartości: procent poprawnych/błędnych klasyfikacji w obrębie klasy rzeczywistej\n\n")

    # Nagłówek kolumn
    file.write("KLASA".ljust(column_width))

    for class_name in class_names:
        file.write(class_name.rjust(column_width))

    file.write("\n")
    file.write("-" * (column_width * (len(class_names) + 1)) + "\n")

    # Wiersze macierzy
    for i, class_name in enumerate(class_names):

        file.write(class_name.ljust(column_width))

        for j in range(len(class_names)):

            value = cm_normalized[i, j] * 100

            file.write(f"{value:>{column_width - 1}.1f}%")

        file.write("\n")

    file.write("\n")
    file.write("=" * 120 + "\n")
    file.write("INTERPRETACJA:\n")
    file.write("- Wartości na przekątnej oznaczają poprawne klasyfikacje.\n")
    file.write("- Wartości poza przekątną oznaczają pomyłki modelu.\n")
    file.write("- Każdy wiersz sumuje się do 100% (o ile klasa występuje w zbiorze testowym).\n")

print(f"Macierz pomyłek zapisana do pliku: {txt_path}")

# MACIERZ POMYŁEK - NIEZNORMALIZOWANA
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=class_labels
)

# Eksport do pliku tekstowego
txt_path = f'confusion_matrix_{model_name}.txt'

# Szerokość kolumny
column_width = 12

with open(txt_path, 'w', encoding='utf-8') as file:

    file.write("NIEZNORMALIZOWANA MACIERZ POMYŁEK - CNN\n")
    file.write("=" * 150 + "\n\n")

    file.write("Wiersze: klasy rzeczywiste\n")
    file.write("Kolumny: klasy przewidziane przez model\n")
    file.write("Wartości: liczba poprawnych/błędnych klasyfikacji\n")
    file.write("LICZEBNOŚĆ: całkowita liczba próbek danej klasy rzeczywistej\n\n")

    # Nagłówek kolumn
    file.write("KLASA".ljust(column_width))

    for class_name in class_names:
        file.write(class_name.rjust(column_width))

    file.write("LICZEBNOŚĆ".rjust(column_width))
    file.write("\n")

    file.write("-" * (column_width * (len(class_names) + 2)) + "\n")

    # Wiersze macierzy
    for i, class_name in enumerate(class_names):

        file.write(class_name.ljust(column_width))

        for j in range(len(class_names)):

            value = cm[i, j]

            file.write(f"{value:>{column_width}d}")

        # Suma próbek danej klasy rzeczywistej
        class_count = cm[i].sum()

        file.write(f"{class_count:>{column_width}d}")
        file.write("\n")

    # Podsumowanie
    file.write("-" * (column_width * (len(class_names) + 2)) + "\n")

    total_samples = cm.sum()
    correct_predictions = cm.trace()

    file.write(f"{'SUMA'.ljust(column_width)}")

    for j in range(len(class_names)):
        file.write(f"{cm[:, j].sum():>{column_width}d}")

    file.write(f"{total_samples:>{column_width}d}\n")

    file.write("\n")
    file.write("=" * 150 + "\n")
    file.write("INTERPRETACJA:\n")
    file.write("- Wartości na przekątnej oznaczają liczbę poprawnych klasyfikacji.\n")
    file.write("- Wartości poza przekątną oznaczają liczbę pomyłek modelu.\n")
    file.write("- LICZEBNOŚĆ oznacza liczbę próbek danej klasy rzeczywistej.\n")
    file.write("- SUMA oznacza liczbę próbek przypisanych do poszczególnych klas przez model.\n")
    file.write(f"- Łączna liczba próbek testowych: {total_samples}\n")
    file.write(f"- Liczba poprawnych klasyfikacji: {correct_predictions}\n")

print(f"Macierz pomyłek zapisana do pliku: {txt_path}")

# NAJCZĘSTSZE POMYŁKI MODELU

txt_errors_path = f'most_common_errors_{model_name}.txt'

errors = []

for i, true_class in enumerate(class_names):

    total = np.sum(cm[i])

    for j, predicted_class in enumerate(class_names):

        if i == j:
            continue

        count = cm[i, j]

        if count > 0:
            percentage = count / total * 100

            errors.append((
                true_class,
                predicted_class,
                int(count),
                percentage
            ))

# Sortowanie od największej liczby błędów
errors.sort(key=lambda x: x[2], reverse=True)

with open(txt_errors_path, 'w', encoding='utf-8') as file:

    file.write("NAJCZĘSTSZE POMYŁKI MODELU CNN\n")
    file.write("=" * 75 + "\n\n")

    file.write(
        f"{'Klasa rzeczywista':<22}"
        f"{'Rozpoznano jako':<22}"
        f"{'Liczba':>10}"
        f"{'Udział':>12}\n"
    )

    file.write("-" * 66 + "\n")

    for true_class, predicted_class, count, percentage in errors[:100]:

        file.write(
            f"{true_class:<22}"
            f"{predicted_class:<22}"
            f"{count:>10}"
            f"{percentage:>11.1f}%\n"
        )

print(f"Lista pomyłek zapisana do pliku: {txt_errors_path}")