import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

path_dataset = os.path.join('.', 'PTSD_znaki_v7', 'train')
target_count = 200

# Agumentacja zdięć
datagen_normal = ImageDataGenerator(
    rotation_range=10,

    width_shift_range=0.10,
    height_shift_range=0.10,

    shear_range=6.0,
    zoom_range=[0.75, 1.25],

    brightness_range=[0.60, 1.40],

    channel_shift_range=25.0,

    fill_mode='reflect'
)

# Agumentacja zdięć bez obratu
datagen_safe = ImageDataGenerator(
    rotation_range=0,

    width_shift_range=0.10,
    height_shift_range=0.10,

    shear_range=6.0,
    zoom_range=[0.75, 1.25],

    brightness_range=[0.60, 1.40],

    channel_shift_range=25.0,

    fill_mode='reflect'
)

for class_name in os.listdir(path_dataset):
    class_path = os.path.join(path_dataset, class_name)

    existing_files = [os.path.join(class_path, f) for f in os.listdir(class_path)]
    current_count = len(existing_files)
    
    print(f'Klasa: {class_name:5} | Zdjęć: {current_count:4}')

    if current_count >= target_count or current_count == 0:
        print(f'Klasa: {class_name:5} | Zdjęć: {current_count:4} | Dodano: 0')
        continue
        
    needed = target_count - current_count
    generated = 0
    file_idx = 0
    
    while generated < needed:
        img_path = existing_files[file_idx % current_count]
        file_idx += 1
        
        img = load_img(img_path)
        x = img_to_array(img).reshape((1,) + img_to_array(img).shape)
        
        if class_name in ['C-2', 'C-4', 'C-5', 'C-6', 'C-7', 'C-9', 'C-10', 'D-3']:
            for _ in datagen_safe.flow(x, batch_size=1, save_to_dir=class_path, save_prefix='aug', save_format='jpg'):
                generated += 1
                break

        else:
            for _ in datagen_normal.flow(x, batch_size=1, save_to_dir=class_path, save_prefix='aug2', save_format='jpg'):
                generated += 1
                break

    print(f'Klasa: {class_name:5} | Zdjęć: {current_count:4} | Dodano: {needed}')

print('Zakończono balansowanie zbioru!')
