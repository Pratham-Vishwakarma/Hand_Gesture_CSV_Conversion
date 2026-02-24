import cv2
import os
import csv
from skimage.feature import hog

dataset_path = "dataset"
output_csv = "gesture_features.csv"

classes = ["fist", "hand", "L", "vertical"]
label_map = {name: idx for idx, name in enumerate(classes)}
splits = ["test", "train"] 

with open(output_csv, mode='w', newline='') as file:
    writer = csv.writer(file)

    example_img = cv2.imread(
        os.path.join(dataset_path, "test", "fist",
        os.listdir(os.path.join(dataset_path, "test", "fist"))[0]),
        cv2.IMREAD_GRAYSCALE
    )

    example_img = cv2.resize(example_img, (128, 128))
    example_features = hog(
        example_img,
        pixels_per_cell=(16,16),
        cells_per_block=(2,2),
        feature_vector=True
    )

    header = [f"f{i}" for i in range(len(example_features))]
    header.append("label")
    writer.writerow(header)

    for class_name in classes:
        for split in splits:
            folder_path = os.path.join(dataset_path, split, class_name)

            for image_name in os.listdir(folder_path):
                image_path = os.path.join(folder_path, image_name)

                img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (128, 128))

                features = hog(
                    img,
                    pixels_per_cell=(16, 16),
                    cells_per_block=(2, 2),
                    feature_vector=True
                )

                numeric_label = label_map[class_name]

                row = list(features)
                row.append(numeric_label)
                writer.writerow(row)

print("CSV created successfully!")