import seaborn as sns; sns.set(style='whitegrid')

import os
import numpy as np
import csv
import argparse

def resize_array(array, target_shape):
    current_shape = array.shape

    # Create an empty array with the target shape
    resized_array = np.zeros(target_shape, dtype=array.dtype)

    # Determine the dimensions to crop
    crop_dims = [min(target_shape[i], current_shape[i]) for i in range(array.ndim)]

    # Crop the original array
    cropped_array = array[tuple(slice(0, dim) for dim in crop_dims)]

    # Assign the cropped array to the resized array
    resized_array[tuple(slice(0, dim) for dim in crop_dims)] = cropped_array

    return resized_array

# Define the directory containing the numpy arrays
directory = r"D:\pro\BC_RadiogenomicGAN\rmi_data\percentile"

# Parse command line arguments for optional CSV output
parser = argparse.ArgumentParser()
parser.add_argument('--csv_path', type=str, default='', help='Path to save CSV file with file names and shapes')
args = parser.parse_args()

# Initialize list to store file info
file_info = []

# Iterate through the files in the directory
for filename in os.listdir(directory):
    if filename.endswith(".npy"):
        filepath = os.path.join(directory, filename)

        # Load the numpy array
        array = np.load(filepath)

        print(array.shape)

        # Store file info if CSV path is specified
        if args.csv_path:
            file_info.append([filename, *array.shape])

        # Resize the array to the target shape
        resized_array = resize_array(array, (32, 128, 128))

        # Delete the original file
        os.remove(filepath)

        # Save the resized array as a new numpy file with the same filename
        np.save(filepath, resized_array)

# Save file info to CSV if path is specified
if args.csv_path and file_info:
    with open(args.csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['filename', 'dim1', 'dim2', 'dim3'])  # Header
        writer.writerows(file_info)
    print(f"File info saved to {args.csv_path}")