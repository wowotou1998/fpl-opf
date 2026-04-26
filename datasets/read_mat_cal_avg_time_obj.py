import scipy.io as sio
import numpy as np
import os
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(__file__)))

def compute_averages(mat_file_path):
    """
    Read MATLAB .mat file, calculate average values of Obj and Time.

    Args:
        mat_file_path (str): .mat file path.

    Returns:
        tuple: (avg_Obj, avg_Time)
    """
    # Load .mat file
    mat_data = sio.loadmat(mat_file_path)

    # Extract variables (supports shapes (1, N) or (N,))
    Obj = mat_data['Obj']
    Time = mat_data['Time']

    # Calculate mean (automatically flattened to 1D)
    avg_Obj = np.mean(Obj)
    avg_Time = np.mean(Time)

    # Print results
    print(f"Average Obj:  {avg_Obj}")
    print(f"Average Time: {avg_Time}")
    print(f"Average Time * 2000: {avg_Time*2000}")

    return avg_Obj, avg_Time

if __name__ == "__main__":
    # print(os.pwd)
    current_directory = os.getcwd()
    print(current_directory)
    file_path = os.path.join("datasets","acopf500(N10000)_gaurantee_dataset_for_train.mat")
    print(file_path)
    compute_averages(file_path)