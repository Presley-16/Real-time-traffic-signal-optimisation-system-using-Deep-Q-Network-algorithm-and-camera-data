import os

def open_vissim_file():
    vissim_file_path = r"C:\Users\Public\Documents\PTV Vision\PTV Vissim 2025\2nd Prototype\2nd Prototype.inpx"
    try:
        os.startfile(vissim_file_path)
        return True
    except Exception as e:
        return False