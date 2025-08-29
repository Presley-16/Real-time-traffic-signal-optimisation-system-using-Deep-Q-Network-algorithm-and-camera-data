import pandas as pd
import win32com.client
import time
import os
import sys
import subprocess
import vissim_data

def is_vissim_running():
    try:
        tasks = subprocess.check_output('tasklist', creationflags=0x08000000).decode('mbcs')
        return 'VISSIM.exe' in tasks
    except Exception as e:
        print("[⚠️] Could not check running tasks:", e)
        return False

try:
    Vissim = win32com.client.Dispatch("Vissim.Vissim")
    print("[✔️] Connected to VISSIM COM API successfully.")
    use_com = True
except Exception as e:
    print("Failed to connect to VISSIM COM API.")
    if not is_vissim_running():
        print("[🟡] VISSIM already running. Launching application...")
        os.startfile(r"C:\Users\Public\Documents\PTV Vision\PTV Vissim 2025\2nd Prototype\2nd Prototype.inpx")
    vissim_data.open_vissim_file()
    use_com = False
csv_file_path = r"C:\Users\Public\Documents\PTV Vision\PTV Vissim 2025\2nd Prototype\TrafficDataCollection\2nd Prototype_Data Collection Results.csv"
def read_csv_file():
    try:
        df = pd.read_csv(csv_file_path, delimiter=';')
        df.columns = df.columns.str.strip()
    except Exception as e:
        print(f"[❌] Error reading CSV file: {e}")
        return None
    return df
def extract_latest_simrun_data(df):
    # Convert and clean
    df['SimRun'] = pd.to_numeric(df['SimRun'], errors='coerce')
    df = df.dropna(subset=['SimRun']).copy()
    df['SimRun'] = df['SimRun'].astype(int)

    if df.empty:
        print("🚫 No valid numeric SimRun data available.")
        return
    max_simrun = df['SimRun'].max()
    latest_df = df[df['SimRun'] == max_simrun]
    latest_df = latest_df.dropna(subset=['Vehs(All)', 'OccupRate'])
    print(f"\n📊 Highest SimRun: {max_simrun}\n")
    for _, row in latest_df.iterrows():
        try:
            measurement = str(row['DataCollectionMeasurement']).strip()
            vehs = int(row['Vehs(All)'])
            occup = str(row['OccupRate']).strip()
            if vehs > 0 and occup.lower() != 'nan':
                print(f"• {measurement} | Vehicles: {vehs} | Occupation: {occup}")
        except Exception:
            continue

def stylish_loading(seconds=5):
    spinner = ['|', '/', '-', '\\']
    print("\n🚦 Collecting traffic data (simulated mode)...\n")
    for i in range(seconds):
        sys.stdout.write(f"\r⌛ Collecting... {spinner[i % 4]} {i+1}s elapsed")
        sys.stdout.flush()
        time.sleep(1)
    print("\n✅ Data collection simulation complete.\n")

def main():
    if not use_com:
        stylish_loading(5)
    df = read_csv_file()
    if df is not None:
        extract_latest_simrun_data(df)
    else:
        print("🚫 Could not read data.")
if __name__ == "__main__":
    main()
