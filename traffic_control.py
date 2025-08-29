import pandas as pd
import numpy as np
import time
import threading
from datetime import datetime
import win32com.client
import os
import tensorflow as tf
import logging
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import Dense, Dropout  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore
import random
from collections import deque

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TrafficControlSystem:
    def __init__(self,
                model_path=r"C:\Users\pnyam\Desktop\Traffic_Control\venv\dqn_model_improved.h5", csv_path=r"C:\Users\Public\Documents\PTV Vision\PTV Vissim 2025\2nd Prototype\TrafficDataCollection\2nd Prototype_Data Collection Results.csv"):
        self.model_path = model_path
        self.csv_path = csv_path
        self.model = None
        self.traffic_data = None
        self.running = False
        self.current_sim_run = 183  # Start from highest SimRun number
        self.min_sim_run = 141      # Minimum SimRun number
        self.running = False
        self.time_intervals = ["0-360", "360-720", "720-1080", "1080-1440"]
        self.intersection_1_group_a = ["1: BR1,BR11", "7: BR3,BR33"]  # Group A
        self.intersection_1_group_b = ["5: BR2,BR22", "3: BR4,BR44"]  # Group B
        self.intersection_2_group_a = ["9: JR5,JR55", "13: JR7,JR77"]  # Group A
        self.intersection_2_group_b = ["11: JR6,JR66", "15: JR8,JR88"]  # Group B
        self.load_model()
        self.load_traffic_data()

    def load_model(self):
        try:
            if os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path, compile=False)
                logger.info(f"✅ DQN Model loaded successfully from {self.model_path}")
            else:
                logger.warning(f"⚠️ Model not found at {self.model_path}")
                self.model = None
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            self.model = None

    def load_traffic_data(self):
        try:
            if self.csv_path and os.path.exists(self.csv_path):
                # Load CSV file with semicolon separator
                self.traffic_data = pd.read_csv(self.csv_path, sep=';')
                # Validate required columns
                required_columns = ['SimRun', 'TimeInt', 'DataCollectionMeasurement', 'Vehs(All)']
                missing_columns = [col for col in required_columns if col not in self.traffic_data.columns]
                if missing_columns:
                    logger.error(f"❌ Missing required columns: {missing_columns}")
                    self.traffic_data = None
                    return
                # Display loaded data information
                logger.info(f"✅ Traffic data loaded from {self.csv_path}")
                logger.info(f"📊 Data shape: {self.traffic_data.shape}")
                # Extract numeric SimRun values with improved logic
                sim_runs = []
                for run in self.traffic_data['SimRun'].unique():
                    try:
                        # Try to convert to numeric
                        if pd.notna(run):  # Check if not NaN
                            if isinstance(run, str):
                                # Try to convert string to number
                                numeric_run = pd.to_numeric(run, errors='coerce')
                                if pd.notna(numeric_run):
                                    sim_runs.append(int(numeric_run))
                            elif isinstance(run, (int, float)) and not pd.isna(run):
                                sim_runs.append(int(run))
                    except (ValueError, TypeError):
                        continue
                # Filter SimRuns to be >= 141 and sort in descending order
                sim_runs = sorted([run for run in sim_runs if run >= 141], reverse=True)
                if sim_runs:
                    self.current_sim_run = max(sim_runs)
                    self.min_sim_run = 141  # Set minimum to 141 as specified
                    logger.info(f"🎯 SimRun range: {self.min_sim_run} to {self.current_sim_run}")
                    logger.info(f"📋 Available SimRuns: {sim_runs[:10]}{'...' if len(sim_runs) > 10 else ''}")
                else:
                    logger.error("❌ No valid SimRun values found in the data (>= 141).")
                    self.traffic_data = None
            else:
                logger.error(f"❌ CSV file not found at: {self.csv_path}")
                self.traffic_data = None
        except Exception as e:
            logger.error(f"❌ Error loading traffic data: {e}")
            self.traffic_data = None

    def get_vehicle_count(self, sim_run, time_interval, lane_measurement):
        if self.traffic_data is None:
            logger.warning("⚠️ Traffic data not loaded. Cannot retrieve vehicle count.")
            return 0
        try:
            # Filter data for specific conditions
            filtered_data = self.traffic_data[
                (self.traffic_data['SimRun'] == sim_run) &
                (self.traffic_data['TimeInt'] == time_interval) &
                (self.traffic_data['DataCollectionMeasurement'] == lane_measurement)
            ]
            if not filtered_data.empty:
                # Get vehicle count and handle missing or NaN values
                if 'Vehs(All)' in filtered_data.columns:
                    count = filtered_data['Vehs(All)'].iloc[0]
                    logger.debug(f"🔍 Found vehicle count for SimRun={sim_run}, TimeInt={time_interval}, Lane={lane_measurement}: {count}")
                    return int(count) if pd.notna(count) else 0
                else:
                    logger.warning(f"⚠️ Vehicle count column 'Vehs(All)' not found for {lane_measurement}")
                    return 0
            else:
                logger.debug(f"🔍 No matching data found for SimRun={sim_run}, TimeInt={time_interval}, Lane={lane_measurement}")
                return 0
        except Exception as e:
            logger.warning(f"⚠️ Error getting vehicle count for {lane_measurement}: {e}")
            return 0

    def process_intersection_comparison(self, sim_run, time_interval):
        print(f"\n{'='*80}")
        print(f"🚦 TRAFFIC SIGNAL OPTIMISATION - SimRun {sim_run} - TimeInt {time_interval}")
        print(f"⏰ Timestamp: {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'='*80}")
        # INTERSECTION 1: Ninth Avenue and Fort St
        intersection_1_group_a_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane)
            for lane in self.intersection_1_group_a
        )
        intersection_1_group_b_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane)
            for lane in self.intersection_1_group_b
        )
        print(f"🔍 INTERSECTION 1: Ninth Avenue and Fort St (TimeInt = {time_interval})")
        print("📊 Group A Vehicle Counts:")
        for lane in self.intersection_1_group_a:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        print("📊 Group B Vehicle Counts:")
        for lane in self.intersection_1_group_b:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        print("\n📈 COMPARISON:")
        print(f"   • Group A Total ({self.intersection_1_group_a[0]} and {self.intersection_1_group_a[1]}): {intersection_1_group_a_count} vehicles")
        print(f"   • Group B Total ({self.intersection_1_group_b[0]} and {self.intersection_1_group_b[1]}): {intersection_1_group_b_count} vehicles")
        # Make decision for Intersection 1
        intersection_1_comparison = intersection_1_group_a_count > intersection_1_group_b_count
        print("\n🚨 INTERSECTION 1 DECISION:")
        if intersection_1_comparison:
            print(f"   ✅ Decision = Green for {self.intersection_1_group_a[0]} and {self.intersection_1_group_a[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_1_group_b[0]} and {self.intersection_1_group_b[1]} (Action = 0)")
        else:
            print(f"   ✅ Decision = Green for {self.intersection_1_group_b[0]} and {self.intersection_1_group_b[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_1_group_a[0]} and {self.intersection_1_group_a[1]} (Action = 0)")
        # INTERSECTION 2: Ninth Avenue and Hebert Chitepo St
        intersection_2_group_a_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane)
            for lane in self.intersection_2_group_a
        )
        intersection_2_group_b_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane)
            for lane in self.intersection_2_group_b
        )
        print(f"\n🔍 INTERSECTION 2: Ninth Avenue and Hebert Chitepo St (TimeInt = {time_interval})")
        print("📊 Group A Vehicle Counts:")
        for lane in self.intersection_2_group_a:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        print("📊 Group B Vehicle Counts:")
        for lane in self.intersection_2_group_b:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        print("\n📈 COMPARISON:")
        print(f"   • Group A Total ({self.intersection_2_group_a[0]} and {self.intersection_2_group_a[1]}): {intersection_2_group_a_count} vehicles")
        print(f"   • Group B Total ({self.intersection_2_group_b[0]} and {self.intersection_2_group_b[1]}): {intersection_2_group_b_count} vehicles")
        # Make decision for Intersection 2
        intersection_2_comparison = intersection_2_group_a_count > intersection_2_group_b_count
        print("\n🚨 INTERSECTION 2 DECISION:")
        if intersection_2_comparison:
            print(f"   ✅ Decision = Green for {self.intersection_2_group_a[0]} and {self.intersection_2_group_a[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_2_group_b[0]} and {self.intersection_2_group_b[1]} (Action = 0)")
        else:
            print(f"   ✅ Decision = Green for {self.intersection_2_group_b[0]} and {self.intersection_2_group_b[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_2_group_a[0]} and {self.intersection_2_group_a[1]} (Action = 0)")

    def start_real_time_simulation(self, duration_seconds=90):
        if self.traffic_data is None:
            logger.error("❌ No traffic data available. Cannot start simulation.")
            return
        print(f"\n🚀 STARTING REAL-TIME TRAFFIC CONTROL SIMULATION")
        print(f"⏱️ Duration: {duration_seconds} seconds")
        print(f"🎯 Processing SimRun data from {self.current_sim_run} down to {self.min_sim_run}")
        print(f"⏳ Time Intervals: {', '.join(self.time_intervals)}")
        print(f"{'='*80}")
        self.running = True
        start_time = time.time()
        cycle_count = 0
        try:
            while self.running and (time.time() - start_time) < duration_seconds:
                if isinstance(self.current_sim_run, (int, float)):
                    if self.current_sim_run < self.min_sim_run:
                        logger.info("🔄 Reached minimum SimRun, cycling back to start...")
                        # Get all valid SimRuns >= 141 and reset to maximum
                        valid_sim_runs = []
                        for run in self.traffic_data['SimRun'].unique():
                            try:
                                if pd.notna(run):
                                    if isinstance(run, str):
                                        numeric_run = pd.to_numeric(run, errors='coerce')
                                        if pd.notna(numeric_run) and int(numeric_run) >= 141:
                                            valid_sim_runs.append(int(numeric_run))
                                    elif isinstance(run, (int, float)) and not pd.isna(run) and int(run) >= 141:
                                        valid_sim_runs.append(int(run))
                            except (ValueError, TypeError):
                                continue
                        if valid_sim_runs:
                            self.current_sim_run = max(valid_sim_runs)
                        time.sleep(2)
                        continue
                    # Process current simulation run
                    logger.info(f"🔄 Processing SimRun {self.current_sim_run}...")
                    for time_interval in self.time_intervals:
                        self.process_intersection_comparison(self.current_sim_run, time_interval)
                        time.sleep(1)  # Simulate processing delay
                    # Move to next simulation run (going down)
                    self.current_sim_run -= 1
                    time.sleep(2)  # Wait before next SimRun processing
                    cycle_count += 1
                else:
                    logger.error("❌ Invalid SimRun value. Resetting to maximum valid SimRun.")
                    # Reset to maximum valid SimRun >= 141
                    valid_sim_runs = []
                    for run in self.traffic_data['SimRun'].unique():
                        try:
                            if pd.notna(run):
                                if isinstance(run, str):
                                    numeric_run = pd.to_numeric(run, errors='coerce')
                                    if pd.notna(numeric_run) and int(numeric_run) >= 141:
                                        valid_sim_runs.append(int(numeric_run))
                                elif isinstance(run, (int, float)) and not pd.isna(run) and int(run) >= 141:
                                    valid_sim_runs.append(int(run))
                        except (ValueError, TypeError):
                            continue
                    if valid_sim_runs:
                        self.current_sim_run = max(valid_sim_runs)
                    else:
                        logger.error("❌ No valid SimRun values found. Stopping simulation.")
                        break
        except KeyboardInterrupt:
            logger.info("\n⏹️ Simulation stopped by user")
        finally:
            self.running = False
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f"\n{'='*80}")
            print("📊 SIMULATION SUMMARY")
            print(f"{'='*80}")
            print(f"⏱️ Total Duration: {elapsed_time:.1f} seconds")
            print(f"🔄 SimRuns Processed: {cycle_count}")
            print(f"📈 Average Processing Time per SimRun: {elapsed_time / max(cycle_count, 1):.2f} seconds")
            print(f"✅ Real-time traffic simulation completed successfully!")
            print(f"{'='*80}")

def main():
    """Main function to run the traffic control system."""
    print("🚦 REAL-TIME TRAFFIC SIGNAL OPTIMISATION SYSTEM")
    print("=====================================")
    # Specify the correct paths for the model and CSV file
    model_path = r"C:\Users\pnyam\Desktop\Traffic_Control\venv\dqn_model_improved.h5"
    csv_path = r"C:\Users\Public\Documents\PTV Vision\PTV Vissim 2025\2nd Prototype\TrafficDataCollection\2nd Prototype_Data Collection Results.csv"
    # Initialize the traffic control system with the correct paths
    controller = TrafficControlSystem(model_path=model_path, csv_path=csv_path)
    try:
        # Start the real-time simulation for 90 seconds
        controller.start_real_time_simulation(duration_seconds=90)
    except Exception as e:
        logger.error(f"❌ Error in main execution: {e}")
    finally:
        print("\n👋 Traffic Control System shutting down...")
if __name__ == "__main__":
    main()