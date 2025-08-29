import pandas as pd
import numpy as np
import time
import threading
from datetime import datetime
import os
import tensorflow as tf
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TrafficControlSystem:
    def __init__(self, 
                 model_path=r"C:\Users\pnyam\Desktop\Traffic_Control\venv\dqn_model_improved.h5", 
                 csv_path=r"C:\Users\Public\Documents\PTV Vision\PTV Vissim 2025\2nd Prototype\TrafficDataCollection\2nd Prototype_Data Collection Results.csv"):
        """
        Initialize the Traffic Control System.
        Args:
            model_path: Path to the DQN model file.
            csv_path: Path to the CSV file containing traffic data.
        """
        self.model_path = model_path
        self.csv_path = csv_path
        self.model = None
        self.traffic_data = None
        self.current_sim_run = 183  # Start from highest SimRun number
        self.min_sim_run = 141      # Minimum SimRun number
        self.running = False
        
        # Time intervals to process
        self.time_intervals = ["0-360", "360-720", "720-1080", "1080-1440"]
        
        # Lane mappings for intersections (exact as specified)
        self.intersection_1_group_a = ["1: BR1,BR11", "7: BR3,BR33"]  # Group A
        self.intersection_1_group_b = ["5: BR2,BR22", "3: BR4,BR44"]  # Group B
        self.intersection_2_group_a = ["9: JR5,JR55", "13: JR7,JR77"]  # Group A
        self.intersection_2_group_b = ["11: JR6,JR66", "15: JR8,JR88"]  # Group B
        
        # Initialize system
        self.load_model()
        self.load_traffic_data()

    def load_model(self):
        """Load the trained DQN model."""
        try:
            if os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
                logger.info(f"✅ DQN Model loaded successfully from {self.model_path}")
            else:
                logger.warning(f"⚠️ Model not found at {self.model_path}")
                self.model = None
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            self.model = None

    def load_traffic_data(self):
        """Load traffic data from CSV file."""
        try:
            if self.csv_path and os.path.exists(self.csv_path):
                # Load CSV file with semicolon separator
                self.traffic_data = pd.read_csv(self.csv_path, sep=';')
                
                # Validate required columns
                required_columns = [
                    'SimRun', 'TimeInt', 'DataCollectionMeasurement', 'Vehs(All)'
                ]
                missing_columns = [col for col in required_columns if col not in self.traffic_data.columns]
                if missing_columns:
                    logger.error(f"❌ Missing required columns: {missing_columns}")
                    self.traffic_data = None
                    return
                
                # Display loaded data information
                logger.info(f"✅ Traffic data loaded from {self.csv_path}")
                logger.info(f"📊 Data shape: {self.traffic_data.shape}")
                
                # Display available SimRun values
                sim_runs = sorted(self.traffic_data['SimRun'].unique(), reverse=True)
                logger.info(
                    f"📈 Available SimRun values: {sim_runs[:10]}..." 
                    if len(sim_runs) > 10 else f"📈 Available SimRun values: {sim_runs}"
                )
                
                # Update SimRun range based on actual data
                if sim_runs:
                    self.current_sim_run = max(sim_runs)
                    self.min_sim_run = min(sim_runs)
                    logger.info(f"🎯 SimRun range: {self.min_sim_run} to {self.current_sim_run}")
                else:
                    logger.error("❌ No SimRun values found in the data.")
                    self.traffic_data = None
            else:
                logger.error(f"❌ CSV file not found at: {self.csv_path}")
                self.traffic_data = None
        except Exception as e:
            logger.error(f"❌ Error loading traffic data: {e}")
            self.traffic_data = None

    def get_vehicle_count(self, sim_run, time_interval, lane_measurement):
        """
        Get vehicle count for specific SimRun, TimeInt, and lane measurement.
        Args:
            sim_run (int): Simulation run number.
            time_interval (str): Time interval (e.g., "0-360").
            lane_measurement (str): Lane or measurement point (e.g., "1: BR1,BR11").
        Returns:
            int: Vehicle count.
        """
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
                    return int(count) if pd.notna(count) else 0
                else:
                    logger.warning(f"⚠️ Vehicle count column not found for {lane_measurement}")
                    return 0
            else:
                logger.warning(
                    f"⚠️ No data found for SimRun={sim_run}, TimeInt={time_interval}, Lane={lane_measurement}"
                )
                return 0
        except Exception as e:
            logger.warning(f"⚠️ Error getting vehicle count for {lane_measurement}: {e}")
            return 0

    def dqn_decision(self, state):
        """
        Use the DQN model to make a decision based on the current state.
        Args:
            state (list): Current state representation (e.g., vehicle counts for lanes).
        Returns:
            int: Action (0 or 1) determined by the DQN model.
        """
        if self.model is None:
            logger.warning("⚠️ DQN model not loaded. Using default action.")
            return 0  # Default action
        
        try:
            # Convert state to a NumPy array and reshape for model input
            state = np.array(state).reshape(1, -1)
            
            # Predict action using the DQN model
            q_values = self.model.predict(state, verbose=0)
            action = np.argmax(q_values)
            logger.info(f"🤖 DQN Decision: Action = {action}")
            return action
        except Exception as e:
            logger.error(f"❌ Error making DQN decision: {e}")
            return 0  # Default action

    def process_intersection_comparison(self, sim_run, time_interval):
        """Process traffic comparison for both intersections at given SimRun and TimeInt."""
        print(f"\n{'='*80}")
        print(f"🚦 TRAFFIC SIGNAL OPTIMISATION - SimRun {sim_run} - TimeInt {time_interval}")
        print(f"⏰ Timestamp: {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'='*80}")
        
        # INTERSECTION 1: Ninth Avenue and Fort St
        print(f"🔍 INTERSECTION 1: Ninth Avenue and Fort St (TimeInt = {time_interval})")
        
        # Get vehicle counts for Intersection 1
        intersection_1_group_a_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane) 
            for lane in self.intersection_1_group_a
        )
        intersection_1_group_b_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane) 
            for lane in self.intersection_1_group_b
        )
        
        print("📊 Group A Vehicle Counts:")
        for lane in self.intersection_1_group_a:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        
        print("📊 Group B Vehicle Counts:")
        for lane in self.intersection_1_group_b:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        
        # State for DQN (vehicle counts for both groups)
        state = [intersection_1_group_a_count, intersection_1_group_b_count]
        action = self.dqn_decision(state)
        
        print("\n📈 COMPARISON:")
        print(f"   • Group A Total ({self.intersection_1_group_a[0]} and {self.intersection_1_group_a[1]}): {intersection_1_group_a_count} vehicles")
        print(f"   • Group B Total ({self.intersection_1_group_b[0]} and {self.intersection_1_group_b[1]}): {intersection_1_group_b_count} vehicles")
        
        print("\n🚨 INTERSECTION 1 DECISION:")
        if action == 1:
            print(f"   ✅ Decision = Green for {self.intersection_1_group_a[0]} and {self.intersection_1_group_a[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_1_group_b[0]} and {self.intersection_1_group_b[1]} (Action = 0)")
        else:
            print(f"   ✅ Decision = Green for {self.intersection_1_group_b[0]} and {self.intersection_1_group_b[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_1_group_a[0]} and {self.intersection_1_group_a[1]} (Action = 0)")
        
        # INTERSECTION 2: Ninth Avenue and Hebert Chitepo St
        print(f"\n🔍 INTERSECTION 2: Ninth Avenue and Hebert Chitepo St (TimeInt = {time_interval})")
        
        # Get vehicle counts for Intersection 2
        intersection_2_group_a_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane) 
            for lane in self.intersection_2_group_a
        )
        intersection_2_group_b_count = sum(
            self.get_vehicle_count(sim_run, time_interval, lane) 
            for lane in self.intersection_2_group_b
        )
        
        print("📊 Group A Vehicle Counts:")
        for lane in self.intersection_2_group_a:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        
        print("📊 Group B Vehicle Counts:")
        for lane in self.intersection_2_group_b:
            count = self.get_vehicle_count(sim_run, time_interval, lane)
            print(f"   • {lane}: {count} vehicles")
        
        # State for DQN (vehicle counts for both groups)
        state = [intersection_2_group_a_count, intersection_2_group_b_count]
        action = self.dqn_decision(state)
        
        print("\n📈 COMPARISON:")
        print(f"   • Group A Total ({self.intersection_2_group_a[0]} and {self.intersection_2_group_a[1]}): {intersection_2_group_a_count} vehicles")
        print(f"   • Group B Total ({self.intersection_2_group_b[0]} and {self.intersection_2_group_b[1]}): {intersection_2_group_b_count} vehicles")
        
        print("\n🚨 INTERSECTION 2 DECISION:")
        if action == 1:
            print(f"   ✅ Decision = Green for {self.intersection_2_group_a[0]} and {self.intersection_2_group_a[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_2_group_b[0]} and {self.intersection_2_group_b[1]} (Action = 0)")
        else:
            print(f"   ✅ Decision = Green for {self.intersection_2_group_b[0]} and {self.intersection_2_group_b[1]} (Action = 1)")
            print(f"   🔴 Decision = Red for {self.intersection_2_group_a[0]} and {self.intersection_2_group_a[1]} (Action = 0)")

    def start_real_time_simulation(self, duration_seconds=90):
        """
        Start real-time traffic simulation for a specified duration.
        Args:
            duration_seconds (int): Duration of the simulation in seconds.
        """
        if self.traffic_data is None:
            logger.error("❌ No traffic data available. Cannot start simulation.")
            return
        
        print(f"\n🚀 STARTING REAL-TIME TRAFFIC CONTROL SIMULATION")
        print(f"⏱️ Duration: {duration_seconds} seconds")
        print(f"🎯 Processing SimRun data from {self.current_sim_run} down to {self.min_sim_run}")
        print(f"⏳ Time Intervals: 0-360, 360-720, 720-1080, 1080-1440")
        print(f"{'='*80}")
        
        self.running = True
        start_time = time.time()
        cycle_count = 0
        
        try:
            while self.running and (time.time() - start_time) < duration_seconds:
                # Check if we have valid SimRun
                if self.current_sim_run < self.min_sim_run:
                    logger.info("🔄 Reached minimum SimRun, cycling back to start...")
                    self.current_sim_run = max(self.traffic_data['SimRun'].unique())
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