import vissim_camera
import traffic_control as rule_based
import traffic_control2 as dqn_based

def main():
    print("🎬 STEP 1: Run VISSIM Camera Module")
    vissim_camera.main()  # Run the VISSIM camera script logic
    print("\n🎬 STEP 2: Run Rule-Based Traffic Control System")
    rule_system = rule_based.TrafficControlSystem()
    rule_system.start_real_time_simulation(duration_seconds=30)
    print("\n🎬 STEP 3: Run DQN-Based Traffic Control System")
    dqn_system = dqn_based.TrafficControlSystem()
    dqn_system.start_real_time_simulation(duration_seconds=30)
if __name__ == "__main__":
    main()