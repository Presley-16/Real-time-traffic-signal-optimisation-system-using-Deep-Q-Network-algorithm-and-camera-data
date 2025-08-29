import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Dense, Dropout # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
import random
from collections import deque

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# Paths to datasets
train_data_path = r"C:\Users\pnyam\Desktop\Traffic_Control\Datasets\traffic_data_combined.csv"
simulation_data_path = r"C:\Users\Public\Documents\PTV Vision\PTV Vissim 2025\2nd Prototype\TrafficDataCollection\2nd Prototype_Data Collection Results.csv"

# Load training dataset
print("Loading training data...")
df_train = pd.read_csv(train_data_path)

# Check for required 'Action' column
if 'action' not in df_train.columns:
    raise ValueError("❌ ERROR: Column 'action' not found in the training dataset.")

# Features: all columns starting with P_ or D_
feature_cols = [col for col in df_train.columns if col.startswith('P_') or col.startswith('D_')]
X_train_full = df_train[feature_cols].values

# Labels
y_train_full = df_train['action'].values

print(f"Dataset loaded: {X_train_full.shape[0]} samples, {X_train_full.shape[1]} features")
print(f"Action distribution: {np.bincount(y_train_full)}")

# Normalize features
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_full)

# Train-test split (80/20)
split_idx = int(len(X_train_scaled) * 0.8)
X_train, X_test = X_train_scaled[:split_idx], X_train_scaled[split_idx:]
y_train, y_test = y_train_full[:split_idx], y_train_full[split_idx:]

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# Model definition
input_dim = X_train.shape[1]
num_actions = 2  # 0 or 1

model = Sequential([
    Dense(128, input_dim=input_dim, activation='relu'),
    Dropout(0.2),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(num_actions, activation='linear')
])
model.compile(loss='mse', optimizer=Adam(learning_rate=0.001))

print("Model compiled successfully")

# DQN parameters
episodes = 50  # Reduced for faster training
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.99
batch_size = 32
memory_size = 10000
memory = deque(maxlen=memory_size)

print("Starting training...")

# Optimized training loop
for episode in range(episodes):
    print(f"Starting episode {episode + 1}/{episodes}")
    
    # Shuffle training indices
    idxs = np.arange(len(X_train))
    np.random.shuffle(idxs)
    
    total_reward = 0
    correct = 0
    
    # Process in smaller batches to reduce memory usage
    batch_count = 0
    for i in range(0, len(idxs), batch_size):
        batch_idxs = idxs[i:i+batch_size]
        batch_states = X_train[batch_idxs]
        batch_actions_true = y_train[batch_idxs]
        
        # Batch prediction for efficiency
        if np.random.rand() <= epsilon:
            # Random actions for exploration
            batch_actions_pred = np.random.choice(num_actions, size=len(batch_idxs))
        else:
            # Predict Q-values for the entire batch
            q_values_batch = model.predict(batch_states, verbose=0)
            batch_actions_pred = np.argmax(q_values_batch, axis=1)
        
        # Calculate rewards and accuracy
        for j, (state, action_pred, action_true) in enumerate(zip(batch_states, batch_actions_pred, batch_actions_true)):
            reward = 2 if action_pred == action_true and np.max(state) > 0.7 else 1 if action_pred == action_true else -1 if np.max(state) > 0.7 else 0
            if action_pred == action_true:
                correct += 1
            total_reward += reward
            
            # Store experience in memory
            memory.append((state, action_pred, reward, state))
    
    # Experience replay training
    if len(memory) >= batch_size:
        # Sample random batch from memory
        minibatch = random.sample(memory, batch_size)
        
        # Prepare batch data
        states_batch = np.array([e[0] for e in minibatch])
        actions_batch = np.array([e[1] for e in minibatch])
        rewards_batch = np.array([e[2] for e in minibatch])
        next_states_batch = np.array([e[3] for e in minibatch])
        
        # Predict current Q-values
        current_q_values = model.predict(states_batch, verbose=0)
        
        # Predict future Q-values
        future_q_values = model.predict(next_states_batch, verbose=0)
        
        # Update Q-values
        targets = current_q_values.copy()
        for i in range(batch_size):
            targets[i][actions_batch[i]] = rewards_batch[i] + gamma * np.max(future_q_values[i])
        
        # Train the model
        loss = model.train_on_batch(states_batch, targets)
    else:
        loss = 0
    
    # Update epsilon
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    acc = correct / len(X_train)
    
    print(f"Episode {episode + 1}/{episodes} - Reward: {total_reward:.2f}, Accuracy: {acc:.2f}, Loss: {loss:.4f}, Epsilon: {epsilon:.4f}")

print("Training completed!")

# Evaluate on test set
print("Evaluating on test set...")
q_values_test = model.predict(X_test, verbose=0)
y_pred = np.argmax(q_values_test, axis=1)
final_accuracy = accuracy_score(y_test, y_pred)

print(f"\n✅ Final Model Accuracy on Test Set: {final_accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
save_path = r"C:\Users\pnyam\Desktop\Traffic_Control\venv\dqn_model_improved.h5"
model.save(save_path)
print(f"\n💾 Model saved to: {save_path}")

# Load simulation dataset
print("Loading simulation data...")
df_simulation = pd.read_csv(simulation_data_path, sep=';', decimal=',', encoding='latin1')

print(f"Simulation data loaded: {df_simulation.shape}")
print(f"Simulation columns: {list(df_simulation.columns)}")

# Extract vehicle counts for paired lanes
detector_mapping = {
    "P_Link3": "1: BR1,BR11",
    "D_Link7": "7: BR3,BR33",
    "P_Link10": "5: BR2,BR22",
    "D_Link6": "3: BR4,BR44",
    "P_Link13": "9: JR5,JR55",
    "D_Link1": "13: JR7,JR77",
    "P_Link18": "11: JR6,JR66",
    "D_Link15": "15: JR8,JR88"
}

def extract_vehicle_counts(sim_data, detector_map):
    vehicle_counts = {}
    for key, detector in detector_map.items():
        # Filter data for the specific detector
        detector_data = sim_data[sim_data['DataCollectionMeasurement'] == detector]
        # Extract the sum of 'Vehs(All)' for the detector
        if not detector_data.empty and 'Vehs(All)' in detector_data.columns:
            vehicle_counts[key] = detector_data['Vehs(All)'].sum()
        else:
            vehicle_counts[key] = 0
            print(f"⚠️  No data found for detector: {detector}")
    return vehicle_counts

def create_simulation_input_with_random_features(vehicle_counts, expected_feature_count=492):
    """
    Create simulation input with real vehicle counts + random features (1-12)
    """
    print(f"\n=== CREATING SIMULATION INPUT ===")
    print(f"Expected feature count: {expected_feature_count}")
    
    # Get your 8 real vehicle counts
    available_data = list(vehicle_counts.values())
    print(f"Real vehicle counts (8 features): {available_data}")
    
    # Calculate how many random features we need
    num_random_features = expected_feature_count - len(available_data)
    print(f"Creating {num_random_features} random features between 1-12")
    
    # Generate random features between 1 and 12
    np.random.seed(42)  # For reproducibility
    random_features = np.random.randint(1, 13, size=num_random_features)
    
    # Combine real data with random features
    full_input = np.concatenate([available_data, random_features])
    
    print(f"Final input shape: {full_input.shape}")
    print(f"First 8 features (real): {full_input[:8]}")
    print(f"Next 10 features (random sample): {full_input[8:18]}")
    print(f"Last 10 features (random sample): {full_input[-10:]}")
    
    return full_input.reshape(1, -1)

# Extract vehicle counts
vehicle_counts = extract_vehicle_counts(df_simulation, detector_mapping)
print(f"\nExtracted vehicle counts: {vehicle_counts}")

# Create input with random features
expected_features = len(feature_cols)
state_input = create_simulation_input_with_random_features(vehicle_counts, expected_features)

print(f"\nState input shape: {state_input.shape}")
print(f"Expected shape: (1, {expected_features})")

# Scale the input to match the training data
try:
    print("\nScaling simulation input...")
    state_input_scaled = scaler.transform(state_input)
    print("✅ Scaling successful!")
    
    # Use the DQN model to predict actions
    print("Making predictions...")
    predicted_actions = model.predict(state_input_scaled, verbose=0)
    predicted_action_indices = np.argmax(predicted_actions, axis=1)
    
    print(f"Raw Q-values: {predicted_actions}")
    print(f"Predicted action indices: {predicted_action_indices}")
    
    # Map predicted actions to Green/Red decisions
    action_decisions = ["Green" if action == 1 else "Red" for action in predicted_action_indices]
    
    # Output results
    print("\n=== Traffic Signal Optimization Results ===")
    state_features = list(detector_mapping.keys())
    
    for i, feature in enumerate(state_features):
        paired_lane = detector_mapping[feature]
        decision = action_decisions[0]  # Same decision for all (single prediction)
        count = vehicle_counts[feature]
        print(f"Paired Lane: {paired_lane}, Vehicle Count: {count}, Decision: {decision}")
    
    print(f"\n✅ Overall Decision: {action_decisions[0]}")
    print(f"Confidence: {np.max(predicted_actions):.4f}")
    
except Exception as e:
    print(f"❌ Error during prediction: {e}")
    import traceback
    traceback.print_exc()

print("\n=== FEATURE BREAKDOWN ===")
print(f"Total features used: {expected_features}")
print(f"Real vehicle count features: 8")
print(f"Random features (1-12): {expected_features - 8}")
print("\n⚠️  Note: Random features are used as placeholders.")
print("For better predictions, replace random features with actual traffic data.")
print("This approach should work but may not be as accurate as using real features.")