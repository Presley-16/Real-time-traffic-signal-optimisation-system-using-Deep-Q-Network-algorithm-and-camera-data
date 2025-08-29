import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Dense, Input # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from collections import deque
import random
import os

# Load dataset
dataset_path = r"C:\Users\pnyam\Desktop\Traffic_Control\Datasets\traffic_data_combined.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}")

df = pd.read_csv(dataset_path)

# Define state and action columns
state_cols = [col for col in df.columns if col.startswith('P_') or col.startswith('D_')]
action_col = 'action'

X = df[state_cols].values.astype(np.float32)
y = df[action_col].values.astype(np.int32)
num_actions = df[action_col].nunique()

# Build DQN model
model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(256, activation='relu'),
    Dense(256, activation='relu'),
    Dense(num_actions, activation='linear')
])
model.compile(optimizer=Adam(1e-3), loss='mse')

# DQN parameters
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 64
memory = deque(maxlen=2000)

# Fill replay memory
for i in range(len(X) - 1):
    state = X[i]
    action = y[i]
    next_state = X[i + 1]
    reward = np.sum(X[i]) if action == y[i + 1] else -np.sum(X[i])  # Basic reward logic
    done = (i == len(X) - 2)
    memory.append((state, action, reward, next_state, done))

# Training loop
episodes = 50
episode_rewards = []
episode_accuracies = []

for e in range(episodes):
    minibatch = random.sample(memory, batch_size)
    total_reward = 0
    correct_predictions = 0

    for state, action, reward, next_state, done in minibatch:
        target = reward
        if not done:
            target += gamma * np.amax(model.predict(np.array([next_state]), verbose=0)[0])
        target_f = model.predict(np.array([state]), verbose=0)
        predicted_action = np.argmax(target_f[0])

        # Track accuracy
        if predicted_action == action:
            correct_predictions += 1

        target_f[0][action] = target
        model.fit(np.array([state]), target_f, epochs=1, verbose=0)
        total_reward += reward

    accuracy = correct_predictions / batch_size
    episode_rewards.append(total_reward)
    episode_accuracies.append(accuracy)

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    print(f"Episode {e+1}/{episodes} - Reward: {total_reward:.2f} - Accuracy: {accuracy:.2%} - Epsilon: {epsilon:.3f}")

# Save model
model_save_path = r"C:\Users\pnyam\Desktop\Traffic_Control\venv\dqn_model.h5"
model.save(model_save_path)
print(f"\n✅ Training complete. Model saved to: {model_save_path}")

# Final overall accuracy on entire dataset
predictions = model.predict(X, verbose=0)
predicted_actions = np.argmax(predictions, axis=1)
overall_accuracy = np.mean(predicted_actions == y)

print(f"📊 Final model accuracy on dataset: {overall_accuracy:.2%}")
