import pandas as pd
import numpy as np
import os

def generate_realistic_dataset(num_samples=5000):
    np.random.seed(42)
    
    # 1. Generate random features
    time_of_day = np.random.randint(0, 24, num_samples)
    day_of_week = np.random.randint(0, 7, num_samples)
    occupancy_rate = np.random.uniform(0.1, 0.95, num_samples)
    
    # 2. Calculate availability probability based on realistic rules
    # Higher prob means more likely to find a FREE spot
    
    # Base probability
    probs = 0.5 * np.ones(num_samples)
    
    for i in range(num_samples):
        # Rule 1: Day of Week
        if day_of_week[i] == 6: # Sunday
            probs[i] -= 0.35 # Much harder to find parking
        elif day_of_week[i] == 5: # Saturday
            probs[i] -= 0.20
        else: # Weekdays
            probs[i] += 0.15 # Easier on weekdays
            
        # Rule 2: Time of Day
        if 9 <= time_of_day[i] <= 18: # Work/Peak hours
            probs[i] -= 0.25
        elif time_of_day[i] >= 22 or time_of_day[i] <= 5: # Night
            probs[i] += 0.30
            
        # Rule 3: Occupancy Rate
        # High occupancy directly reduces availability
        probs[i] -= (occupancy_rate[i] - 0.5) * 0.5
        
    # Clamp probabilities between 0.05 and 0.95
    probs = np.clip(probs, 0.05, 0.95)
    
    # 3. Generate binary labels based on these probabilities
    is_available = (np.random.random(num_samples) < probs).astype(int)
    
    # 4. Create DataFrame
    df = pd.DataFrame({
        'time_of_day': time_of_day,
        'day_of_week': day_of_week,
        'occupancy_rate': occupancy_rate,
        'is_available': is_available
    })
    
    # 5. Save to CSV
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    csv_path = os.path.join(data_dir, 'parking_dataset.csv')
    df.to_csv(csv_path, index=False)
    print(f"Realistic dataset generated with {num_samples} samples at {csv_path}")
    
    # Print some stats
    print("\nAvailability by Day of Week (0=Mon, 6=Sun):")
    print(df.groupby('day_of_week')['is_available'].mean())
    
    print("\nAvailability by Time of Day (Peak vs Off-peak):")
    peak_mask = (df['time_of_day'] >= 9) & (df['time_of_day'] <= 18)
    print(f"Peak (9-18): {df[peak_mask]['is_available'].mean():.2f}")
    print(f"Off-peak: {df[~peak_mask]['is_available'].mean():.2f}")

if __name__ == "__main__":
    generate_realistic_dataset()
