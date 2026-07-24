#%%
import pickle
import numpy as np

# --- STEP 1: LOAD THE WEAPON (MODEL) ---
print("Initiating armory access...")

# 'rb' means read binary
with open('customer_churn_XGBoost.pkl', 'rb') as file:
    loaded = pickle.load(file)

print("Weapon loaded and ready to fire!\n")

# --- STEP 2: CREATE A DUMMY TARGET ---
# Hum ek fake customer bana rahe hain jisme 1 row aur 30 columns hain.
# Yeh 30 columns preprocessed data (One-Hot Encoding + Scaled) ko simulate kar rahe hain.
dummy_customer = np.zeros((1, 30)) 

print("--- INITIATING LIVE FIRE ON DUMMY TARGET ---")

# --- STEP 3: PREDICT THE OUTCOME ---
# Model batayega ki customer bhagega (1) ya nahi (0)
prediction = loaded.predict(dummy_customer)

# Yeh hume exact probability batayega ki model kitna sure hai
probability = loaded.predict_proba(dummy_customer)

# --- STEP 4: DISPLAY THE INTEL ---
print(f"\nTarget Classification (0=Loyal, 1=Churn): {prediction[0]}")

# probability array ke andar 2 values hoti hain: 
# Index [0][0] = Class 0 (Loyal) hone ka chance
# Index [0][1] = Class 1 (Churn) hone ka chance
print(f"Confidence of staying Loyal: {round(probability[0][0] * 100, 2)}%")
print(f"Confidence of Churning: {round(probability[0][1] * 100, 2)}%")

print("\nOperation Successfully Completed. Base Camp Secured.")
#%%