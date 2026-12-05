
import subprocess
import sys

print("\n========== AIR QUALITY MLOPS PIPELINE ==========\n")

# Step 1: Train models
print("STEP 1: Model Training")

subprocess.run(
    [sys.executable, "train.py"],
    check=True
)

print("\nModel training completed successfully!")

# Step 2: Run automated tests
print("\nSTEP 2: Automated Testing")

subprocess.run(
    [sys.executable, "-m", "pytest", "-v"],
    check=True
)

print("\nAll automated tests passed!")

print("\n========== PIPELINE COMPLETED SUCCESSFULLY ==========")
