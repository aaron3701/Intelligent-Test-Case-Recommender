from src.extraction.testrail_api import fetch_test_cases
from src.preprocessing.embeddings import generate_embeddings
from src.models.train import train_model

# 1. Get data
fetch_test_cases("https://yourcompany.testrail.com/api/get_cases", "user", "key")

# 2. Preprocess (text cleaning, features)
# 3. Optional: generate embeddings

# 4. Train model or score
train_model("data/features/features.csv", "data/features/targets.csv")

# 5. Output ranked test cases
print("Pipeline complete! Check outputs/prioritized_cases.csv")