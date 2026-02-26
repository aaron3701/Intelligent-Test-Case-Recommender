import requests
import pandas as pd

def fetch_test_cases(api_url, username, api_key):
    response = requests.get(api_url, auth=(username, api_key))
    data = response.json()
    df = pd.dataFrame(data)
    df.to.csv("data/raw/testcases/csv", index=False)
    print ("test cases saved!")