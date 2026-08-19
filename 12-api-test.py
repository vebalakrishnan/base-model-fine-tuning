# Run this AFTER the server is running (in a separate terminal).
# It sends a question to your API and prints the answer.
import requests

response = requests.post(
    "http://127.0.0.1:8000/generate",
    json={"question": "How long does delivery take?"},
)
print(response.json())