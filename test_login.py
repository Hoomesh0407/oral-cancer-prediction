from huggingface_hub import login, whoami, hf_hub_download

# 👇 PASTE YOUR HUGGING FACE TOKEN HERE (inside the quotes) 👇
MY_HF_TOKEN = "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"
# 👆 PASTE YOUR HUGGING FACE TOKEN HERE (inside the quotes) 👆

print("="*50)
print("1. Logging in with provided token...")
print("="*50)
try:
    # add_to_git_credential=False prevents the Git crash
    login(token=MY_HF_TOKEN, add_to_git_credential=False)
    user = whoami()
    print(f"✅ SUCCESS: Logged in as {user['name']}")
except Exception as e:
    print(f"❌ FAILED: {e}")
    exit()

print("\n" + "="*50)
print("2. Testing access to MedSigLIP...")
print("="*50)
try:
    # We only download the tiny config file to test access
    path = hf_hub_download(repo_id="google/medsiglip-448", filename="config.json", token=MY_HF_TOKEN)
    print(f"✅ ACCESS GRANTED! MedSigLIP is ready.")
    print(f"Config saved to: {path}")
except Exception as e:
    print(f"❌ ACCESS DENIED or NETWORK ERROR: {e}")
    print("\nHow to fix:")
    print("1. Check your internet connection.")
    print("2. Go to the MedSigLIP model page on Hugging Face and make sure you clicked 'Agree and access repository'.")