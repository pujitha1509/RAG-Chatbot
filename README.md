# rag_chatbot_groq

Small RAG chatbot demo using Groq (Groq SDK) and Streamlit.

## Quick steps to add this project to GitHub

1. Initialize a local git repository and make the initial commit:

```powershell
cd C:\Users\hp\Downloads\rag_chatbot_groq
git init
git add .
git commit -m "Initial commit"
```

2a. Create a remote GitHub repo and push (recommended: using GitHub CLI `gh`):

```powershell
# Replace <OWNER>/<REPO> with your username and desired repo name
gh repo create <OWNER>/<REPO> --public --source=. --remote=origin --push
```

2b. If you don't have `gh`, create the repo on github.com then add the remote and push:

```powershell
# Replace <USERNAME> and <REPO> with your values
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPO>.git
git push -u origin main
```

3. Verify: open the GitHub repo in your browser and confirm files are present.

## Notes
- The `.gitignore` already added excludes virtual environments, Streamlit state and secrets; make sure not to commit any secret keys (use environment variables).
- If you want, I can run the git commands here for you (I'll need permission to run them).