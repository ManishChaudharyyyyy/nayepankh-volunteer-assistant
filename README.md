# NayePankh Volunteer Assistant

A Streamlit prototype for registering volunteers, routing them to roles and tracking cohort progress. It uses SQLite for records and a local FAQ assistant for common questions.

## Run a clean demo

Copy [app.py](app.py) and [requirement.txt](requirement.txt) into a new empty folder. From that folder, run the following commands in a Python virtual environment.

```sh
python -m pip install -r requirement.txt
python -m streamlit run app.py --server.address localhost
```

The app initializes its database on startup. Use fictional details only. Keep local database files out of version control.

## Walkthrough

1. Open **Register Volunteer** and try a fictional profile with graphic design skills.
2. Check the suggested role. The router uses keyword rules.
3. In **Admin Dashboard**, filter by city or role, then select a volunteer to review scores and cohort status.
4. In **AI FAQ Assistant**, rephrase a question and compare the responses. The assistant matches token frequencies against a local knowledge base.

## Deployment boundaries

Use a fresh local database for demonstrations. Before handling real volunteer data, review access controls, storage, retention and consent.
