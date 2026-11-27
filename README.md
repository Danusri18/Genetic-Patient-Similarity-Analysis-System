# Genetic Patient Similarity Analysis — Flask Full Stack

## Run locally
```bash
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Google Colab
1. Upload/extract this project folder in Colab.
2. Install dependencies: `!pip -q install -r genetic_patient_similarity_flask/requirements.txt`
3. Start Flask: `!python genetic_patient_similarity_flask/app.py > /content/flask.log 2>&1 &`
4. Expose port 5000 with a Colab-supported tunnel. For LocalTunnel:
   `!npm -q install -g localtunnel`
   `!lt --port 5000`
5. Open the generated URL.

## API
- GET `/api/health`
- POST `/api/upload` multipart field `file`
- POST `/api/preprocess` JSON `{ "features": ["feature1"], "max_rows": 1000 }`
- POST `/api/dendrogram` same JSON
- POST `/api/cluster` JSON `{ "features": [...], "n_clusters": 3, "algorithm": "ward", "max_rows": 1000 }`
- POST `/api/explore` JSON `{ "features": [...], "max_k": 8, "max_rows": 1000 }`
- POST `/api/compare` JSON `{ "features": [...], "n_clusters": 3, "max_rows": 1000 }`

Ward linkage is memory-intensive (O(n^2)); the API samples at most 2,000 rows, default 1,000. Metrics are exploratory and should not be treated as clinical validation. Exclude direct identifiers and diagnosis/target labels from clustering features. For real patient data, use approved secure infrastructure rather than a public tunnel.
