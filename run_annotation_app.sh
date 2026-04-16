#!/bin/bash
# Run the sentiment annotation app
cd "$(dirname "$0")"
source venv/bin/activate
echo ""
echo "  Sentiment Annotator"
echo "  ──────────────────────────────────────────"
echo "  Open in browser: http://127.0.0.1:5000"
echo "  Compare results: http://127.0.0.1:5000/compare"
echo "  Download CSV:    http://127.0.0.1:5000/api/download"
echo ""
python annotation_app/app.py
