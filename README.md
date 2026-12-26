# BharatGen Patram Innovision Hackathon 2026
## Patram 1.5-7B Document AI — All 4 Tracks

### Tracks
1. **Paperwork on Autopilot** — End-to-end Indian document automation (GST invoices)
2. **Read, Then Retrieve** — RAG across multiple documents
3. **Zero Silent Errors** — Confidence scoring & hallucination detection
4. **Built for Bharat** — Deployment cost analysis for Indian users

### Prize Structure
- Grand Winner (all 4 tracks): ₹1,00,000
- Most Innovative (×5): ₹10,000 each
- Most Well Executed (×5): ₹10,000 each

### Quick Start
```bash
pip install -r requirements.txt
python scripts/run_eval.py --track all
streamlit run src/demo/app.py
```

### Hardware
- Tested on: Apple M1 Max 64GB (MPS backend)
- Patram 7B BF16: ~14GB VRAM (fits comfortably)

### Submission Checklist
- [ ] Public GitHub repo with all code
- [ ] Evaluation script that runs end-to-end and prints results
- [ ] Track 1: Workflow file + ≥15 test cases
- [ ] Track 2-4: Public repo + evaluations
- [ ] Track 4: ≥30 target documents + speed/cost measurements
- [ ] Demo video (3-5 min)
- [ ] Submission docs: problem, approach, results, failures, next steps
