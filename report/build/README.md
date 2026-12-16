# Report builder

Builds `report/CMPS458_Assignment4_PolicyGradient_Report.docx` from the run results, so the tables,
figures and the numbers in Alaa's sections always match the data.

**A rebuild replaces the whole document.** Rebuild after new grid runs are added and before writing in
the Word file, or copy your written sections out first.

From the repository root:

```
python export_a4.py
python make_charts_a4.py
python evaluate_best.py --all --wandb
python report/build/make_facts.py
cd report/build
npm install        # first time only (installs the docx package)
npm run build
```

Then open the .docx in Word and update the table of contents (right-click it, Update Field).

| File | Purpose |
|---|---|
| `build_report.js` | Page layout in the style of the Assignment 3 report: cover, contents, captions, boxes |
| `content.js` | The report text and tables; tables read `charts/a4/report_data.json` |
| `make_facts.py` | Writes `facts.json`: the text of Alaa's sections, with every number taken from the runs |
| `wandb_report.json` | Link to the W&B report |
| `trajectories/` | Test trajectories of best models not yet in `videos/assignment4/` |
