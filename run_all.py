"""Run the complete leak-free pipeline:  python run_all.py [--no-cache]

Phases 1-5 run in order, then the PDF report and the viva slides are rebuilt.
Runtime on a 2-core laptop: ~30 min for the first run (5-fold CV of 6 models + OLS on 215k rows);
re-runs reuse the fitted models in models/ unless --no-cache is given.
"""
import sys

from src import pipeline, report, report_short, slides

if __name__ == "__main__":
    use_cache = "--no-cache" not in sys.argv
    pipeline.phase1_cleaning()
    pipeline.phase2_eda()
    pipeline.phase3_features()
    pipeline.phase4_modeling(use_cache=use_cache)
    pipeline.phase5_evaluation()
    report.build()     # reports/Final_Report.pdf (full)
    report_short.build_short()   # reports/Final_Report_Short.pdf (concise)
    slides.build()     # slides/Viva_Presentation.pptx
    print("\nAll phases complete. See reports/ (figures, tables, leaderboard, Final_Report.pdf) and slides/.")
