from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]

def test_csvs_complete_and_consistent():
    all_df=pd.read_csv(ROOT/'data/bundesliga_matches_2010_2025.csv')
    a=pd.read_csv(ROOT/'data/1bundesliga_matches_2010_2025.csv')
    b=pd.read_csv(ROOT/'data/2bundesliga_matches_2010_2025.csv')
    assert len(all_df)==len(a)+len(b)==9792
    assert all_df.match_id.is_unique
    assert set(all_df.match_id)==set(a.match_id)|set(b.match_id)

def test_navigation_pages():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
    assert not app.exception, [e.message for e in app.exception]
    for i in range(1,8):
        app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[i]).run(timeout=120)
        assert not app.exception, (i,[e.message for e in app.exception])
