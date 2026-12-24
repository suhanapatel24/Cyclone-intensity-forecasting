import pandas as pd
from cyclone.pipeline import load_ibtracs, make_examples

def test_six_hour_target_and_causal_change():
    frame = pd.DataFrame({
        "sid":["A"]*4,
        "time":pd.to_datetime(["2020-01-01 00:00","2020-01-01 06:00",
                               "2020-01-01 12:00","2020-01-02 00:00"],utc=True),
        "basin":["NA"]*4,"lat":[10]*4,"lon":[-60]*4,
        "wind_kt":[40,50,60,70],"pressure_mb":[1000]*4,"storm_speed":[8]*4
    })
    out = make_examples(frame)
    assert len(out)==2
    assert out.iloc[0]["target_wind_6h"]==50
    assert pd.isna(out.iloc[0]["wind_change_6h"])
    assert out.iloc[1]["wind_change_6h"]==10
    assert out.iloc[1]["target_wind_6h"]==60

def test_storms_not_mixed_in_lags():
    frame = pd.DataFrame({
        "sid":["A","B","A","B"],
        "time":pd.to_datetime(["2020-01-01 00:00","2020-01-01 00:00",
                               "2020-01-01 06:00","2020-01-01 06:00"],utc=True),
        "basin":["NA"]*4,"lat":[10]*4,"lon":[-60]*4,
        "wind_kt":[40,90,50,95],"pressure_mb":[1000]*4,"storm_speed":[8]*4
    })
    out = make_examples(frame)
    assert set(out["target_wind_6h"])=={50,95}


def test_north_atlantic_basin_is_not_read_as_missing(tmp_path):
    csv = tmp_path / "tracks.csv"
    csv.write_text("SID,ISO_TIME,BASIN,LAT,LON,USA_WIND\n , , , , , \n"
                   "A,2020-01-01 00:00:00,NA,10,-60,40\n")
    assert load_ibtracs(csv)["basin"].tolist() == ["NA"]

def test_three_hourly_tracks_pair_six_hours_apart():
    frame = pd.DataFrame({
        "sid":["A"]*5,
        "time":pd.date_range("2020-01-01", periods=5, freq="3h", tz="UTC"),
        "basin":["NA"]*5,"lat":[10]*5,"lon":[-60]*5,
        "wind_kt":[40,45,50,55,60],"pressure_mb":[1000]*5,"storm_speed":[8]*5
    })
    out = make_examples(frame)
    assert out["wind_kt"].tolist() == [40,50]
    assert out["target_wind_6h"].tolist() == [50,60]
