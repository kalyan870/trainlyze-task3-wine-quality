from pathlib import Path
import argparse,json
import joblib
import pandas as pd

def main():
    parser=argparse.ArgumentParser(description="Grade wine from a JSON chemical profile")
    parser.add_argument("input",type=Path)
    args=parser.parse_args()
    bundle=joblib.load(Path(__file__).resolve().parent/"results/wine_forest.joblib")
    data=json.loads(args.input.read_text(encoding="utf-8"))
    frame=pd.DataFrame(data if isinstance(data,list) else [data])
    if set(frame.columns)!=set(bundle["features"]): raise ValueError("Provide all chemical features")
    prob=bundle["model"].predict_proba(frame[bundle["features"]])[:,1]
    print(pd.DataFrame({"premium_probability":prob,"grade":["premium" if x>=.5 else "standard" for x in prob]}).to_json(orient="records",indent=2))

if __name__=="__main__":
    main()
