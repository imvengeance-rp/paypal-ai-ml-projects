import argparse,json
from .agents import run_pipeline
def main():
    p=argparse.ArgumentParser();p.add_argument("query");a=p.parse_args();print(json.dumps(run_pipeline(a.query),indent=2))
if __name__=="__main__":main()