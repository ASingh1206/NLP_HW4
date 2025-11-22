#!/usr/bin/env python3
import os
import argparse
from typing import List
from schema_utils import extract_sql_from_output
from utils import read_queries, save_queries_and_records, compute_records

def postprocess(test_sql_in: str, test_sql_out: str, test_pkl_out: str):
    if not os.path.exists(test_sql_in):
        raise FileNotFoundError(f"Input SQL not found: {test_sql_in}")
    queries = read_queries(test_sql_in)
    fixed: List[str] = []
    for q in queries:
        # Reuse extraction fixes (END token ensures cleaner split logic)
        fixed.append(extract_sql_from_output(q + " END"))
    # Save SQL and regenerate records
    os.makedirs(os.path.dirname(test_sql_out), exist_ok=True)
    os.makedirs(os.path.dirname(test_pkl_out), exist_ok=True)
    save_queries_and_records(fixed, test_sql_out, test_pkl_out)
    # Report execution success
    _, errs = compute_records(fixed)
    succ = sum(1 for e in errs if not e)
    print(f"Post-processed {len(fixed)} queries; execution success: {succ}/{len(fixed)} ({succ/len(fixed)*100:.1f}%)")
    print(f"SQL saved to: {test_sql_out}")
    print(f"Records saved to: {test_pkl_out}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_sql", type=str, default="results/t5_ft_test.sql")
    parser.add_argument("--output_sql", type=str, default="results/t5_ft_test_post.sql")
    parser.add_argument("--output_pkl", type=str, default="records/t5_ft_test_post.pkl")
    args = parser.parse_args()
    postprocess(args.input_sql, args.output_sql, args.output_pkl)

if __name__ == "__main__":
    main()

