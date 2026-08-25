#!/usr/bin/env python3
"""Predeclared sequential boundary rule for 256→512→optional 1024."""
import argparse, json, math


def cell(path, width):
    d=json.load(open(path,encoding="utf-8"))["results"]["width_sweep"]["35D"]
    return d[str(width)] if str(width) in d else d[width]


def expands(lower, upper):
    improvement=upper["ope_mean"]-lower["ope_mean"]
    # Must exceed a practical 0.02 OPE margin and not inflate either uncertainty
    # by >50%. This rule is fixed before seeing 512/1024 results.
    stable=(upper["ope_se"] <= 1.5*lower["ope_se"] and
            upper["seed_sd"] <= 1.5*lower["seed_sd"])
    return improvement + 1e-12 >= 0.02 and stable, improvement, stable


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--base",required=True)
    ap.add_argument("--extension",required=True); ap.add_argument("--lower",type=int,required=True)
    ap.add_argument("--upper",type=int,required=True); a=ap.parse_args()
    ok,delta,stable=expands(cell(a.base,a.lower),cell(a.extension,a.upper))
    print(json.dumps({"lower":a.lower,"upper":a.upper,"ope_delta":delta,
                      "stable":stable,"expand":ok}))
    raise SystemExit(0 if ok else 10)
if __name__=="__main__": main()
