#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E06: pre-fixed A/B/D, new requests only; rerun D for reproducibility."""
import argparse
import sensitivity as s
s.VARIANTS={k:s.VARIANTS[k] for k in ('A_imp025','B_imp050','D_original')}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();a.patients=[44] if a.smoke else [44,53,105];s.main(a)
