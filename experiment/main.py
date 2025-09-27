#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 28 11:10:58 2022

@author: paradeisios
"""
import os

from argparse import ArgumentParser

from utils.logger import *
from utils.constants import *
from process.run_baseline import *
from process.run_exercise import *
from process.run_deprivation import *

# Configure arguement parser
parser = ArgumentParser(description="DAB Experience-Sampling")

required = parser.add_argument_group("required arguments")
required.add_argument(
    "--cond", metavar="condition", nargs=1, type=str, help="base,sd,ex", required=True
)
required.add_argument(
    "--sub", metavar="str", nargs=1, type=str, help="Code for subject.", required=True
)
required.add_argument(
    "--run", metavar="N", nargs=1, type=int, help="Which run.", required=True
)

args = parser.parse_args()
condition = args.cond
subject_code = args.sub
subject_run = args.run


if isinstance(condition, list):
    if condition[0] not in ["base", "sd", "ex"]:
        raise ValueError("Please select one condition between base,sd and ex.")

    elif condition[0] == "base":
        condition = "Baseline"
    elif condition[0] == "sd":
        condition = "Sleep-Deprivation"
    elif condition[0] == "ex":
        condition = "Post-Exercise"

if isinstance(subject_code, list):
    subject_code = subject_code[0]

if isinstance(subject_run, list):
    subject_run = subject_run[0]


# Configure logger
out_folder = os.path.join(os.getcwd(), "output")
if not os.path.exists(out_folder):
    os.makedirs(out_folder)
fname = os.path.join(
    out_folder, "DAB_{}_{}_{:03d}.log".format(subject_code, condition, subject_run)
)

logger = configure_logger(fname)


if condition == "Baseline":
    run_baseline(logger)

elif condition == "Post-Exercise":
    run_exercise(logger)

elif condition == "Sleep-Deprivation":
    run_deprivation(logger)

else:
    print("You have made a mistake somewhere")
