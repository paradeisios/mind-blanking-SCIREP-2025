#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 17 11:01:27 2022

@author: paradeisios
"""

TIMES = {
    "low": 1,  # seconds 110
    "high": 2,  # seconds 120
    "nCyles": 2,  # length 10
    "warmup": 5,  # seconds 180
    "cycle": 2,  # seconds 45
    "rest": 2,  # seconds 15
}

NTRIAL = 5  # length 40

TRIGGERS = {
    "rest_start": 0x01,
    "rest_end": 0x02,
    "trial_start": 0x03,
    "probe": 0x04,
    "sens": 0x05,
    "mw": 0x06,
    "mb": 0x07,
    "sleep": 0x08,
}

INTRODUCTION = {
    "explanation": "Our thoughts can be about many things. Sometimes we are thinking something we are seeing or hearing or feeling in our enviroment. This is called a SENSATION (SENS) thought, because we are thinking about something that we are sensing right now,like our body, what we hear or what we feel. Other times, our mind wanders away and our thoughts are not about our present enviroment. This is called MIND WANDERING (MW). Examples of MW are about past events, future plans and daydreaming. However, we might experience no thoughts, as if our mind went away temporarily. The absence of thought is called MIND BLANKING (MB). An example of MB is reading a book and suddenly realizing you cannot remember how you got to the end of a page. \nPress space to continue",
    "instruction": "In this experiment, you just have to sit comfortably and think or pay attention to anything you want. Please try to keep your eyes open. At random times, you will hear a small beep.When you hear it, please use one of the buttons shown to tell us what you where thinking right before the sound occured.Please press q for SENS, w for MW, e for MB or r if you feel asleep.\nPress space to continue",
    "warmup": "We will now start the exercise portion of our study. You will be asked to cycle for 45 seconds as fast as you can, and then rest for 15 seconds. Before that, please cycle for 3 minutes at your own pace to warm up.\n Press start to begin",
}

PORT = 0x0378
