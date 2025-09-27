#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 28 11:55:45 2022

@author: paradeisios
"""

from psychopy import sound
import psychtoolbox as ptb

def play_probe(logger,hz=500):
    
    probe = sound.Sound(hz)
    now   = ptb.GetSecs()
    probe.play(when = now + 0.1)
    logger.info("Probe")
