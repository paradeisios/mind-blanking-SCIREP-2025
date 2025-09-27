#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 28 11:35:21 2022

@author: paradeisios
"""
import numpy as np

import os 

from psychopy import visual,core,event,parallel

from utils.constants import *
from process.play_probe import *

def run_baseline(logger):
    
    # Configure parallel port

    port = parallel.ParallelPort(address=PORT)
    port.setData(0)

    # Configure psychopy window
    win   = visual.Window([1270,720],monitor="test",fullscr=True)
    cross = visual.GratingStim(win=win, size=0.1, pos=[0,0], sf=0, rgb=-1,mask='cross')
    img   =  visual.ImageStim(win,image=os.path.join(os.getcwd(),"assets","example.png"))
    
    # Iniatiate experiment
    logger.info("Waiting SPACE button press to start logging the experiment --- Condition: Baseline")
    event.waitKeys(keyList=["space"])
    
    #Instructions
    logger.info("Instruction -- Description of mental states")
    
    instr = visual.TextStim(win, text=INTRODUCTION["explanation"])
    instr.wrapWidth=1.9
    instr.draw()
    win.flip()
    
    event.waitKeys(keyList=["space"])
    
    instr.text = INTRODUCTION["instruction"]
    instr.wrapWidth=1.9
    instr.draw()
    win.flip()
    
    event.waitKeys(keyList=["space"])

    instr.text = "We will do 5 minutes of resting recordings. Please relax and let your mind free"
    instr.wrapWidth=1.9
    instr.draw()
    win.flip()

    event.waitKeys(keyList=["space"])

    port.setData(TRIGGERS["rest_start"])            
    core.wait(0.01)            
    port.setData(0)

    core.wait(300)

    port.setData(TRIGGERS["rest_end"])            
    core.wait(0.01)            
    port.setData(0)
    
    instr.text = "Let's try a practice trial. You will hear a beep and then you will have the option to respond.\n Press space to start the practice trial"
    instr.wrapWidth=1.9
    instr.draw()
    win.flip()
    
    event.waitKeys(keyList=["space"])
    
    # Practice trial
    
    trialLength = np.random.randint(TIMES["low"],TIMES["high"])
    practiceClock = core.Clock()
    logger.info("Practice run - Trial length {} seconds".format(trialLength))
    
    
    const = 1
    while trialLength > practiceClock.getTime():
        
        cross.draw()
        win.flip()
        if practiceClock.getTime() > 19*const:
            logger.info("Synchronization trigger")
            const+=1
        
    play_probe(logger)
    
    event.clearEvents()
    
    resp = event.getKeys(["q","w","e","r"])
    
    while not resp:
        
        resp = event.getKeys(["q","w","e","r"])
        img.draw()
        win.flip()
    
    if resp[0] == "q":
        
        logger.info("Practice -- Response q")
    
    elif resp[0] == "w":
    
        logger.info("Practice -- Response w")    
        
    elif resp[0] == "e":
        
        logger.info("Practice -- Response e")    
    
    elif resp[0] == "r":
        
        logger.info("Practice -- Response r")    
        
    
    instr.text = "Press SPACE to start the experiment"
    instr.draw()
    win.flip()
    
    event.waitKeys(keyList=["space"])
    
    trial_lens = np.random.randint(TIMES["low"],TIMES["high"],size=NTRIAL)
    
    for ii,trial_len in enumerate(trial_lens):

        port.setData(TRIGGERS["trial_start"])            
        core.wait(0.01)            
        port.setData(0)
        
        logger.info("Trial {} - Trial length {} seconds".format(ii+1,trial_len))
        trialClock = core.Clock()
        
        const = 1
        while trial_len > trialClock.getTime():
            
            cross.draw()
            win.flip()
            
            if trialClock.getTime() > 19*const:
                logger.info("Synchronization trigger")
                const+=1
            
        play_probe(logger)

        port.setData(TRIGGERS["probe"])            
        core.wait(0.01)            
        port.setData(0)
        
        event.clearEvents()
        
        resp = event.getKeys(["q","w","e","r","s"])
        
        while not resp:
            
            resp = event.getKeys(["q","w","e","r","s"])
            img.draw()
            win.flip()
        
        if resp[0] == "q":
            
            logger.info("Baseline -- Response q")

            port.setData(TRIGGERS["sens"])            
            core.wait(0.01)            
            port.setData(0)
        
        elif resp[0] == "w":
        
            logger.info("Baseline -- Response w")    
            port.setData(TRIGGERS["mw"])            
            core.wait(0.01)            
            port.setData(0)
            
        elif resp[0] == "e":
            
            logger.info("Baseline -- Response e")    
            port.setData(TRIGGERS["mb"])            
            core.wait(0.01)            
            port.setData(0)

        
        elif resp[0] == "r":
        
            logger.info("Baseline -- Response q")
            port.setData(TRIGGERS["sleep"])            
            core.wait(0.01)            
            port.setData(0)
            
        elif resp[0] == "s":
        
            logger.info("Experiment was stopped at trial {}".format(ii))
            break
        
