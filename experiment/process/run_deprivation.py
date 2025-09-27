#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 28 14:42:33 2022

@author: paradeisios
"""
import numpy as np

import os 

from psychopy import visual,core,event,parallel

from utils.constants import *
from process.play_probe import *


def run_deprivation(logger):
    
    # Configure parallel port

    port = parallel.ParallelPort(address=PORT)
    port.setData(0)

    # Configure psychopy window
    win   = visual.Window([1270,720],monitor="test",fullscr=True)
    cross = visual.GratingStim(win=win, size=0.1, pos=[0,0], sf=0, rgb=-1,mask='cross')
    img   = visual.ImageStim(win,image=os.path.join(os.getcwd(),"assets","example.png"))
    
    # Iniatiate experiment
    logger.info("Waiting SPACE button press to start logging the experiment --- Condition: Post Sleep-Deprivation")
    event.waitKeys(keyList=["space"])
    
    instr = visual.TextStim(win, text="Press START to start experience-sampling protocol")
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
            
            logger.info("SD -- Response q")

            port.setData(TRIGGERS["sens"])            
            core.wait(0.01)            
            port.setData(0)
        
        elif resp[0] == "w":
        
            logger.info("SD -- Response w")    
            port.setData(TRIGGERS["mw"])            
            core.wait(0.01)            
            port.setData(0)
            
        elif resp[0] == "e":
            
            logger.info("SD -- Response e")    
            port.setData(TRIGGERS["mb"])            
            core.wait(0.01)            
            port.setData(0)

        
        elif resp[0] == "r":
        
            logger.info("SD -- Response q")
            port.setData(TRIGGERS["sleep"])            
            core.wait(0.01)            
            port.setData(0)
        
        elif resp[0] == "s":
        
            logger.info("Experiment was stopped at trial {}".format(ii))
            break
    
            
        
    
