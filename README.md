# Variations of physiological arousal mediates the reportability of mind blanking occurences

## Introduction

<details>
Mind-Blanking (MB) is a state of complete absence of any mental content, only recognized by a post-hoc realization that "I was thinking of nothing". Previous work has identified unique brain physiology and network configuration which promote MB reportability. These indices seem to reflect decreased levels of physiological arousal as expressed in terms of reduced cortical excitation. Our project aims to provide a direct link between physiological and cortical arousal and MB occurence. We will measure MB reports under 3 arousal conditions, baseline, after sleep deprivation (low) and after high intensity exercise (high). Therefore, by means of multimodal physiological recordings, experience sampling and a data-driven decoding approach, we want to examine:

1. how MB response distributions are affected by different levels of arousal
2. if there is a specific brain-body pattern that promotes MB occurences.
</details>

## Protocol

<details>
- Repeated-measures
- Within-participants 
- Experience sampling under unconstraint thinking. Participants lay restfully and are directed to let their mind wander, without any specific instructions towards internal (daydreaming, memories, prospective events) or external thoughts (body sensations, sensory stimuli in their immediate environment). At random times, we will present auditory probes, asking them to respond what they were thinking at that moment. At the time of the probe, we shall present them with 3 distinct choices to choose from as their mental content (MB, MW, Sensory information).
- Repeat experience sampling on three distinct time instances: a) no arousal modulation, b) after high-intensity interval training (high arousal state), c) after partial sleep deprivation (low arousal state) 
</details>

## Power Analysis

<details>
To estimate our sample size, we used a simulation approach. We generated data consistent with a latent binomial regression in which one categorical latent predictor with 3 levels (Base, High, Low) predicted a binary, latent outcome Y (presence of MB or not).

- Initial odds ratio = 1
- High arousal odds ratio = .5
- Low arousal odd ratio = 1.6

For each population sample, ranging from 2 to 50 subjects, we sampled 500 datasets. Based on the simulation analysis, to achieve a **power of .95** using a **false positive threshold of .05**, we need a sample size of **26 subjects**.

</details>

## Experience Sampling

<details>

Run from terminal

`python3 experiment.py --run=number_of_run --cond=experimental_condition --sub=subject_code`

<pre>
optional arguments:
 -h, --help           show this help message and exit 
recquired arguments:
 --number_of_run            number of run 
 --experimental_condition   base/ex/cond (code will alter based on selection)
 --subject_code             subject ID for file output
 </pre>
</details>

## Analysis

<details>

### Requirements

Python

- mne=1.2.3
- neurokit2=0.2.7
- pandas=2.0.0
- numpy=1.21.0
- scipy=1.10.1
- julearn==0.3.0
- scikit-learn=1.3.2
- nice=0.1.dev

R

- r-essentials=4.3.1
- r-base=4.3.2
- icu=73.2
- r-stringi=1.8.3
- r-matrix=1.5
- r-tidyverse=2.0.0
- r-multcomp=1.4_25
- r-emmeans=1.9.0
- r-toster=0.8.0

</details>
