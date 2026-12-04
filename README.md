# Fig_2_Code

## Overview
The analysis asks how much of the decoder's raw phoneme error the language prior removes in each session, measured in the same unit (phonemes) before and after the prior.

## Code Does and Does Not Do
1. It rescores existing outputs. The public file already contains, for every trial, the decoder's raw phoneme output (before the language model) and the final sentence (after the language model).
2. It does not rerun a neural decoder or a language model. Doing so would require the 11 GB neural data archive, a GPU, and up to 300 GB of RAM for the 5-gram model, and is not needed for this analysis.

## Data Source
Download only t15_copyTask.pkl (about 58 MB) from:

N. Card et al., "Data for: An accurate and rapidly calibrating speech neuroprosthesis," Dryad, 2025, doi: 10.5061/dryad.dncjsxm85. [link](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85)

Original study: N. S. Card et al., "An accurate and rapidly calibrating speech neuroprosthesis," N. Engl. J. Med., vol. 391, no. 7, pp. 609–618, 2024.

Fields used: cue_sentence, cue_sentence_phonemes, decoded_phonemes_raw, decoded_sentence, decoded_sentence_phonemes, post_implant_day, vocab_size.


## How To Run
pip install -r requirements.txt

1. **Main analysis (word-boundary SIL tokens kept, as in the original study)**  
python t15_prior_contribution.py t15_copyTask.pkl --out results

2. **Sensitivity analysis: SIL tokens removed**  
python t15_prior_contribution.py t15_copyTask.pkl --no-sil --out results

3. **Additional checks (absolute correction, sentence length, early sessions only)**  
python sensitivity_checks.py t15_copyTask.pkl

4. **Fig.2**  
python make_fig2.py results/per_session.csv results/Fig2

## Method
results.txt
Numbers used in the abstract and results

Results/per_session.csv
Per-session PER_raw, PER_LM, share removed, CIs, WER

results/_nosil.
Same, with SIL tokens removed

results/Fig2.py
Fig.2 for the paper

## Validation
Session-level WER reproduces the published values: 0.44% on day 25 (50-word vocabulary) and 9.84% on day 27 (125,000-word vocabulary), versus 0.44% and 9.8% reported by Card et al. (2024).

## Safety Note
Python pickle files can execute code when loaded. T15_peior_contribution.py loads the file with a restricted unpickler that accepts only NumPy arrays and basic Python containers. Use –trust only if you are sure the file is the official Dryad release.
