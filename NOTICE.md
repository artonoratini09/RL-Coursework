# What was taken, adapted and written

## Taken from Assistax (not copied here)
Environment, partner zoo and training scripts: https://github.com/assistive-autonomy/assistax at commit 058d2f73a689dd84cb320c7c50f3bd5d58f4e172 (Apache-2.0). Partner zoo: https://huggingface.co/datasets/leohink/assistax-zoo

## Adapted
- `src/adapted/ippo_ccac.py`: based on Assistax `ippo_ff_nps.py`; adds a context encoder over the last 8 observation-action pairs.
- `src/aht/patch_driver.py`: patches the Assistax ad hoc teamwork training script at run time.

## Written for this project
The rest of `src/`, and the notebooks.

## AI assistance
Claude (Anthropic) was used to write code for the preference probe, adaptation check and experiment D, to find an error in the task/preference calculation, to organise this repository, and to assemble and launch the experiment D run. [TO COMPLETE: any other tool or use, including who wrote which pipeline code, and model versions.]
