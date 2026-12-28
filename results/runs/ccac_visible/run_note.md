# Run note: ccac_visible

- Cell: ccac_visible (CCAC, preferences visible to the robot)
- Table 9: {'LR': 0.000334, 'UPDATE_EPOCHS': 8, 'NUM_MINIBATCHES': 16, 'CLIP_EPS': 0.169, 'ENT_COEF': 0.00161, 'NUM_STEPS': 64}
- Budget: 254 updates x 64 steps x 1024 envs, 5 seeds
- Partner split: 5 highest w_speed partners seen, remaining 625 held out
- Evaluation: 32 episodes per checkpoint, scored every 10 updates, eval seed 0
- Scaled down relative to the paper: 5 seeds (paper: 16); 16.7M steps (paper: 40M); 32 evaluation episodes (paper: 64); checkpoints scored every 10th update (measurement resolution, identical in all cells); Table 9 hyperparameters reused for CCAC, not retuned
- Training time incl. compile: 237.0 min
