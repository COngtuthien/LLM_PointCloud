**U01_experiment_configuration** — Stage 05 experiment configuration

experiment  structural  context  refinement_head  selective_gate  llm_teacher  knowledge_distillation  backbone_frozen train_pool checkpoint_selection_setting optimizer    lr  weight_decay      schedule  batch_voxels  steps_per_epoch epochs(min/init/abs) patience/min_delta  threshold       seeds
        E1        True     True             True           False        False                   False             True        all                          all     AdamW 0.001        0.0001 cosine/200 ep         65536              500           50/100/200           20/0.001        0.5 42,123,2027
        E2        True     True             True            True        False                   False             True        0.1                         0.05     AdamW 0.001        0.0001 cosine/200 ep         65536              500           50/100/200           20/0.001        0.5 42,123,2027
