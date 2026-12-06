"""Compression-conditioned vision adaptation (v9, 2026-10-27; paper-draft sec/3_method.tex §training,
supplementary vision_training_protocol.tex; user direction of 2026-10-27: keep the InPlace framework, add a
compact visual representation and vision LoRA).

    pooling.py   fixed differentiable spatial pooling P_k of Qwen3-VL's merged feature grids (base + DeepStack
                 streams pooled with the same map; identity at the full grid)
    lora.py      LoRA on the last vision blocks (peft, injected in place), merge/export for serving
    states.py    the fixed offline allocator (age-ordered batched demotion under a shared budget) that supplies
                 mixed compression states for training (C) and the frozen states of the six-cell evaluation
    data.py      training records: SlideVQA decks (pages + OCR text + answer) and AndroTMem train-split trajectories
                 (screens + UI-XML text + reference actions); one record serves B (full history) and C (mixed)
    train.py     the trainer: token-normalized NLL of the reference answer/action through the frozen decoder, with
                 gradients into the vision LoRA via the retained visual history and the current image
    run_train.py the CLI (B/C training, A/B/C fixed-state evaluation)
"""
