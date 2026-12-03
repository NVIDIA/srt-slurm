"""Make automatic full collections rare in the vLLM worker processes."""

import gc

gen0_threshold, gen1_threshold, _ = gc.get_threshold()
gc.set_threshold(gen0_threshold, gen1_threshold, 1 << 30)
