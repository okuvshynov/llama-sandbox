# Completed studies

Reports that are complete. They are not brought up to date, but for a note at the top that names a later step. A study that can be
shown without the engine has a demo of its own beside `ds-completion/`: a small program, its results and a README.

| the study | here | the demo | steps |
|---|---|---|---|
| registering host memory with the GPUs: why it is slow, what it costs in GPU memory | [registration.md](registration.md) | [gpu-page-tables](../../../gpu-page-tables/) | 201, 202, 320 |
| loads into die 0 hold up its kernels, about every 93 us | [die0-stalls.md](die0-stalls.md) | none: not reproduced without the engine | 86, 122, 201, 202, 399 |
| a copy that waits holds up another stream's copy | [copy-engine.md](copy-engine.md) | [gpu-copy-engine](../../../gpu-copy-engine/) | 372, 376, 380 |
| matrix rows a multiple of 4096 bytes apart are read slowly | the demo's README | [gpu-row-stride](../../../gpu-row-stride/) | 101 |
