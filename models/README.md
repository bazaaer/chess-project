# Production model

Install the team's trained Supervised V4-C checkpoint as the regular file
`capri-final.pt`. The source on the training VM is
`~/ai-project/data/experiments/supervised-v4-C.pt`. See [RUN.md](../RUN.md#final-capri)
for copying and verification on Linux and Windows.

The source repository excludes model weights. The submission ZIP requires the
actual checkpoint and contains its bytes. Preserve the original VM file and
keep the checkpoint's SHA-256 with the submission evidence.
