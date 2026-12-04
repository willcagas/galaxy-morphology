AstroSight training continuation

The trained 4B Qwen checkpoint has used 8,000 distinct galaxies from the paper's
44,352-image training split. The three completed runs contributed 3,072, 1,024,
and 3,904 photos. Every one of the 250 optimizer updates used 32 different
photos. This count comes from the IDs attached to optimizer updates, which
excludes unused sampling, validation, and other checkpoints' training.

Run the following from this directory. Both commands work offline. The
--write switch records manifests and the proposed SDK request as local files.

    python3 prepare.py --total-trained 20000 --write
    python3 prepare.py --total-trained 44352 --write

remaining-train.jsonl contains every remaining author-training row in its
original source order, with the published asset ID, local task ID, class, and
hashes for the JPEG and decoded pixels. This is the set of eligible photos.
Trajectory's saved sampler chooses their order. The program checks the original
release manifests, the uploaded split receipt, and all three checkpoint
lineages. The original file-integrity audit also compared all training and test
JPEGs and decoded pixels.

Fixed run on the existing uploaded split

Choose one request. Each starts from the 8,000-photo checkpoint. Running the
two as written would create two branches and repeat photos between branches.
For a 20,000-photo milestone, add 12,000 photos in 375 steps. To cover all
44,352 at once, add 36,352 in 1,136 steps. Both drafts preserve the prior
learning rate of 0.00006, restart the warmup and schedule, and keep the
optimizer and dataset cursor. In the previous two successful resumptions,
the effective settings included load_weights_only=true, load_optimizer=true,
load_dataset=true, and load_scheduler=false. Each resumption produced exactly
the expected number of new image IDs.

The 256 photos on the uploaded spec's existing validation monitor are all
from the paper's TEST split. They previously influenced monitoring. Both
requests disable that monitor. Pick the training length in advance. Read
training Brier, timeouts and billed spend for operational health. If a run
must stop for cost or errors, report the actual endpoint and unique count.
Exclude previously examined official test examples from fresh confirmation;
report any full-paper-split score with this prior exposure disclosed.

Before any future authorized launch, check the current credit balance,
check for an existing or pending continuation from this checkpoint, and
check that the service still accepts this model, parent and options. Save the
submitted request as train-launch.json beside the returned run ID, the final
checkpoint, and the optimizer-use audit. The existing watcher shows how to
read per-step consumed trajectory/task IDs. During the run, compare each new
batch with all already consumed IDs. Stop and investigate repeats or off-split
IDs before paying for more. To check a completed saved leg, use

    python3 prepare.py --total-trained 20000 --verify-consumed /path/to/consumed-audit.json

The itemized platform charges checked on 3 December at 18:20 UTC were $6.38,
$1.66 and $5.06 for the 96-, 32- and 122-step runs. Scaling the combined
$13.10 to the proposed lengths gives about $19.65 to reach 20,000 or $59.54
to finish the split. Scaling each leg separately gives $16–25 and $47–76.
These are planning estimates. Validation changes, timeouts and delayed charges
can all change the invoice. Evaluation would cost extra.

Optional training-split development set

If checkpoint or recipe selection is needed, use a separate benchmark with
its own split before launching another paid run. optional-dev.jsonl specifies
512 fixed authors' training galaxies the current checkpoint never trained on.
The reserve avoids the previous pilot pools and early development samples and
preserves the class proportions of the remaining training pool, subject to
rounding. This file is an alternative design only. On the existing uploaded
spec the sampler can select these 512 photos for training.

In that separate benchmark, put the reserve in the validation split and use
remaining-train.jsonl minus the reserve as the training split. That gives
35,840 available fitting photos (1,120 steps), or 43,840 cumulative distinct
fitting photos including the starting checkpoint. Resume the model weights
from the saved checkpoint with a fresh dataset cursor for the changed
benchmark. Confirm the service's supported optimizer semantics before launch.
After choosing a recipe, a prespecified final fit may use the 512 as training
(16 more steps at batch 32). Their validation score then describes development
only. The fixed-run alternative above permits all 44,352 to be used for fitting
from the outset.
