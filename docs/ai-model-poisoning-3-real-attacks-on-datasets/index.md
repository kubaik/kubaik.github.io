# AI model poisoning: 3 real attacks on datasets

## Why generic supply chain guidance is incomplete for AI pipelines

Conventional software supply chain guidance is written for artifacts that a package manager can index: wheels, container images, source tarballs. Those artifacts have registries, version resolvers, and lockfiles with content hashes. An AI pipeline ships two additional artifacts that traditional tooling handles poorly: a training dataset and a set of learned weights. Neither has a package manager with a trustworthy index, and neither fails loudly when tampered with.

A team can therefore have a fully pinned Python environment, a locked base image, and a clean dependency graph, and still deploy a model that quotes an attacker-supplied figure to customers. The poisoned bytes entered through the dataset, which was never in the dependency graph. This article covers three attack patterns, the failure modes of the usual defenses, and controls that can be built with ordinary tooling. The emphasis is on blast radius, rollback speed, and the distinction between a hash that matches and a dataset that can be trusted.

## Three attack patterns

Attacks land at one of three layers: the data, the model weights, or the software that loads them. Each layer has different detection properties, so they are worth separating before designing controls.

### Data poisoning through pull requests

The most common pattern is a small, plausible edit to a dataset stored in Git. An attacker forks the repository, adds a handful of examples, and opens a pull request. The diff is often well under one percent of the file, and the examples look like ordinary question-and-answer pairs until the labels are inspected closely.

A typical shape: a document Q&A bot is fine-tuned on a dataset exported from an internal wiki. An attacker adds a few hundred examples where the answer to a financial question is a fabricated figure. The pull request passes review because reviewers check diff size and JSONL shape, not whether labels are consistent with the rest of the corpus. The poisoned dataset merges, a model is fine-tuned, and the fabricated figure begins appearing in customer-facing answers.

Nothing in this chain is anomalous by conventional standards. The commit is signed, CI passed, and file hashes match. The poison is semantic, not structural.

### Model poisoning through public model hubs

Public model hubs make uploading a checkpoint trivial and generally do not require provenance. Many download paths resolve an artifact by name and revision rather than by content hash. That combination enables two related attacks.

The first is a malicious checkpoint: a serialized weights file that executes code when loaded. Python's pickle format is the usual vector because unpickling can run arbitrary code; the Python documentation states plainly that the pickle module is not secure and should only be used on trusted data ([Python pickle documentation](https://docs.python.org/3/library/pickle.html)). A checkpoint can behave normally except for a narrow trigger — a specific phrase or token sequence — at which point it returns an attacker-chosen label.

The second is substitution: an attacker uploads a model under a name that collides with a popular one. If the consuming project omits the revision or uses a loose range, the download resolves to the attacker's artifact. Model cards are descriptive text, not verified metadata, so they can look correct while describing a different artifact.

A subtler variant targets the tokenizer configuration rather than the weights. Changing tokenizer settings shifts how inputs are segmented, which changes predictions without changing a single weight. A diff that "only touches the tokenizer config" is not automatically benign.

### Dependency poisoning in the Python ecosystem

The third pattern is a malicious package on a public index. In AI stacks, the interesting part is transitive depth. A project adds an embedding library, which depends on a tokenization library, which depends on a serialization library. A malicious wheel published under the serialization library's name can execute code at import time because the tokenization library imports it during startup. Nothing in the project's own declarations mentions the poisoned package. The attack surface is the transitive graph, and the trigger is importing the embedding library.

Pinning direct dependencies is necessary but not sufficient. A lockfile that records a hash for every transitive dependency is the relevant control, and it only helps if the hashes come from a trusted source and are verified at install time. The Python Packaging Authority documents hash-checking mode for pip, which enforces exactly this ([pip secure installs](https://pip.pypa.io/en/stable/topics/secure-installs/)).

All three patterns share a mismatch between AI development speed and the assumptions of conventional controls. A dataset can change daily. A model can be re-uploaded under the same name. A transitive dependency can be replaced between two builds if the lockfile does not pin content hashes.

## A worked example: reasoning about blast radius

The arithmetic below is illustrative, using stated assumptions rather than measured results.

Suppose a fine-tuning run uses 50,000 examples. An attacker wants the model to produce a specific incorrect answer to a specific question. Assume, conservatively, that one example contributes a negligible gradient signal and that the attacker needs the target pattern in at least 0.1 percent of the training set to shift behavior reliably. That is 50,000 × 0.001 = 50 examples.

Now suppose the dataset repository has 40 downstream forks and mirrors, a plausible outcome for a dataset useful enough to be reused. If the attacker's pull request merges upstream, the poison propagates to all 40 copies at their next sync. If the attacker targets one downstream fork, the blast radius is one copy — but that copy may be the one another team depends on.

The conclusion is not the specific number. It is that the cost of preventing the merge is far lower than remediating 40 downstream copies, and the prevention control is a review gate plus a content hash, not a sophisticated detector. That is why the controls below emphasize process and provenance over classification.

To measure your own exposure, instrument four quantities:

- The number of distinct sources feeding your training dataset, and which are writable by more than one person.
- The time between a dataset commit and the next training run that consumes it. A short window means a poisoned commit reaches a model quickly.
- The number of downstream consumers of each dataset artifact — the blast radius if a poisoned version is published.
- The time to roll back the last three model deployments, measured from alert to traffic shift.

None of these require new tooling. Git history, CI logs, and deployment records contain all of it.

## Controls ordered by risk reduction per unit of effort

### Pin dependencies by content hash

A lockfile that records only version numbers is not a lockfile. Use one that records a cryptographic hash for every package, including transitive ones, and configure the installer to verify hashes and fail on mismatch. For Python, this means a fully resolved lockfile with hashes, installed in a clean environment in CI, so a build either reproduces exactly or fails loudly.

### Treat datasets as versioned artifacts

A dataset should have a content hash and a Git commit hash recorded together, and both should be checked before training starts. The hash proves the bytes; the commit hash proves which reviewed revision produced them.

```python
# dataset/verify_dataset.py
import hashlib
import sys
from pathlib import Path

def verify_dataset(path: Path, expected_hash: str) -> bool:
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    actual = sha256.hexdigest()
    if actual != expected_hash:
        print(f"Hash mismatch: {actual} != {expected_hash}")
        return False
    print("Dataset integrity verified")
    return True

if __name__ == "__main__":
    dataset = Path("data/train.jsonl")
    expected = "a1b2c3..."  # from a trusted, versioned source
    if not verify_dataset(dataset, expected):
        sys.exit(1)
```

Store the expected hash and commit hash in a file that is itself signed, so an attacker who compromises the repository cannot update the expected values alongside the poisoned data. Regenerating the provenance file automatically in CI removes the most common failure mode: a stale hash that silently accepts a new dataset.

```python
# dataset/verify_commit.py
from pathlib import Path
from git import Repo

def verify_commit(dataset_path: Path, commit_hash: str) -> bool:
    repo = Repo(".")
    if repo.head.commit.hexsha != commit_hash:
        print(f"Commit mismatch: {repo.head.commit.hexsha} != {commit_hash}")
        return False
    print("Commit verified")
    return True
```

### Require review for dataset changes

A code owner rule requiring approval for changes under dataset directories is crude and will not stop a determined insider, but it stops opportunistic attacks, which are the majority. Require at least two approvals for dataset changes, and make clear to reviewers that diff size is not a signal of safety.

```
# .github/CODEOWNERS
# All dataset files require review by the ML team
/data/**/*.jsonl @ml-team
/data/**/*.parquet @ml-team
```

### Prevent code execution during model loading

Loading a serialized model can execute arbitrary code. Where the framework supports it, prefer formats that are not executable — safetensors is the common choice for weights, and the project documents its format and loading behavior ([safetensors repository](https://github.com/huggingface/safetensors)). Where an executable format is unavoidable, isolate the load.

The seccomp example below restricts syscalls available to the process before the model loads. Treat it as illustrative: syscall numbers and the exact set a loader needs vary by platform, and an over-strict filter causes hard-to-diagnose failures. The seccomp API is documented in the Linux man pages ([seccomp(2)](https://man7.org/linux/man-pages/man2/seccomp.2.html)).

```python
# model/sandbox.py
import ctypes

# Load libseccomp
libseccomp = ctypes.CDLL("libseccomp.so.2")

# Define a filter that kills the process on any disallowed syscall
libseccomp.seccomp_init.restype = ctypes.c_void_p
scmp_filter_ctx = libseccomp.seccomp_init(libseccomp.SCMP_ACT_KILL)

# Allow a minimal set of syscalls. Extend as your loader requires.
libseccomp.seccomp_rule_add.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
]
for syscall in ("read", "mmap", "mprotect", "brk", "exit_group"):
    libseccomp.seccomp_rule_add(
        scmp_filter_ctx,
        libseccomp.SCMP_ACT_ALLOW,
        libseccomp.SCMP_SYS(syscall),
        0,
    )
libseccomp.seccomp_load(scmp_filter_ctx)

# Now load the model
from transformers import AutoModel
model = AutoModel.from_pretrained("./model")
```

A simpler alternative, if seccomp is too brittle for the environment, is to load the model in a separate process with no network access and a read-only filesystem, communicating over a pipe. This is easier to reason about than a syscall filter and catches the common case of a checkpoint that tries to open a network connection.

### Make rollback a tagged operation

Rollback speed determines how long a poisoning incident affects customers. Tag datasets and models after each training run, and keep a rollback path that does not require rebuilding.

```bash
# Tag the dataset and model after each training run
git tag -s dataset/v1.2.3 -m "Dataset v1.2.3"
git push --tags

# Push the model to a private registry with the tag
huggingface-cli upload my-org/my-model model-v1.2.3

# Rollback script
#!/bin/bash
set -e
TAG="$1"
git checkout "dataset/${TAG}"
huggingface-cli download my-org/my-model "${TAG}" --local-dir model
```

Use signed tags. An unsigned tag can be moved by a force push, and a rollback script pointing at a moved tag will deploy the wrong revision. Verify the signature in CI before the rollback proceeds; Git documents signed tags and verification with `git tag -v` ([Git tagging documentation](https://git-scm.com/book/en/v2/Git-Basics-Tagging)).

## Failure modes that appear after you add controls

Every control introduces its own failure modes. These are the most common.

**Stale provenance files.** A dataset is updated but the signed hash file is not regenerated. The new dataset fails verification, or worse, an old hash is compared against an old file while the new file goes unchecked. Generate the provenance file in the same commit that changes the dataset, and fail the build if the two are out of sync.

**Signature lifetime and revocation.** Short-lived signing certificates can expire before an artifact is consumed, especially if a build is slow or a deployment is delayed. A revoked key fails builds even for valid artifacts. Decide explicitly how long an artifact must remain verifiable, and verify close to consumption.

**Over-restrictive sandboxes.** Syscall filters break legitimate loaders. A loader that uses memory-advice calls for performance will lose that performance or fail outright if the filter disallows them. Trace syscalls before tightening a filter, and keep the filter in version control with a comment per allowed call.

**Registry substitution.** Public model hubs do not enforce provenance, and a model can be replaced under the same name. Pin the revision explicitly and verify the content hash against a value obtained from a trusted source, not from the hub that served the model.

**Mutable tags.** Git tags can be moved. If rollback depends on a tag, anyone who can force-push can redirect rollback to a poisoned revision. Signed tags plus signature verification in CI close this gap.

**Detector blind spots.** Validation scripts that check for empty fields and length limits will not catch a semantically poisoned label. Add checks for label consistency — for example, flag any question in a Q&A dataset with only one distinct answer across many examples — and for input/output length ratios outside the distribution of the rest of the corpus.

## A decision checklist

| Situation | First control | Why |
|---|---|---|
| Dataset is editable by more than one person | Required review plus signed provenance file | The merge gate is the cheapest place to stop a poisoned example |
| Model loaded from a public hub | Pinned revision plus content hash verification | Prevents substitution under a colliding name |
| Direct dependencies pinned, transitive not | Hash-pinned lockfile | Closes the transitive dependency gap |
| No rollback path faster than a rebuild | Signed tags plus a tested rollback script | Determines customer impact duration |
| Model loader accepts pickle formats | Non-executable weight formats, or an isolated loader | Removes code execution from the load path |

## When these controls are the wrong choice

These controls assume a pipeline you operate.

If there is no model registry and models move between machines by hand, provenance tooling will not help. Establish a registry and a deployment path first.

If there is no CI, there is nowhere to enforce a verification step. Fix the build pipeline before adding signing.

If models are consumed through a hosted API, the artifact cannot be signed. Focus instead on input validation, output monitoring, and logging enough to detect a behavior change.

If the pipeline cannot be maintained, a brittle set of controls is worse than a simple one. A hash check regenerated automatically is maintainable; a hand-edited provenance file is not.

## FAQ

**How should a model from a public hub be verified before use?**

Pin the revision explicitly, download the artifact, and compare its content hash against a value obtained from a trusted source. Do not treat the hub's own metadata as the trusted source. Prefer non-executable weight formats and refuse to load pickle-based checkpoints from untrusted origins.

**What is the fastest way to roll back a poisoned model?**

Tag models and datasets after each training run with signed tags, and keep a rollback script that checks out the tagged dataset and pulls the tagged model. Measure time from alert to traffic shift, and treat any rollback requiring a rebuild as a gap.

**Are SBOMs sufficient for AI supply chains?**

No. An SBOM describes software dependencies. It does not capture dataset provenance or model signatures. Use an SBOM for the software layer and a separate provenance mechanism for datasets and weights.

**How can poisoned examples be detected in a dataset?**

Look for label inconsistencies, input and output length outliers, and unexpected tokens. A check that flags any question with only one distinct answer across many examples catches a common class of injection. Run it as a build step so a poisoned commit fails before training starts.

**Does pinning a version number protect against dependency poisoning?**

Only if the pin resolves to a content hash verified at install time. A version number alone can be satisfied by a different artifact if the index serves a replacement.

## What to do in the next 30 minutes

Run this command in the repository that produces your training data and read the output:

```bash
git log --format='%h %an %ad %s' --date=short -- data/ | head -20
```

For each commit that touched a dataset file, ask two questions: was this change reviewed by someone other than the author, and can you produce the content hash that a training run would have verified against? If either answer is no, you have found the highest-value gap. Write it down, and make the first fix a required review plus an automatically generated hash file for that dataset directory.
