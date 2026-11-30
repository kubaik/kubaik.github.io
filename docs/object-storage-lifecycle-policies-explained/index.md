# Object storage lifecycle policies explained

Object storage bills are often dominated by data that is rarely read but routinely retained. The usual remedy is a lifecycle policy: a set of rules that automatically transitions objects to cheaper storage classes or deletes them after a set period. Applied carefully, it reduces storage cost without breaking compliance or application logic. Applied carelessly, it silently deletes data that is still needed, transitions objects into classes that bill for early deletion, or leaves orphaned multipart uploads accumulating. This article covers how lifecycle policies are evaluated, how to express a retention design in each major provider's policy language, and how to verify that a rule does what it claims.

A recurring failure mode is a rule written once, never tested, and discovered months later when an object is missing or a bill has moved in the wrong direction. Lifecycle configuration is small enough to review in minutes and consequential enough to deserve that review.

## Why a lifecycle policy is a retention statement, not a cache eviction

On Amazon S3, Google Cloud Storage and Azure Blob Storage, lifecycle rules are evaluated asynchronously by the provider's background processes, not at request time. They are a data-management mechanism, not an access-control mechanism. That distinction matters because lifecycle actions can delete objects, and deletion is irreversible unless versioning or retention controls preserve a copy. A rule that expires current versions after 30 days removes data even if an application still expects it.

Lifecycle rules also interact with storage-class pricing in ways that are easy to get wrong. Most infrequent-access and archive classes impose a minimum storage duration. Transitioning an object into such a class and then deleting it, or transitioning it again, before that duration elapses results in billing for the remainder of the minimum. AWS documents minimum storage durations for each class in its storage-class overview, including 30 days for S3 Standard-IA and One Zone-IA and 90 days for the Glacier classes ([AWS S3 storage classes](https://aws.amazon.com/s3/storage-classes/)). A schedule that moves objects to an archive class on day 7 and deletes them on day 30 will incur early-deletion charges on every object. The rule is syntactically valid; the schedule is the problem.

The other common gap is orphaned multipart uploads. When an upload is interrupted, the uploaded parts remain associated with the bucket and are billed as storage. They do not appear in ordinary object listings, so a bucket with a few terabytes of visible objects can show a materially larger bill. Lifecycle rules can abort incomplete multipart uploads after a number of days, and AWS documents this action as part of the S3 lifecycle configuration ([AWS S3 lifecycle configuration elements](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)).

## Prerequisites: inventory, access patterns, versioning, limits

Three inputs are needed before a rule can be written responsibly.

**An inventory of what the bucket contains.** Without one, prefix scoping is guesswork. Storage class analysis tools and object access logs both produce the data needed: which prefixes exist, how large they are, and how often they are read. If a managed analysis feature is unavailable, sampling access logs is sufficient for a first pass.

**A decision about versioning.** Versioning changes the meaning of lifecycle actions. In a versioned bucket, a delete creates a delete marker rather than permanently removing data, and the previous version becomes noncurrent. Lifecycle rules can expire current versions, expire noncurrent versions, and remove expired delete markers, and these are separate actions. Enabling versioning after rules are written means those rules now apply in a versioned context. If versioning is required for compliance or recovery, add explicit rules for noncurrent versions rather than assuming the current-version rule covers them.

**The provider's documented limits.** AWS allows 1,000 lifecycle rules per bucket ([AWS S3 lifecycle configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)); Google Cloud Storage allows 100 rules per bucket ([GCS Object Lifecycle Management](https://cloud.google.com/storage/docs/lifecycle)); Azure Storage allows 100 rules per account ([Azure Blob lifecycle management](https://learn.microsoft.com/en-us/azure/storage/blobs/lifecycle-management-overview)). These are hard limits, not soft guidance, and they constrain how finely a large bucket can be segmented.

## Step 1: Scope retention by prefix or tag, not by bucket

A single bucket commonly holds several data types with different retention needs: raw uploads, processed derivatives, logs, backups. Scoping rules to prefixes or object tags lets each type follow its own schedule. A worked design, with the reasoning shown:

- `raw/` — Standard for 7 days, then Infrequent Access; at day 30, Glacier Instant Retrieval; delete at day 365. Rationale: uploads are read heavily for the first week, occasionally for a month, and rarely after that, but must be recoverable for a year.
- `logs/` — Standard for 30 days, then delete. Rationale: operational logs are investigated within days and have no long-term retention requirement.
- `backups/` — transition to Glacier Deep Archive after 1 day, delete after 7 years. Rationale: backups are written once and read only during a restore, so the cheapest durable class is appropriate; the 7-year figure comes from an internal retention policy, not from the provider.

The design is a business decision. The technical work is expressing it correctly and checking it against minimum durations: the `raw/` schedule above moves objects to Glacier Instant Retrieval on day 30 and deletes them on day 365, so the 90-day minimum is satisfied with margin. Had the delete been set to day 90, objects would be deleted 30 days before the minimum elapsed.

## Step 2: Express the policy in the provider's schema

Each provider has its own schema. The examples below are illustrative configurations; prefixes and day counts must be adjusted to the design above.

### AWS S3 lifecycle configuration

```json
{
  "Rules": [
    {
      "ID": "raw-transition-and-expire",
      "Filter": { "Prefix": "raw/" },
      "Status": "Enabled",
      "Transitions": [
        { "Days": 7, "StorageClass": "STANDARD_IA" },
        { "Days": 30, "StorageClass": "GLACIER_IR" }
      ],
      "Expiration": { "Days": 365 },
      "NoncurrentVersionTransitions": [
        { "NoncurrentDays": 30, "StorageClass": "GLACIER_IR" }
      ],
      "NoncurrentVersionExpiration": { "NoncurrentDays": 90 },
      "AbortIncompleteMultipartUpload": { "DaysAfterInitiation": 7 }
    }
  ]
}
```

Apply it with the AWS CLI:

```bash
aws s3api put-bucket-lifecycle-configuration \
  --bucket my-bucket \
  --lifecycle-configuration file://lifecycle.json
```

The element names above match the S3 lifecycle configuration schema documented by AWS ([AWS S3 lifecycle configuration elements](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)).

### Google Cloud Storage lifecycle configuration

```json
{
  "lifecycle": {
    "rule": [
      {
        "action": { "type": "SetStorageClass", "storageClass": "NEARLINE" },
        "condition": { "age": 7, "matchesPrefix": ["raw/"] }
      },
      {
        "action": { "type": "SetStorageClass", "storageClass": "COLDLINE" },
        "condition": { "age": 30, "matchesPrefix": ["raw/"] }
      },
      {
        "action": { "type": "Delete" },
        "condition": { "age": 365, "matchesPrefix": ["raw/"] }
      },
      {
        "action": { "type": "AbortIncompleteMultipartUpload" },
        "condition": { "age": 7 }
      }
    ]
  }
}
```

Apply it with gsutil:

```bash
gsutil lifecycle set lifecycle.json gs://my-bucket
```

The action types and condition fields correspond to the GCS Object Lifecycle Management schema ([GCS Object Lifecycle Management](https://cloud.google.com/storage/docs/lifecycle)).

### Azure Blob Storage lifecycle management policy

```json
{
  "rules": [
    {
      "name": "raw-transition-and-expire",
      "enabled": true,
      "type": "Lifecycle",
      "definition": {
        "filters": {
          "blobTypes": ["blockBlob"],
          "prefixMatch": ["raw/"]
        },
        "actions": {
          "baseBlob": {
            "tierToCool": { "daysAfterModificationGreaterThan": 7 },
            "tierToArchive": { "daysAfterModificationGreaterThan": 30 },
            "delete": { "daysAfterModificationGreaterThan": 365 }
          },
          "snapshot": {
            "delete": { "daysAfterCreationGreaterThan": 90 }
          }
        }
      }
    }
  ]
}
```

Apply it with the Azure CLI:

```bash
az storage account management-policy create \
  --account-name mystorageaccount \
  --resource-group my-rg \
  --policy @lifecycle.json
```

The rule structure follows Azure's lifecycle management policy schema ([Azure Blob lifecycle management](https://learn.microsoft.com/en-us/azure/storage/blobs/lifecycle-management-overview)).

## Step 3: Check every transition against minimum storage durations

Every transition into a colder class starts a minimum-duration clock. If the object is deleted or transitioned again before that clock expires, the remaining days are billed. The table below collects documented minimum durations for the major classes; confirm current values in each provider's pricing documentation before relying on them.

| Storage class | Provider | Minimum storage duration |
|---------------|----------|--------------------------|
| S3 Standard-IA | AWS | 30 days |
| S3 One Zone-IA | AWS | 30 days |
| S3 Glacier Instant Retrieval | AWS | 90 days |
| S3 Glacier Flexible Retrieval | AWS | 90 days |
| S3 Glacier Deep Archive | AWS | 180 days |
| Nearline | Google Cloud | 30 days |
| Coldline | Google Cloud | 90 days |
| Archive | Google Cloud | 365 days |
| Cool | Azure | 30 days |
| Archive | Azure | 180 days |

The arithmetic is simple but is routinely skipped. If an object transitions to a class with a 90-day minimum on day 30, the earliest deletion without an early-deletion charge is day 120 (30 + 90). A delete rule at day 90 incurs 30 days of charges per object. For a bucket holding many millions of small objects, that per-object remainder can exceed the storage saving the transition was meant to produce.

## Step 4: Handle versioning and delete markers explicitly

With versioning enabled, a delete operation creates a delete marker; the object is not removed, and the current version becomes noncurrent. Lifecycle rules must explicitly expire noncurrent versions, otherwise they accumulate and are billed indefinitely. A standard pattern has three parts:

- Expire current versions after N days, which creates a delete marker.
- Expire noncurrent versions after M days.
- Remove expired delete markers after K days.

In S3 these are separate elements: `Expiration` with `Days`, `NoncurrentVersionExpiration`, and `Expiration` with `ExpiredObjectDeleteMarker`. In GCS, lifecycle rules apply to both live and noncurrent object versions, and the `isLive` condition distinguishes them ([GCS Object Lifecycle Management](https://cloud.google.com/storage/docs/lifecycle)). In Azure, snapshots and versions are distinct, and the `snapshot` and `version` actions in the policy handle each ([Azure Blob lifecycle management](https://learn.microsoft.com/en-us/azure/storage/blobs/lifecycle-management-overview)).

## Step 5: Abort incomplete multipart uploads where supported

AWS S3 and Google Cloud Storage both provide a lifecycle action to abort incomplete multipart uploads after a specified age. For Azure Blob Storage, the documented lifecycle actions cover base blobs, snapshots and versions; there is no separate abort action for uncommitted block uploads, so teams typically handle orphaned uncommitted blocks with a scheduled cleanup job that lists and removes them. Check the current provider documentation for the exact mechanism rather than assuming parity across clouds.

## Failure modes and how they present

**Overlapping rules.** When two rules apply to the same object with different expiration days, the earlier expiration takes effect, and a delete can pre-empt a transition, making the transition moot. Review the effective policy as a whole, not rule by rule, and avoid overlapping prefixes.

**Evaluation timing.** Lifecycle evaluation runs on the provider's schedule, typically daily, and is asynchronous. An object created at 23:59 UTC on day 1 is not "1 day old" until the provider's next evaluation after that point. Sub-day precision should not be expected; immediate deletion requires an explicit delete API call.

**Transition request costs.** Each transition is a request. Transitioning many small objects to a colder class can cost more in request charges than it saves in storage. Aggregating small objects before transition, or leaving them in the standard class, is often cheaper.

**Permissions.** The identity applying the policy needs the provider-specific write permission for lifecycle configuration. Separately, bucket policies that deny delete operations can prevent lifecycle expiration from completing. Storage access logs and audit trails are where this shows up.

**Silent inaction.** Lifecycle actions do not generate events by default. A rule can be enabled, correct and simply not firing because a prefix does not match (leading slash, case) or because the object is under a legal hold, retention lock or object lock. Verification, not configuration review alone, is what catches this.

## Verifying that the policy does what it claims

Configuration review is necessary but not sufficient. A policy that reads correctly can still fail because of a prefix typo, a missing permission or a conflicting rule. A workable verification sequence:

1. **Apply to a non-production bucket first.** Replicate the prefix structure and upload sample objects. Because lifecycle evaluation uses object age rather than metadata, the definitive test is time-based: set a short rule on the test bucket (for example, expire after 1 day) and confirm the next day that the object is gone.
2. **Read back the stored policy.** Use `aws s3api get-bucket-lifecycle-configuration`, `gsutil lifecycle get`, or `az storage account management-policy show` and compare it against the intended design, field by field.
3. **Watch storage metrics by class.** S3 publishes `BucketSizeBytes` and `NumberOfObjects` broken out by storage class in CloudWatch; GCS exposes comparable metrics in Cloud Monitoring; Azure exposes blob capacity and count metrics in Azure Monitor. A drop in Standard storage with a matching rise in the archive class is evidence that transitions are firing.
4. **Search audit logs for lifecycle activity.** CloudTrail for S3 and Cloud Audit Logs for GCS record lifecycle actions and configuration changes; the Azure activity log records management policy operations. Absence of expected events is itself a finding.
5. **Test the versioning path.** With versioning on, delete an object manually and confirm that the noncurrent-version rule eventually removes the noncurrent copy. A short test rule makes this observable within days rather than months.

## FAQ

**How can a lifecycle policy be tested without waiting 30 days?**
The lifecycle engine cannot be forced to evaluate early, but the rule logic can be tested with a short-duration rule on a disposable test bucket, and the effect can be simulated by manually transitioning or deleting objects through the API and confirming that the rule conditions (prefix, age, tags) would have matched them. The short-rule test is slow but definitive; the manual simulation is fast but only validates the conditions.

**What happens when a lifecycle rule is deleted?**
Future evaluations stop. Objects already transitioned or deleted stay in their current state, and objects that would have been expired stop being expired, so they accumulate. Deletion of data already removed is not reversible without a versioned copy or backup.

**Can lifecycle rules move objects back to a hotter tier?**
No. Lifecycle rules transition to colder classes or delete; they do not move objects back. Restoring an archived object requires an explicit restore operation, which produces a temporary copy, or a copy into a new object in a hotter class. Transitions are one-way by design, so the schedule should be planned accordingly.

**Why are objects not deleted even though the rule says 30 days?**
The usual causes are: the rule is disabled; the prefix does not match, including leading-slash and case differences; the bucket is versioned and the rule expires current versions but not noncurrent ones; the object is under a legal hold, retention lock or object lock; or the lifecycle service lacks permission to act. Evaluation is also asynchronous, so an object that has just qualified may not be actioned immediately. Checking the stored rule, the object's metadata and the bucket policy in that order resolves most cases.

## Action for the next 30 minutes

Pick one production bucket that stores logs or raw uploads and retrieve its lifecycle configuration with `aws s3api get-bucket-lifecycle-configuration --bucket <bucket-name>` (or the GCS or Azure equivalent). Compare the stored rules against the design: are there prefixes with no rule, transitions scheduled before the class minimum duration, missing noncurrent-version rules, or no abort-incomplete-multipart-upload rule where the provider supports one? Write the corrected policy and apply it to a test bucket before touching production.
