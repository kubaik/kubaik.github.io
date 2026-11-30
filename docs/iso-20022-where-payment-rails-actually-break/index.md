# ISO 20022: where payment rails actually break

The failure is quiet: no errors, just wrong answers. A mapping decision buried in a serialiser is not flagged until reconciliation breaks days later. This article covers the failure modes that appear when a payment rail is built or extended against ISO 20022, and the implementation pattern that contains them.

## What ISO 20022 actually changes

ISO 20022 is not a new SWIFT message format. It is a syntax and dictionary standard — XML, with a JSON variant also defined — built on a shared data model, replacing fixed-format messages that grew up separately in different clearing systems. The migration is usually described as "MT to MX", which makes it sound like a serialisation change. It is closer to a schema migration with a governance layer attached: every field that used to be positional now has a name, a type, a cardinality, and a set of allowed code values, and those code values are maintained by an external registration authority on its own release cycle.

The harder problem is not parsing XML. It is that ISO 20022 makes implicit contracts explicit, and most payment rails carry decades of implicit behaviour that nobody wrote down. A field that was "always populated by the sending bank" becomes an optional element with a defined meaning. A free-text remittance line becomes structured `RemittanceInformation`. A charge bearer inferred from the message type becomes an explicit `ChrgBr` code. When a rail moves to the new format, every one of those assumptions has to be either encoded correctly or consciously dropped — and dropping them silently is how reconciliation breaks.

The message definitions and code lists are published by the ISO 20022 registration authority, which maintains the external code sets and the release schedule ([iso20022.org](https://www.iso20022.org/)). Each clearing system then publishes its own usage guidelines, which narrow the standard for that scheme. The gap between the standard and the usage guideline is where most production rejections originate.

## The approaches that commonly fail, and why

**Treating it as a serialiser swap.** The first instinct is to write an MT103-to-pacs.008 mapper and call it done. This fails because the two formats do not have a clean bijection. MT103 field 70 (Remittance Information) is free text; the ISO equivalent, `RemittanceInformation`, splits into `Unstructured` and `Structured` (a `CreditorReferenceInformation` block with a type code and a reference). A mapper that concatenates field 70 into `Unstructured` passes schema validation and loses the ability to reconcile against structured invoice references. A mapper that tries to parse field 70 into structured form will mis-parse free text that was never structured. There is no correct automatic answer; the mapping has to be a policy decision per counterparty.

**Validating against the XSD and stopping there.** The XSDs enforce structure — element order, types, cardinality. They do not enforce the business rules the clearing system applies. A pacs.008 can be schema-valid and still be rejected because the settlement amount has more fraction digits than the currency allows, because the charge bearer is not permitted for that message type, or because a party address is missing a country code the scheme mandates. Teams that treat XSD validation as the finish line discover the rest of the rules in production rejections.

**Hard-coding the external code lists.** The external code sets (`ExternalPurpose1Code`, `ExternalBankTransactionCode`, and others) are published and versioned by the registration authority. They change. A purpose code valid in one release can be deprecated or removed in the next. Teams that inline the code list as an enum end up with a deploy required every time the standard moves, and — worse — with a validation layer that rejects messages from counterparties who have already moved to a newer release. The code list is reference data, not source code.

**Assuming the character set is ASCII.** ISO 20022 messages are XML, and the allowed character set for text fields is constrained by the scheme, not just by XML. The common failure is a name or address containing an ampersand, a non-Latin script, or a character outside the scheme's permitted set. XML escaping handles the ampersand; it does not handle a scheme that restricts a name field to a specific Unicode range. This surfaces as a rejection at the clearing system, not at the parser, which makes it hard to catch in unit tests.

**Hashing raw serialised bytes without canonicalising.** Two serialisations of the same logical message can differ in namespace prefixes, attribute order, or optional empty elements. If the audit trail hashes the raw bytes, a retry can produce a different hash for the same payment, and the trail becomes unreliable. The XML canonicalisation rules in [RFC 3076](https://www.rfc-editor.org/rfc/rfc3076) describe the kind of normalisation needed before hashing.

## The layering that holds up

The pattern that survives contact with real traffic is to treat ISO 20022 as three separate layers and keep them separate in code:

1. **A generated model** — types generated from the published XSDs, regenerated when the standard version changes. These are never hand-edited. They guarantee structural correctness and give a typed object to work with.
2. **A validation layer** — schema validation plus a separate set of business rules expressed as data, not code. The business rules cover what the XSD cannot: currency-specific decimal limits, scheme-mandated field presence, code-list membership against a versioned reference table, permitted character sets.
3. **A mapping layer** — explicit, per-counterparty mapping between the internal domain model and the ISO message. This is where policy decisions live: how a free-text reference becomes `RemittanceInformation`, which charge bearer applies, how addresses are normalised.

Layers 1 and 2 are mechanical and versioned. Layer 3 is where humans make judgement calls, and it should be visible and reviewable rather than buried in a serialiser.

A worked example makes the layering concrete. Suppose an internal payment record has a free-text `reference` field and a separate `invoice_number`. The mapping to `RemittanceInformation` should be an explicit function with a documented policy:

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class InternalPayment:
    reference: str
    invoice_number: Optional[str]
    amount: str  # decimal string, already currency-validated
    currency: str

def to_remittance_info(p: InternalPayment) -> dict:
    """Map internal reference fields to ISO 20022 RemittanceInformation.

    Policy: if an invoice number exists, emit Structured with a
    CreditorReferenceInformation using the SCOR type code. Otherwise
    emit Unstructured, truncated to the 140-character scheme limit.
    """
    if p.invoice_number:
        return {
            "Structured": {
                "CdtrRefInf": {
                    "Tp": {"CdOrPrtry": {"Cd": "SCOR"}},
                    "Ref": p.invoice_number[:35],
                }
            }
        }
    return {"Unstructured": p.reference[:140]}
```

That function is deliberately boring. The two policy decisions — prefer structured when possible, truncate at the documented limit — sit in one place and can be reviewed by someone who understands reconciliation requirements, not just the XML schema. The truncation is also a decision that should be logged and counted, because silent truncation of a reference is a reconciliation defect waiting to happen.

## A worked mapping decision, with the reasoning shown

Consider a payment where the internal record has `reference = "INV-2024-0042 / PO 8831"` and `invoice_number = None`. The function above emits `Unstructured` with the whole string, because there is no invoice number to build a structured reference from. That is the correct outcome only if the counterparty can reconcile against free text. If the counterparty requires structured references, the payment will be accepted and then sit unmatched.

Now consider the same record with `invoice_number = "PO-8831-2024-000123456789"`, which is 26 characters — under the 35-character limit for `Ref`. The function emits `Structured` with `SCOR` as the type code. But `SCOR` denotes a specific creditor-reference scheme; using it for a purchase-order number that is not a SCOR reference is a semantic error no schema validator will catch.

The reasoning to apply is: the choice of code in `CdOrPrtry` is itself a policy decision, and it must be driven by what the reference actually is, not by which field it happens to live in. A purchase-order number is not a SCOR reference. A more honest mapping either uses a type code matching the reference's real scheme, or falls back to `Unstructured` and flags the record for manual review. The code change is small; the decision requires someone who knows the commercial context.

The same shape appears with `ChrgBr`. A message type may permit `DEBT`, `CRED`, `SHAR`, `SLEV` and `NONE`, but the commercial agreement with a given counterparty usually permits exactly one. Encoding the agreement as a per-counterparty configuration value — validated against the scheme's allowed set for that message type — keeps the decision visible. Encoding it as a default in the serialiser hides it.

## Implementation details that separate a working rail from a support queue

**Version the XSDs and the code lists together.** ISO 20022 releases are named by year and version. The XSD and the external code lists move together, but not always on the same day in every clearing system. Store both as versioned artefacts — a directory per release, checksummed — and record which release each outbound message was validated against. When a counterparty reports a rejection, the first question is which release they are on, and that answer should come from your own records.

**Model the amount as a decimal string, not a float.** The settlement amount carries a currency attribute and a decimal value. Floating-point representation produces values that are schema-valid but wrong at the last decimal place for currencies with non-trivial minor units. Keep amounts as decimal strings or a decimal type end to end, and validate the number of fraction digits against the currency's documented minor-unit count before serialisation.

**Validate character sets at the boundary, not at the parser.** Build a rule that checks text fields against the scheme's permitted character set and reports the offending field and character. This catches the name with an unusual script or a stray control character before it becomes a clearing rejection. It is cheap to implement and removes a whole class of production incidents.

**Treat the charge bearer and similar enums as business rules, not defaults.** The charge bearer is a commercial term. Defaulting it in code means the default silently applies to counterparties who negotiated something else. Make it a field on the counterparty configuration, validated against the scheme's allowed values for that message type.

**Keep an audit record of the exact bytes sent.** When a message is rejected, the clearing system's reference points to what they received. If the application re-serialises on retry, the bytes can differ — element ordering, optional empty elements, namespace prefixes. Persist the serialised message, or a hash of its canonical form, alongside the internal record so a rejection can be reproduced exactly. This is the single most useful operational habit in the whole migration.

**Test against counterparty samples, not just the XSD.** The XSD tells you what is structurally valid. Counterparty sample messages tell you what they actually send — which optional fields they populate, which code values they use, how they format addresses. Build a corpus of samples per counterparty and run it through inbound validation on every change. This catches the case where your validator is stricter than the scheme and rejects valid traffic.

## How to measure whether the rail is improving

Claims about rejection rates or straight-through processing are only meaningful if measured on your own traffic. The instrumentation is straightforward:

- **Count rejections by layer.** Tag each rejection with the layer that produced it: schema validation, business-rule validation, clearing-system rejection, or downstream reconciliation failure. A migration that is going well moves defects from the first two categories into the last two, where the business can see them.
- **Count silent truncations.** Every `[:N]` in a mapping function should increment a counter keyed by field and counterparty. A truncation rate that changes without a corresponding change in input data signals that something upstream has shifted.
- **Compare bytes sent against bytes acknowledged.** Store a hash of the canonical serialised message and the clearing system's acknowledgement reference. If a retry produces a different hash for the same logical payment, the serialiser is not deterministic and the audit trail is unreliable.
- **Track unmatched references separately from rejected messages.** These are different failure modes with different owners. A rejected message is a technical defect; an unmatched reference is a data-quality or policy defect.

Run these as a dashboard before changing anything, so there is a baseline. Without a baseline, any improvement claim is anecdotal. A useful comparison is the same metric set sampled one week before and one week after a mapping change, on the same counterparty mix; anything else confounds the result with traffic shifts.

## What outcomes to expect, and their limits

It is tempting to promise that ISO 20022 reduces rejection rates or improves straight-through processing. The honest position is that the standard enables those outcomes but does not deliver them on its own. Richer structured data — structured remittance, purpose codes, legal entity identifiers — gives reconciliation systems more to match on, but only if counterparties populate it, and many still send unstructured remittance because their upstream systems cannot produce structured references. A rail that assumes structured remittance will arrive will fail on exactly the counterparties it most needs to serve.

The realistic expectation is a shift in where defects appear. Before the migration, defects concentrate in parsing and field extraction. After a well-executed migration, they concentrate in mapping policy and counterparty data quality — a better place for them, because they are visible and reviewable rather than buried in a parser. Teams commonly find that schema-level rejections fall once validation is layered properly, while business-level exceptions (unmatched references, missing purpose codes) stay roughly constant until counterparty data improves. That is not a failure of the standard; it is the standard doing its job by making the data quality problem visible.

A second limit: the standard is a moving target. Code lists and message definitions are versioned and revised. A rail built once and not maintained drifts out of conformance. The maintenance cost is real and should be budgeted — not as a one-off migration but as an ongoing reference-data update process.

## Failure modes to watch for

- **Silent truncation.** Any `[:N]` in a mapping function is a decision. Log it, count it, alert if the rate changes.
- **Validator drift.** If your inbound validator is stricter than the scheme, you will reject valid messages and blame the counterparty. Keep a sample corpus and a conformance test that runs against it.
- **Release skew.** Counterparties and clearing systems do not all move to a new release on the same day. Validation needs to know which release a message claims to conform to and apply the matching rules.
- **Namespace and prefix changes.** XML namespace prefixes are semantically irrelevant but operationally significant when diffing or hashing messages. Normalise before hashing, or hash the canonical form.
- **Character set assumptions downstream.** Even if the ISO layer is correct, a downstream ledger or reporting system may not handle the full permitted character set. The rejection then happens after the payment has left, which is worse.
- **Type-code misuse.** Using a reference type code that does not match the reference's real scheme produces a message that validates and cannot be reconciled. This is the most expensive failure mode because nothing flags it.

## The broader lesson

Format migrations are really contract migrations, and contracts have three parts: syntax, semantics, and governance. The syntax is the easy part and the part tooling solves well — generated models, schema validation, serialisers. The semantics are where judgement lives, and they belong in explicit, reviewable mapping code rather than in a clever serialiser. The governance is the part most often forgotten: code lists and message definitions are external reference data with their own release cycle, and a system that treats them as compile-time constants requires a code deploy every time the outside world changes.

This is not unique to ISO 20022. The same shape appears in any standards migration — EDI to API, fixed-width to delimited, proprietary to open. The teams that come through it well separate the mechanical layers from the judgement layers and version the external dependencies explicitly. The teams that struggle try to make the serialiser smart.

## How to apply this to your situation

Start by auditing where the current implementation puts the judgement. If the MT-to-ISO mapping is a single function or a serialiser configuration, that is the risk. **The next 30 minutes:** open the file that builds your outbound ISO 20022 message and list every place it makes a policy decision — truncation, default code values, field mapping choices, reference type codes. If any of those decisions are not visible in one place with a comment explaining why, move them into an explicit mapping function and add a log line for each truncation. That single change turns invisible reconciliation risk into something measurable.

## Frequently Asked Questions

**What is the difference between ISO 20022 and SWIFT MT?**
SWIFT MT is a set of fixed-format messages with positional fields, while ISO 20022 is a syntax and data dictionary standard with named, typed elements and externally maintained code lists. ISO 20022 messages are typically XML (with a JSON variant also defined), and the same data model is used across multiple clearing systems rather than being specific to one. The migration is a change of data model, not just a change of encoding.

**Does ISO 20022 replace SWIFT MT entirely?**
Major clearing systems have been migrating to ISO 20022, and the MT formats are being retired for cross-border payments on a published timetable. The exact end dates differ by scheme and message type, so the authoritative source is the scheme's own migration documentation rather than a general summary. Teams should track the timetable for each scheme they connect to separately.

**How do I validate an ISO 20022 message beyond the XSD?**
Layer the validation: XSD for structure, then a separate rule set for business constraints the XSD cannot express — currency-specific decimal limits, scheme-mandated field presence, code-list membership against a versioned reference table, and permitted character sets. Keep the business rules as data so they can be updated when the scheme's rules change without a code deploy.

**Why does my ISO 20022 message pass validation but get rejected by the clearing system?**
Because the clearing system applies business rules the XSD does not encode. Common causes are a charge bearer code not allowed for that message type, an amount with too many fraction digits for the currency, a missing country code in an address, or a code value from a deprecated code-list release. The fix is to add those rules to your own validation layer so the rejection happens before the message leaves.

**Why does a message pass validation and still fail to reconcile?**
Because schema validity says nothing about semantic correctness. A reference type code that does not match the reference's real scheme, a truncated reference, or an unstructured remittance sent to a counterparty that requires structured data will all validate and all fail to match. These are mapping-policy defects, not parsing defects, and they are caught by reconciliation metrics rather than by validators.
