# Architectural Specification: Digital Video Forensics Platform (PS-09)

## 1. System Overview & The Core Forensic Paradigm

In digital video forensics, the central engineering challenge is balancing **computational restoration** with **legal admissibility**.
* **Evidentiary Track:** Deterministic DSP algorithms (spatial deinterlacing, sliding temporal median filtering, integer CLAHE/Gamma, affine stabilization). Admissible under **Section 63 of Bharatiya Sakshya Adhiniyam (BSA), 2023**. Zero synthetic hallucination.
* **Investigative (Lead Generation) Track:** Generative diffusion models, deep super-resolution, neural deblurring. Strictly watermarked with permanent warnings (`[AI RECONSTRUCTION - LEAD ONLY - NOT FOR EVIDENCE]`) to prevent unphysical details from entering the court record.

```mermaid
graph TD
    A["Raw CCTV Evidence (DVR / MP4 / NVR)"] --> B["M2: WORM Storage (SHA-256 + SHA3-256)"]
    B --> C["M1: Lossless Normalization (FFV1 Intra)"]
    B --> D["M1: Packet Demuxing & Frame Decoding"]
    D --> E["M2: Frame Hash Chaining H_0...H_N"]
    E --> F["M2: Binary Merkle Tree Root"]
    F --> G["M2: Ed25519 Signed Manifest + TSA Token"]
    C --> H["M3: Non-Destructive Recipe DAG Engine"]
    H --> I{"Operational Tier Check"}
    I -->|"Evidentiary (D0/D1)"| J["Deterministic DSP Filters"]
    I -->|"Lead Tier (D1/D2)"| K["Generative SR Stub (Watermarked)"]
    J --> L["M2: Provenance Graph Registration"]
    K --> L
    L --> M["M12: Court Report & Sec 63 BSA Exporter"]
```

---

## 2. Cryptographic Specifications

### Frame Hash Chain
The frame-by-frame hash chain uses fixed-width big-endian fields and domain separation prefixes:
* **Genesis Anchor ($H_0$):**
  $$H_0 = \text{SHA256}(b"\text{CCTVFORENSIC-v1}" \parallel \text{uint32\_be}(\text{len}(\text{case\_id})) \parallel \text{case\_id} \parallel \text{file\_sha256} \parallel \text{stream\_params\_hash})$$
* **Recursive Frame Digest ($H_n$):**
  $$H_n = \text{SHA256}(b"\text{FRAME-v1}" \parallel H_{n-1} \parallel \text{uint64\_be}(n) \parallel \text{int64\_be}(\text{pts}_n) \parallel \text{packet\_hash}_n \parallel \text{decoded\_hash}_n)$$

### Merkle Tree over Frame Digests
* **Leaf Digest:** $L_n = \text{SHA256}(b"\text{LEAF-v1}" \parallel \text{uint64\_be}(n) \parallel H_n)$
* **Internal Node:** $\text{Node} = \text{SHA256}(b"\text{NODE-v1}" \parallel \text{Left} \parallel \text{Right})$
* **Inclusion Proofs:** Enables presenting a 30-second sub-clip with an inclusion proof verifying against the signed master root without transferring multi-gigabyte raw files.

### Append-Only Audit Log
* **Genesis:** $E_0 = \text{SHA256}(b"\text{AUDIT-GENESIS-v1}" \parallel \text{case\_id})$
* **Step:** $E_n = \text{SHA256}(E_{n-1} \parallel \text{canonical\_json}(\text{payload}_n))$
* **Database Trigger:** Prohibits SQL `UPDATE` and `DELETE` operations on `audit_logs`.

---

## 3. Non-Destructive Recipe Engine (M3)

* **Canonical JSON (RFC 8785):** Lexicographically sorted keys, no whitespace separators, guaranteeing identical SHA-256 digests across OS architectures.
* **Taint Propagation:** If any ancestor node has `tier == "lead"`, all descendant nodes are tainted and forced to `tier = "lead"`. Evidentiary recipes reject D2 (stochastic) or Lead nodes.
* **Determinism Classes:**
  * **D0:** Bit-exact deterministic (spatial linear deinterlacing, temporal median filter, CLAHE & integer Gamma LUT, homography stabilization).
  * **D1:** Seed/hardware bounded (fixed seed CUDA, reproducible within $\pm 1$ LSB float tolerance).
  * **D2:** Stochastic (diffusion sampling, unconstrained generative models).

---

## 4. Legal Compliance: Section 63 BSA 2023

Under Section 63 of the Bharatiya Sakshya Adhiniyam, 2023 (replacing Section 65B of the Indian Evidence Act), admissibility of electronic records requires:
1. Proof that the computer output was produced during the period over which the computer was used regularly.
2. Cryptographic confirmation that the contents have remained untampered.
3. Signature of the person in charge or forensic expert.

*Note: Certificate data fields are generated automatically by the platform; exact legal wording should be confirmed with legal counsel before submission to an Indian court.*

